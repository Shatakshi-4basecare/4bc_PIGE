"""
calibration_pipeline/orchestrator.py -- Script 6 of 6.

Runs the full calibration pipeline for a list of drugs, in the agreed dependency order:

    Script 1 (threshold_calibration.py, Gates 0-4)
        -> Script 2 (gene_spearman_clinical_magnitude.py)
        -> Script 3 (clinical_evidence_lookup.py)
        -> Script 4 (depmap_crispr_correlation.py)
        -> Script 5 (synlethdb_lookup.py)

Scripts 2-5 are each scoped to the entities that SURVIVED Script 1 (Call != "None"), per
PIGE_Threshold_Calibration_ClinicalMagnitude.py's own docstring ("not run blindly across
every one of ~2,000 genes") -- they are never run before Script 1, and never run on the
full entity universe. Script 5 specifically only looks up Double_Gene entities with
Call == "Synthetic_Lethal_Candidate" (not "Same_Pathway_Overlap" -- see synlethdb_lookup.py's
own docstring for why only the positive-synergy case is comparable to SynLethDB).

WHY A PER-DRUG CSV CONFIG, NOT ONE SHARED --pige_base_dir
-----------------------------------------------------------
Confirmed directly on this machine's real data: different drugs' knockout runs live under
completely different, independently-named folders with different cohort availability --
e.g. Afatinib under data/output_data/interpretability_breast_train_test/ (has both ctrpv2
and gdsc0_true_test), Alpelisib under a timestamped
data/output_data/train_test_batch_results_latest/batch4_alpelisib-.../ folder. There is no
single base directory that covers an arbitrary drug list on this machine, so each drug's own
--pige_base_dir (and optionally --cancer_type/--model_csv/--test_cohort/--train_cohort/
--training_metrics_dir) is read from a per-drug config file instead of one shared CLI flag.
Shared, truly global inputs (the DepMap omics files, OncoKB token, DepMap CRISPR file) ARE
passed once at the orchestrator level, since those are the same file for every drug.

Each script is invoked as a SEPARATE SUBPROCESS (not imported and called in-process) --
matching this repo's own existing orchestration convention (run_pipeline.sh driving
run_step1_train.py/run_step2_knockout.py/run_step3_graphs.py as separate processes, per
CLAUDE.md), and keeping each script's own argparse/global-state fully isolated between runs
and between drugs.

DRUG CONFIG CSV FORMAT
-----------------------
One row per drug, columns (only `drug` and `pige_base_dir` are required):
    drug              -- exact drug name, matching the raw_scores filename's drug segment.
    pige_base_dir      -- base dir containing SingleGeneKO/SinglePathwayKO/DoubleGeneKO/
                          DoublePathwayKO for this drug.
    cancer_type        -- optional. Omit for a pan-cancer cohort (see threshold_calibration.py's
                          own docstring on when to omit this).
    test_cohort        -- optional, default gdsc0_true_test.
    train_cohort       -- optional, default ctrpv2.
    training_metrics_dir -- optional, for Gate 0.

This script does NOT touch src/.

USAGE
-----
    python calibration_pipeline/orchestrator.py ^
        --drugs_config calibration_pipeline/drugs_config.csv ^
        --model_csv data/input_data/Model.csv ^
        --mutation_csv data/input_data/OmicsSomaticMutations.csv ^
        --expression_csv data/input_data/OmicsExpressionProteinCodingGenesTPMLogp1BatchCorrected.csv ^
        --crispr_path DepMap/CRISPRGeneEffect.csv ^
        --synlethdb_dir SynLethDB ^
        --out_dir calibration_pipeline/output

(PowerShell/cmd line-continuation is "^"; use a backslash on the same command in bash/WSL.)
Add --oncokb_api_token (or set ONCOKB_API_TOKEN) to also run OncoKB in Script 3. Omit
--synlethdb_dir (or point it at a directory that doesn't have Human.SL.detailed.tsv /
Human.non.SL.detailed.tsv) to skip Script 5 cleanly, same as omitting --crispr_path skips
Script 4. Run with --help for every tunable, including pass-throughs for each gate's
statistical parameters.
"""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
SCRIPT1 = THIS_DIR / "threshold_calibration.py"
SCRIPT2 = THIS_DIR / "gene_spearman_clinical_magnitude.py"
SCRIPT3 = THIS_DIR / "clinical_evidence_lookup.py"
SCRIPT4 = THIS_DIR / "depmap_crispr_correlation.py"
SCRIPT5 = THIS_DIR / "synlethdb_lookup.py"


def load_drug_configs(drugs_config_path: Path) -> List[Dict[str, Any]]:
    """Loads the per-drug CSV config (see module docstring for the required/optional
    columns). Raises a clear error if `drug` or `pige_base_dir` is missing for any row,
    rather than silently skipping it."""
    df = pd.read_csv(drugs_config_path, dtype=str)
    required = {"drug", "pige_base_dir"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"{drugs_config_path} is missing required column(s): {sorted(missing_cols)}")

    configs = []
    for i, row in df.iterrows():
        drug = row.get("drug")
        base_dir = row.get("pige_base_dir")
        if pd.isna(drug) or pd.isna(base_dir):
            raise ValueError(f"Row {i} of {drugs_config_path} is missing drug and/or pige_base_dir.")
        configs.append({
            "drug": drug.strip(),
            "pige_base_dir": base_dir.strip(),
            "cancer_type": (row.get("cancer_type") or "").strip() or None,
            "test_cohort": (row.get("test_cohort") or "").strip() or "gdsc0_true_test",
            "train_cohort": (row.get("train_cohort") or "").strip() or "ctrpv2",
            "training_metrics_dir": (row.get("training_metrics_dir") or "").strip() or None,
        })
    return configs


def _run(cmd: List[str], step_label: str) -> bool:
    """Runs one subprocess, streaming its output live, returning True on success (exit 0).
    A non-zero exit is reported but does NOT raise -- the orchestrator continues to the
    next drug/step rather than aborting an entire multi-drug batch over one failure."""
    print(f"\n{'=' * 90}\n[orchestrator] {step_label}\n{'=' * 90}")
    print("[orchestrator] " + " ".join(cmd))
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"[orchestrator][!] {step_label} exited with code {result.returncode} -- "
              f"continuing to the next step/drug rather than aborting the whole batch.")
        return False
    return True


def run_one_drug(
    drug_config: Dict[str, Any],
    out_dir: Path,
    model_csv: Optional[Path],
    mutation_csv: Optional[Path],
    expression_csv: Optional[Path],
    crispr_path: Optional[Path],
    oncokb_api_token: Optional[str],
    synlethdb_dir: Optional[Path],
    extra_gate1234_args: List[str],
    skip_script2: bool,
    skip_script3: bool,
    skip_script4: bool,
    skip_script5: bool,
) -> None:
    drug = drug_config["drug"]
    drug_out_dir = out_dir / drug
    drug_out_dir.mkdir(parents=True, exist_ok=True)
    output_tag = drug_config["cancer_type"] or "AllCohorts"

    # -------------------------------------------------------------------------------------------
    # Script 1 -- Gates 0-4 (always runs; everything downstream depends on its output).
    # -------------------------------------------------------------------------------------------
    drugs_list_path = drug_out_dir / f"_drugs_list_{drug}.txt"
    drugs_list_path.write_text(drug + "\n")

    cmd1 = [
        sys.executable, str(SCRIPT1),
        "--drugs_list", str(drugs_list_path),
        "--pige_base_dir", drug_config["pige_base_dir"],
        "--test_cohort", drug_config["test_cohort"],
        "--train_cohort", drug_config["train_cohort"],
        "--out_dir", str(drug_out_dir),
    ]
    if drug_config["cancer_type"]:
        if model_csv is None:
            print(f"[orchestrator][!] {drug}: cancer_type='{drug_config['cancer_type']}' given but no "
                  f"--model_csv passed to the orchestrator -- skipping this drug entirely.")
            return
        cmd1 += ["--cancer_type", drug_config["cancer_type"], "--model_csv", str(model_csv)]
    if drug_config["training_metrics_dir"]:
        cmd1 += ["--training_metrics_dir", drug_config["training_metrics_dir"]]
    cmd1 += extra_gate1234_args

    ok = _run(cmd1, f"{drug}: Script 1 (Gates 0-4)")
    if not ok:
        return

    calibration_results_path = drug_out_dir / f"Calibration_Gates0to4_{output_tag}.csv"
    if not calibration_results_path.exists():
        print(f"[orchestrator][!] {drug}: {calibration_results_path.name} was not produced "
              f"(no surviving entities and no Gate 0 result) -- skipping Scripts 2-4 for this drug.")
        return

    survivors = pd.read_csv(calibration_results_path)
    n_survivors = int(survivors["Call"].isin(
        ["Target", "Shield", "Same_Pathway_Overlap", "Synthetic_Lethal_Candidate"]
    ).sum()) if "Call" in survivors else 0
    print(f"[orchestrator] {drug}: {n_survivors} surviving entities (Call != 'None') -- "
          f"proceeding to Scripts 2-4 scoped to these.")
    if n_survivors == 0:
        print(f"[orchestrator] {drug}: nothing survived Gates 1-4 -- Scripts 2-4 would have nothing "
              f"to do, skipping them for this drug.")
        return

    # -------------------------------------------------------------------------------------------
    # Script 2 -- Gene-Level Spearman + Clinical Magnitude.
    # -------------------------------------------------------------------------------------------
    if not skip_script2:
        cmd2 = [
            sys.executable, str(SCRIPT2),
            "--calibration_results", str(calibration_results_path),
            "--pige_base_dir", drug_config["pige_base_dir"],
            "--test_cohort", drug_config["test_cohort"],
            "--out_dir", str(drug_out_dir),
        ]
        if mutation_csv:
            cmd2 += ["--mutation_csv", str(mutation_csv)]
        if expression_csv:
            cmd2 += ["--expression_csv", str(expression_csv)]
        _run(cmd2, f"{drug}: Script 2 (Gene-Level Spearman + Clinical Magnitude)")

    # -------------------------------------------------------------------------------------------
    # Script 3 -- CIViC + DGIdb + OncoKB.
    # -------------------------------------------------------------------------------------------
    if not skip_script3:
        cmd3 = [
            sys.executable, str(SCRIPT3),
            "--calibration_results", str(calibration_results_path),
            "--drug_name", drug,
            "--out_dir", str(drug_out_dir),
        ]
        if oncokb_api_token:
            cmd3 += [
                "--oncokb_api_token", oncokb_api_token,
                "--pige_base_dir", drug_config["pige_base_dir"],
                "--test_cohort", drug_config["test_cohort"],
            ]
            if mutation_csv:
                cmd3 += ["--mutation_csv", str(mutation_csv)]
        _run(cmd3, f"{drug}: Script 3 (CIViC + DGIdb + OncoKB)")

    # -------------------------------------------------------------------------------------------
    # Script 4 -- DepMap CRISPR correlation.
    # -------------------------------------------------------------------------------------------
    if not skip_script4:
        if crispr_path is None:
            print(f"[orchestrator] {drug}: no --crispr_path given -- skipping Script 4.")
        else:
            cmd4 = [
                sys.executable, str(SCRIPT4),
                "--calibration_results", str(calibration_results_path),
                "--pige_base_dir", drug_config["pige_base_dir"],
                "--drug_name", drug,
                "--test_cohort", drug_config["test_cohort"],
                "--crispr_path", str(crispr_path),
                "--out_dir", str(drug_out_dir),
            ]
            if drug_config["cancer_type"] and model_csv:
                cmd4 += ["--lineage", drug_config["cancer_type"], "--model_csv", str(model_csv)]
            _run(cmd4, f"{drug}: Script 4 (DepMap CRISPR correlation)")

    # -------------------------------------------------------------------------------------------
    # Script 5 -- SynLethDB cross-reference (Double_Gene Synthetic_Lethal_Candidate pairs only).
    # -------------------------------------------------------------------------------------------
    if not skip_script5:
        if synlethdb_dir is None:
            print(f"[orchestrator] {drug}: no --synlethdb_dir given -- skipping Script 5.")
        elif not (synlethdb_dir / "Human.SL.detailed.tsv").exists() or not (synlethdb_dir / "Human.non.SL.detailed.tsv").exists():
            print(f"[orchestrator] {drug}: {synlethdb_dir} does not contain both Human.SL.detailed.tsv "
                  f"and Human.non.SL.detailed.tsv -- skipping Script 5.")
        else:
            cmd5 = [
                sys.executable, str(SCRIPT5),
                "--calibration_results", str(calibration_results_path),
                "--drug_name", drug,
                "--synlethdb_dir", str(synlethdb_dir),
                "--out_dir", str(drug_out_dir),
            ]
            _run(cmd5, f"{drug}: Script 5 (SynLethDB cross-reference)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PIGE Calibration Pipeline -- Script 5: orchestrates Scripts 1-4 for a list of drugs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--drugs_config", required=True,
                         help="Per-drug CSV config (columns: drug, pige_base_dir, and optionally "
                              "cancer_type/test_cohort/train_cohort/training_metrics_dir). See module docstring.")
    parser.add_argument("--out_dir", required=True, help="Each drug gets its own <out_dir>/<drug>/ subfolder.")

    parser.add_argument("--model_csv", default=None, help="DepMap Model.csv -- needed for any drug config row that sets cancer_type.")
    parser.add_argument("--mutation_csv", default=None, help="DepMap OmicsSomaticMutations.csv, for Scripts 2 and 3.")
    parser.add_argument("--expression_csv", default=None, help="DepMap expression TPM csv, for Script 2.")
    parser.add_argument("--crispr_path", default=None, help="DepMap CRISPRGeneEffect.csv, for Script 4.")
    parser.add_argument("--oncokb_api_token", default=None,
                         help="OncoKB API token for Script 3. Falls back to the ONCOKB_API_TOKEN env var. "
                              "Omit to run Script 3 with CIViC+DGIdb only.")
    parser.add_argument("--synlethdb_dir", default=None,
                         help="Directory containing Human.SL.detailed.tsv and Human.non.SL.detailed.tsv, "
                              "for Script 5. Omit (or point at a directory missing either file) to skip "
                              "Script 5 cleanly.")

    parser.add_argument("--skip_script2", action="store_true")
    parser.add_argument("--skip_script3", action="store_true")
    parser.add_argument("--skip_script4", action="store_true")
    parser.add_argument("--skip_script5", action="store_true")

    parser.add_argument(
        "--gate1234_args", default="",
        help="Extra raw CLI arguments forwarded verbatim to Script 1 for every drug, as ONE "
             "shell-quoted string (e.g. --gate1234_args \"--alpha_fdr 0.1 --n_boot 300\"). "
             "Parsed with shlex, so quoting works the same as in a shell.",
    )
    args = parser.parse_args()
    extra_gate1234_args = shlex.split(args.gate1234_args)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    drug_configs = load_drug_configs(Path(args.drugs_config))
    print(f"[orchestrator] {len(drug_configs)} drug(s) loaded from {args.drugs_config}")

    oncokb_api_token = args.oncokb_api_token or os.environ.get("ONCOKB_API_TOKEN")

    for i, drug_config in enumerate(drug_configs):
        print(f"\n[orchestrator] ===== Drug {i + 1}/{len(drug_configs)}: {drug_config['drug']} =====")
        run_one_drug(
            drug_config, out_dir,
            model_csv=Path(args.model_csv) if args.model_csv else None,
            mutation_csv=Path(args.mutation_csv) if args.mutation_csv else None,
            expression_csv=Path(args.expression_csv) if args.expression_csv else None,
            crispr_path=Path(args.crispr_path) if args.crispr_path else None,
            oncokb_api_token=oncokb_api_token,
            synlethdb_dir=Path(args.synlethdb_dir) if args.synlethdb_dir else None,
            extra_gate1234_args=extra_gate1234_args,
            skip_script2=args.skip_script2, skip_script3=args.skip_script3, skip_script4=args.skip_script4,
            skip_script5=args.skip_script5,
        )

    print(f"\n[orchestrator] Done. Per-drug results in {out_dir.resolve()}/<drug>/")


if __name__ == "__main__":
    main()
