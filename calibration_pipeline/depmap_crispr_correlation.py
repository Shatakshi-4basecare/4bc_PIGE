"""
calibration_pipeline/depmap_crispr_correlation.py -- Script 4 of 6.

External ground-truth check: correlate this project's own virtual single-gene knockout
scores against DepMap's real CRISPR knockout data (Chronos scores), gene-by-gene, across
the cell lines common to both. Ported from PIGE_DepMap_CRISPR_Validation.py (logic
unchanged -- see that file's own docstring for the full rationale), adapted to this
pipeline's architecture: scoped to the Single_Gene entities that SURVIVED Script 1's Gates
0-4 (Call != "None"), rather than every gene in the raw_scores file, per the agreed
dependency order (Gate 0 -> Script 1 -> Scripts 2-4 scoped to survivors).

Why this exists: every stability/replication check elsewhere in this project (cluster
bootstrap, cross-cohort replication in Script 1) validates this project's own model against
ITSELF -- resampled or re-split versions of the same model's own output. A systematic bias
in the trained model would pass every one of those checks perfectly while still being
biologically wrong. This is the first check that compares a model output against something
measured in a REAL lab, independent of this model entirely: DepMap's CRISPR knockout screen
(Chronos score -- more negative means the real cell line's growth was hurt more by really
deleting that gene; ~0 means no effect; no drug involved at all).

This ONLY works for Single_Gene entities -- one real gene per column, directly matchable to
one DepMap CRISPR column. Single_Pathway, Double_Gene, and Double_Pathway entities have no
1:1 CRISPR equivalent and are not looked up here.

Caveats, carried over unchanged (do not silently drop these when reading the output):
  1. Common-essential genes (e.g. ribosomal proteins) kill almost every cell line regardless
     of context -- flagged (Common_Essential_Flag) via a fixed-panel check against the FULL
     DepMap reference panel (or a lineage-restricted subset), not excluded outright.
  2. A LOW or near-zero correlation for a given gene is NOT evidence the model is wrong --
     drug-sensitivity modulation and survival essentiality are different biological
     properties. A HIGH correlation is reassuring; a low one is inconclusive, not damning.
  3. Sign convention is gene-specific, not universal -- a positive virtual score (baseline
     minus knockout prediction) and a more-negative Chronos score are not on a shared
     convention. Never read "same sign = model agrees with CRISPR" as a blanket rule.

This script does NOT touch src/.

USAGE
-----
    python calibration_pipeline/depmap_crispr_correlation.py ^
        --calibration_results calibration_pipeline/output/Alpelisib/Calibration_Gates0to4_Breast.csv ^
        --pige_base_dir "data/output_data/train_test_batch_results_latest/batch4_alpelisib-20261227T212853Z-1-001/batch4_alpelisib" ^
        --crispr_path DepMap/CRISPRGeneEffect.csv ^
        --out_dir calibration_pipeline/output/Alpelisib

(PowerShell/cmd line-continuation is "^"; use a backslash on the same command in bash/WSL.)
Add --lineage Breast --model_csv data/input_data/Model.csv to restrict the common-essential
reference panel to one lineage instead of the full DepMap panel. Run with --help for every
tunable.
"""

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

KO_FOLDER = "SingleGeneKO"


def load_crispr_gene_effect(crispr_path: Path) -> pd.DataFrame:
    """Load DepMap CRISPRGeneEffect.csv. Columns are headered 'SYMBOL (ENTREZ_ID)' -- strip
    the Entrez suffix so columns match the plain gene symbols used in this project's
    raw_scores files. Unchanged from PIGE_DepMap_CRISPR_Validation.py."""
    df = pd.read_csv(crispr_path, index_col=0)
    df.columns = [c.split(" (")[0] for c in df.columns]
    dupe_mask = df.columns.duplicated(keep="first")
    if dupe_mask.any():
        dropped = sorted(set(df.columns[dupe_mask]))
        preview = dropped[:10]
        suffix = "..." if len(dropped) > 10 else ""
        print(f"[!] Dropping {int(dupe_mask.sum())} duplicate-symbol CRISPR columns after "
              f"stripping Entrez IDs: {preview}{suffix}")
        df = df.loc[:, ~dupe_mask]
    return df


def determine_common_essential_genes(
    reference_df: pd.DataFrame, genes: List[str], essential_threshold: float, essential_fraction: float,
) -> Dict[str, bool]:
    """Unchanged from PIGE_DepMap_CRISPR_Validation.py -- flags a gene common-essential if its
    Chronos score is below essential_threshold in >=essential_fraction of the FULL (or
    lineage-restricted) DepMap reference panel, not just this drug's small cohort."""
    sub = reference_df[genes]
    frac_essential = (sub < essential_threshold).mean(axis=0)
    return (frac_essential >= essential_fraction).to_dict()


def correlate_gene(
    gene: str, raw_scores_df: pd.DataFrame, crispr_df: pd.DataFrame,
    matched_cell_lines: List[str], min_cell_lines: int,
) -> Dict[str, Any]:
    """Unchanged from PIGE_DepMap_CRISPR_Validation.py -- Spearman correlation between this
    gene's virtual knockout score and its real CRISPR Chronos score, across matched cell lines."""
    virtual = raw_scores_df.loc[matched_cell_lines, gene]
    real = crispr_df.loc[matched_cell_lines, gene]
    paired = pd.concat([virtual.rename("virtual"), real.rename("real")], axis=1).dropna()
    if len(paired) < min_cell_lines:
        return {"Gene": gene, "N_Cell_Lines": int(len(paired)), "Spearman_R": np.nan, "Spearman_P": np.nan}
    r, p = spearmanr(paired["virtual"], paired["real"])
    return {"Gene": gene, "N_Cell_Lines": int(len(paired)), "Spearman_R": round(float(r), 4), "Spearman_P": float(p)}


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """Unchanged from PIGE_DepMap_CRISPR_Validation.py."""
    order = np.argsort(pvals)
    ranked = pvals[order]
    m = len(ranked)
    q = ranked * m / (np.arange(m) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    q_full = np.empty(m)
    q_full[order] = q
    return q_full


def load_single_gene_survivors(calibration_results: pd.DataFrame) -> List[str]:
    survivors = calibration_results[
        (calibration_results["Perturbation"] == "Single_Gene")
        & (calibration_results["Call"].isin(["Target", "Shield"]))
    ]
    return sorted(set(survivors["Entity"].dropna().astype(str)))


def run_crispr_correlation(
    survivor_genes: List[str],
    raw_scores_path: Path,
    crispr_path: Path,
    model_path: Optional[Path] = None,
    lineage: Optional[str] = None,
    min_cell_lines: int = 10,
    essential_threshold: float = -0.5,
    essential_fraction: float = 0.90,
) -> pd.DataFrame:
    """Same core logic as PIGE_DepMap_CRISPR_Validation.py's run_crispr_validation(), with
    `matched_genes` restricted to `survivor_genes` (Script 1's Single_Gene Target/Shield
    calls) intersected with what's actually in both files, instead of every gene in
    raw_scores_path. Common-essential flagging still uses the FULL (or lineage-restricted)
    reference panel regardless of scoping -- that question ("is this gene essential
    everywhere") needs the full DepMap panel, not just the survivor list.
    """
    raw_scores_df = pd.read_csv(raw_scores_path, index_col=0)
    crispr_df = load_crispr_gene_effect(crispr_path)

    essential_reference_df = crispr_df
    if lineage is not None:
        if model_path is None:
            raise ValueError("lineage filter requires model_path (Model.csv) to be provided.")
        model_df = pd.read_csv(model_path, index_col="ModelID")
        lineage_ids = model_df.index[model_df["OncotreeLineage"] == lineage]
        essential_reference_df = crispr_df.loc[crispr_df.index.intersection(lineage_ids)]
        print(f"[*] Common-essential reference panel restricted to lineage='{lineage}': "
              f"{len(essential_reference_df)} cell lines (of {len(crispr_df)} total in DepMap panel)")

    matched_cell_lines = sorted(set(raw_scores_df.index) & set(crispr_df.index))
    matched_genes = sorted(set(survivor_genes) & set(raw_scores_df.columns) & set(crispr_df.columns))
    missing_genes = sorted(set(survivor_genes) - set(matched_genes))

    print(f"[*] {len(survivor_genes)} Single_Gene survivors -> {len(matched_genes)} matched against "
          f"both raw_scores and DepMap CRISPR columns ({len(missing_genes)} not found in one or the other"
          f"{': ' + ', '.join(missing_genes[:10]) + ('...' if len(missing_genes) > 10 else '') if missing_genes else ''}).")
    print(f"[*] Matched {len(matched_cell_lines)} cell lines "
          f"(of {len(raw_scores_df)} in raw_scores, {len(crispr_df)} in DepMap CRISPR panel)")

    if not matched_genes:
        return pd.DataFrame()
    if len(matched_cell_lines) < min_cell_lines:
        raise ValueError(
            f"Only {len(matched_cell_lines)} matched cell lines, below min_cell_lines="
            f"{min_cell_lines} -- per-gene correlations would not be reliable at this N."
        )

    common_essential = determine_common_essential_genes(
        essential_reference_df, matched_genes, essential_threshold, essential_fraction,
    )

    rows = []
    for gene in matched_genes:
        result = correlate_gene(gene, raw_scores_df, crispr_df, matched_cell_lines, min_cell_lines)
        result["Common_Essential_Flag"] = bool(common_essential.get(gene, False))
        rows.append(result)

    result_df = pd.DataFrame(rows)
    result_df["Spearman_Q_BH"] = np.nan
    valid = result_df["Spearman_P"].notna()
    if valid.sum() > 0:
        result_df.loc[valid, "Spearman_Q_BH"] = benjamini_hochberg(result_df.loc[valid, "Spearman_P"].to_numpy())

    return result_df.sort_values("Spearman_R", ascending=False, na_position="last")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "PIGE Calibration Pipeline -- Script 4: DepMap CRISPR Chronos correlation for "
            "Single_Gene entities that survived Script 1 (Call != 'None')."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--calibration_results", required=True,
                         help="Script 1's combined output CSV (Calibration_Gates0to4_<tag>.csv).")
    parser.add_argument("--pige_base_dir", required=True, help="Same base dir passed to Script 1 for this drug.")
    parser.add_argument("--drug_name", required=True,
                         help="Drug name, used to locate this drug's SingleGeneKO raw_scores file.")
    parser.add_argument("--test_cohort", default="gdsc0_true_test")
    parser.add_argument("--crispr_path", required=True, help="Path to DepMap CRISPRGeneEffect.csv.")
    parser.add_argument("--model_csv", default=None, help="Path to DepMap Model.csv. Only read when --lineage is set.")
    parser.add_argument("--lineage", default=None,
                         help="Optional OncotreeLineage (e.g. 'Breast') to restrict the common-essential "
                              "reference panel to. Default: use the full DepMap panel (all cancer types).")
    parser.add_argument("--min_cell_lines", type=int, default=10)
    parser.add_argument("--essential_threshold", type=float, default=-0.5)
    parser.add_argument("--essential_fraction", type=float, default=0.90)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    raw_scores_path = (
        Path(args.pige_base_dir) / KO_FOLDER / args.test_cohort / "raw_scores"
        / f"{args.drug_name}_{args.test_cohort}_knockout_raw_scores.csv"
    )

    calibration_results = pd.read_csv(args.calibration_results)
    survivor_genes = load_single_gene_survivors(calibration_results)
    print(f"[*] {len(survivor_genes)} unique Single_Gene survivors (Call in Target/Shield) to correlate")
    if not survivor_genes:
        print("[*] Nothing to do.")
        return
    if not raw_scores_path.exists():
        print(f"[!] {raw_scores_path} not found -- cannot run.")
        return

    result_df = run_crispr_correlation(
        survivor_genes, raw_scores_path, Path(args.crispr_path),
        model_path=Path(args.model_csv) if (args.lineage and args.model_csv) else None,
        lineage=args.lineage, min_cell_lines=args.min_cell_lines,
        essential_threshold=args.essential_threshold, essential_fraction=args.essential_fraction,
    )

    if result_df.empty:
        print("\n[*] No survivor genes matched both raw_scores and the DepMap CRISPR panel -- nothing to write.")
        return

    csv_path = out_path / "DepMap_CRISPR_Correlation.csv"
    result_df.to_csv(csv_path, index=False)
    print(f"\n[*] Per-gene CRISPR correlation written to {csv_path.resolve()}")

    excel_path = out_path / "DepMap_CRISPR_Correlation.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        result_df.to_excel(writer, sheet_name="Results", index=False)
    print(f"[*] Combined Excel workbook (single sheet) written to {excel_path.resolve()}")

    n_essential = int(result_df["Common_Essential_Flag"].sum())
    n_sig = int((result_df["Spearman_Q_BH"] <= 0.05).sum())
    n_tested = int(result_df["Spearman_P"].notna().sum())
    print(f"[*] {len(result_df)} genes matched; {n_tested} had >= {args.min_cell_lines} paired cell "
          f"lines and were tested; {n_essential} flagged common-essential; {n_sig} significant at q<=0.05")

    print("\n[!] SIGN-CONVENTION CAVEAT: a positive Spearman_R here does not universally mean "
          "'the model agrees with CRISPR' or 'disagrees' -- virtual score sign (baseline minus "
          "knockout prediction, drug-response-specific) and Chronos score sign (always "
          "more-negative = more essential, drug-independent) are not on a shared convention. "
          "Check a known gene's sign by hand before reading directionality into any single gene's result.")
    print(f"\n[*] Done. Results in {out_path.resolve()}")


if __name__ == "__main__":
    main()
