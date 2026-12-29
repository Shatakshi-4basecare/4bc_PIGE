"""
calibration_pipeline/gene_spearman_clinical_magnitude.py -- Script 2 of 6.

Two DIAGNOSTIC checks, neither a pass/fail gate -- both reported ALONGSIDE Script 1's
(threshold_calibration.py) Gate 0-4 Call, as additional real-world-ground-truth context for
entities that already survived Gates 1-4:

1. GENE-LEVEL SPEARMAN -- does an entity's own per-cell-line knockout score actually track
   real measured drug response? Applies to EVERY perturbation type (Single_Gene,
   Single_Pathway, Double_Gene, Double_Pathway) -- the raw_scores file's `actual_aac` column
   exists regardless of entity type. This is the SAME formula already computed in production
   (src/model_interpretability/model_pathway_and_gene_interpretability.py's
   `spearman_corr_vs_actual_aac`: `spearmanr(entity_scores, actual_aac)` after an inner-join
   dropna), with this project's established min_n_per_entity=8 minimum added before trusting
   a result (production code applies none).

2. CLINICAL MAGNITUDE (ported unchanged from PIGE_Threshold_Calibration_ClinicalMagnitude.py
   -- see that file's own docstring for the full rationale): mutation-conditioned real AAC
   gap (does ACTUALLY carrying a mutation in this gene move real, measured drug response?),
   its bootstrap reliability check, an expression-conditioned correlation (for
   dosage-sensitive genes), and the ratio expressing a candidate's own knockout effect as a
   fraction of that real-world gap. This needs exactly one HugoSymbol to look up mutation
   status / expression against, so it ONLY applies to Single_Gene entities -- Single_Pathway,
   Double_Gene, and Double_Pathway rows get blank Clinical_Magnitude_* columns, never a
   silently-approximated one (e.g. averaging a pathway's member genes' gaps would invent a
   number this module was never validated to produce).

SCOPE -- per the agreed 5-script architecture's dependency order: this script is meant to run
on the entities that SURVIVED Script 1 (Call != "None"), not blindly across every entity in
the universe (~2,000 genes) -- per PIGE_Threshold_Calibration_ClinicalMagnitude.py's own
docstring ("meant to be called once per (drug, gene) pair of interest ... not run blindly
across every one of ~2,000 genes"). Pass Script 1's combined output CSV via
--calibration_results; this script filters to Call != "None" before doing any of the
comparatively expensive real-data lookups (chunked mutation-file scans, expression-file reads).

This script does its OWN raw-scores and omics loading, independent of Script 1's
load_cohort() (which deliberately drops `actual_aac`/`predicted_aac` before Gate 1-4
calibration) -- an accepted duplication, since this script needs exactly the columns Script 1
throws away. It does NOT touch src/.

USAGE
-----
    python calibration_pipeline/gene_spearman_clinical_magnitude.py ^
        --calibration_results calibration_pipeline/output/Alpelisib/Calibration_Gates0to4_Breast.csv ^
        --pige_base_dir "data/output_data/train_test_batch_results_latest/batch4_alpelisib-20261227T212853Z-1-001/batch4_alpelisib" ^
        --mutation_csv data/input_data/OmicsSomaticMutations.csv ^
        --expression_csv data/input_data/OmicsExpressionProteinCodingGenesTPMLogp1BatchCorrected.csv ^
        --out_dir calibration_pipeline/output/Alpelisib

(PowerShell/cmd line-continuation is "^"; use a backslash on the same command in bash/WSL.)
`--calibration_results` is Script 1's combined output CSV (NOT the .xlsx). `--pige_base_dir`
must be the SAME directory passed to Script 1 for this drug, so raw_scores are read from the
identical cohort. Run with --help for every tunable.
"""

import argparse
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

warnings.filterwarnings("ignore")

MIN_GROUP_N = 8          # matches this project's established min_n_per_entity (Wilcoxon, Script 1)
MIN_N_EXPRESSION = 10
MIN_N_PER_ENTITY = 8      # Gene-Level Spearman's own minimum, same convention

KO_FOLDERS = {
    "Single_Pathway": "SinglePathwayKO",
    "Single_Gene": "SingleGeneKO",
    "Double_Pathway": "DoublePathwayKO",
    "Double_Gene": "DoubleGeneKO",
}


# =================================================================================================
# Gene-Level Spearman -- applies to every perturbation type.
# =================================================================================================

def load_raw_scores_with_ground_truth(raw_scores_path: Path) -> Optional[pd.DataFrame]:
    """Loads one raw_scores CSV WITHOUT dropping `actual_aac`/`predicted_aac` -- unlike
    Script 1's load_cohort(), which drops them before Gate 1-4 calibration. Returns None if
    the file is missing or has no `actual_aac` column at all (nothing to correlate against)."""
    if not raw_scores_path.exists():
        return None
    df = pd.read_csv(raw_scores_path, index_col=0)
    if "actual_aac" not in df.columns:
        return None
    return df


def compute_gene_level_spearman(
    raw_df: pd.DataFrame, entities: List[str], min_n_per_entity: int = MIN_N_PER_ENTITY,
) -> Dict[str, Dict[str, Any]]:
    """Gene-Level Spearman for a list of entities already loaded in `raw_df` (one raw_scores
    frame for one (drug, perturbation, cohort) combination). Same formula as production's
    `spearman_corr_vs_actual_aac`: inner-join each entity's column with `actual_aac`, dropna,
    Spearman correlation -- with an explicit min_n_per_entity gate added (production applies
    none), consistent with every other per-entity test in this pipeline.

    Returns {entity: {"N": int, "Rho": float|None, "P_Value": float|None, "Warning": str|None}}.
    """
    actual_aac = raw_df["actual_aac"]
    results: Dict[str, Dict[str, Any]] = {}
    for entity in entities:
        if entity not in raw_df.columns:
            results[entity] = {
                "N": 0, "Rho": None, "P_Value": None,
                "Warning": "Entity column not found in this cohort's raw_scores file.",
            }
            continue
        combined = pd.concat(
            [raw_df[entity].rename("scores"), actual_aac.rename("actual_aac")], axis=1
        ).dropna()
        n = len(combined)
        if n < min_n_per_entity:
            results[entity] = {
                "N": n, "Rho": None, "P_Value": None,
                "Warning": f"Only {n} cell lines with both a score and actual_aac -- below "
                           f"min_n_per_entity={min_n_per_entity}.",
            }
            continue
        rho, p_val = spearmanr(combined["scores"], combined["actual_aac"])
        results[entity] = {
            "N": n, "Rho": round(float(rho), 4) if pd.notna(rho) else None,
            "P_Value": round(float(p_val), 6) if pd.notna(p_val) else None, "Warning": None,
        }
    return results


# =================================================================================================
# Clinical Magnitude -- ported, unchanged in logic, from PIGE_Threshold_Calibration_ClinicalMagnitude.py.
# Single_Gene entities only (needs exactly one HugoSymbol to look up mutation/expression against).
# =================================================================================================

def load_mutation_status_batch(
    mutation_csv_path: Path, gene_symbols: Set[str], cell_lines: list, chunksize: int = 500_000,
) -> Dict[str, Set[str]]:
    """Batched version of ClinicalMagnitude.py's load_mutation_status(): scans
    OmicsSomaticMutations.csv ONCE for every gene in `gene_symbols` simultaneously, instead of
    once per gene. With dozens of Single_Gene survivors per drug, calling the original
    per-gene version would re-scan this multi-million-row file once per gene -- wasteful when
    the only difference is which HugoSymbol values are kept.

    Returns {gene_symbol: set of ModelIDs carrying >=1 mutation in that gene, restricted to
    `cell_lines`}. A gene with zero mutant cell lines in this cohort still gets an (empty) entry.
    """
    cell_lines_set = set(cell_lines)
    result: Dict[str, Set[str]] = {g: set() for g in gene_symbols}
    if not gene_symbols:
        return result
    for chunk in pd.read_csv(mutation_csv_path, usecols=["HugoSymbol", "ModelID"], chunksize=chunksize):
        hit = chunk[chunk["HugoSymbol"].isin(gene_symbols) & chunk["ModelID"].isin(cell_lines_set)]
        if len(hit):
            for gene, group in hit.groupby("HugoSymbol"):
                result[gene].update(group["ModelID"].unique().tolist())
    return result


def compute_mutation_conditioned_gap(
    actual_aac: pd.Series, mutant_ids: set, stat: str = "median", min_group_n: int = MIN_GROUP_N,
) -> Tuple[Optional[float], Dict[str, Any]]:
    """Unchanged from PIGE_Threshold_Calibration_ClinicalMagnitude.py -- see that file's
    docstring for the full rationale (conditioning on real mutation status, not a top/bottom
    actual_aac split, to avoid confounding by tissue/other mutations/assay noise)."""
    mutant_ids_present = [c for c in actual_aac.index if c in mutant_ids]
    wildtype_ids = [c for c in actual_aac.index if c not in mutant_ids]
    n_mut, n_wt = len(mutant_ids_present), len(wildtype_ids)

    diagnostic: Dict[str, Any] = {"N_Mutant": n_mut, "N_Wildtype": n_wt, "Stat": stat}
    if n_mut < min_group_n or n_wt < min_group_n:
        diagnostic.update({
            "Gap": None, "Mann_Whitney_p": None,
            "Warning": (f"Only {n_mut} mutant / {n_wt} wildtype cell lines -- below "
                        f"min_group_n={min_group_n} on at least one side."),
        })
        return None, diagnostic

    mut_vals = actual_aac.loc[mutant_ids_present]
    wt_vals = actual_aac.loc[wildtype_ids]
    center_fn = np.median if stat == "median" else np.mean
    mut_center, wt_center = float(center_fn(mut_vals)), float(center_fn(wt_vals))
    gap = mut_center - wt_center
    try:
        _, p_val = mannwhitneyu(mut_vals, wt_vals, alternative="two-sided")
    except ValueError:
        p_val = np.nan

    diagnostic.update({
        "Mutant_Center": round(mut_center, 6), "Wildtype_Center": round(wt_center, 6),
        "Gap": round(gap, 6),
        "Mann_Whitney_p": round(float(p_val), 6) if not np.isnan(p_val) else None,
    })
    return gap, diagnostic


def compute_gap_bootstrap_ci(
    actual_aac: pd.Series, mutant_ids: set, stat: str = "median", n_boot: int = 2000,
    alpha: float = 0.05, rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    """Unchanged from PIGE_Threshold_Calibration_ClinicalMagnitude.py -- reliability check for
    compute_mutation_conditioned_gap()'s point estimate: resamples each group independently,
    reports whether the 95% CI on the gap excludes zero."""
    if rng is None:
        rng = np.random.default_rng(42)
    mutant_ids_present = [c for c in actual_aac.index if c in mutant_ids]
    wildtype_ids = [c for c in actual_aac.index if c not in mutant_ids]
    n_mut, n_wt = len(mutant_ids_present), len(wildtype_ids)

    if n_mut < 2 or n_wt < 2:
        return {
            "N_Mutant": n_mut, "N_Wildtype": n_wt, "Point_Gap": None,
            "Bootstrap_CI_95": None, "CI_Excludes_Zero": False,
            "Warning": f"Only {n_mut} mutant / {n_wt} wildtype -- too few to bootstrap at all.",
        }

    mut_vals = actual_aac.loc[mutant_ids_present].to_numpy()
    wt_vals = actual_aac.loc[wildtype_ids].to_numpy()
    center_fn = np.median if stat == "median" else np.mean
    point_gap = float(center_fn(mut_vals) - center_fn(wt_vals))

    boot_gaps = np.empty(n_boot)
    for i in range(n_boot):
        mut_resample = rng.choice(mut_vals, size=n_mut, replace=True)
        wt_resample = rng.choice(wt_vals, size=n_wt, replace=True)
        boot_gaps[i] = center_fn(mut_resample) - center_fn(wt_resample)

    lo, hi = np.percentile(boot_gaps, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    ci_excludes_zero = (lo > 0) or (hi < 0)
    return {
        "N_Mutant": n_mut, "N_Wildtype": n_wt, "Point_Gap": round(point_gap, 6),
        "Bootstrap_CI_95": (round(float(lo), 6), round(float(hi), 6)),
        "CI_Excludes_Zero": bool(ci_excludes_zero), "Warning": None,
    }


def find_expression_column(expression_header: List[str], gene_symbol: str) -> Optional[str]:
    """Expression file's columns are named "GENE (ENTREZ_ID)" (confirmed directly against the
    real file's header, e.g. "PIK3CA (5290)"). Matches on an exact "{gene_symbol} (" prefix to
    avoid a substring false-match (e.g. "PIK3CA" must not match a column for a different gene
    that merely contains "PIK3CA" as a substring)."""
    prefix = f"{gene_symbol} ("
    matches = [c for c in expression_header if c.startswith(prefix)]
    return matches[0] if matches else None


def compute_expression_conditioned_correlation(
    actual_aac: pd.Series, gene_expression: pd.Series, min_n: int = MIN_N_EXPRESSION,
) -> Tuple[Optional[float], Dict[str, Any]]:
    """Unchanged from PIGE_Threshold_Calibration_ClinicalMagnitude.py."""
    aligned = pd.concat(
        [actual_aac.rename("actual_aac"), gene_expression.rename("expression")], axis=1, join="inner"
    ).dropna()
    n = len(aligned)
    if n < min_n:
        return None, {"N": n, "Rho": None, "P_Value": None,
                       "Warning": f"Only {n} cell lines with both expression and actual_aac -- "
                                  f"below min_n={min_n}."}
    rho, p_val = spearmanr(aligned["actual_aac"], aligned["expression"])
    return float(rho), {"N": n, "Rho": round(float(rho), 4), "P_Value": round(float(p_val), 6)}


def clinical_magnitude_ratio(entity_effect: float, gap: Optional[float]) -> Optional[float]:
    """Unchanged from PIGE_Threshold_Calibration_ClinicalMagnitude.py."""
    if gap is None or gap == 0:
        return None
    return float(entity_effect / gap)


# =================================================================================================
# Orchestration
# =================================================================================================

def run_script2(
    calibration_results: pd.DataFrame,
    base_dir: Path,
    test_cohort: str,
    mutation_csv: Optional[Path],
    expression_csv: Optional[Path],
    min_n_per_entity: int = MIN_N_PER_ENTITY,
    min_group_n: int = MIN_GROUP_N,
    min_n_expression: int = MIN_N_EXPRESSION,
    n_boot: int = 2000,
    rng: Optional[np.random.Generator] = None,
) -> pd.DataFrame:
    """Runs Gene-Level Spearman (every perturbation type) + Clinical Magnitude (Single_Gene
    only) for every surviving entity (Call != "None") in `calibration_results`, grouped by
    (Drug, Perturbation) so each raw_scores file is loaded exactly once, and (for Clinical
    Magnitude) by Drug so the mutation file is scanned exactly once per drug for every needed
    gene simultaneously rather than once per gene.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    survivors = calibration_results[
        calibration_results["Call"].isin(
            ["Target", "Shield", "Same_Pathway_Overlap", "Synthetic_Lethal_Candidate"]
        )
    ].copy()
    if survivors.empty:
        print("[*] No surviving entities (Call != 'None') in the calibration results -- nothing to do.")
        return pd.DataFrame()

    expression_header: Optional[List[str]] = None
    if expression_csv is not None and expression_csv.exists():
        expression_header = pd.read_csv(expression_csv, nrows=0).columns.tolist()

    rows: List[Dict[str, Any]] = []

    for (drug, pert_type), group in survivors.groupby(["Drug", "Perturbation"]):
        folder = KO_FOLDERS.get(pert_type)
        if folder is None:
            continue
        raw_path = base_dir / folder / test_cohort / "raw_scores" / f"{drug}_{test_cohort}_knockout_raw_scores.csv"
        raw_df = load_raw_scores_with_ground_truth(raw_path)
        if raw_df is None:
            print(f"    [!] {drug}/{pert_type}: {raw_path.name} missing or has no actual_aac column -- "
                  f"skipping Gene-Level Spearman and Clinical Magnitude for these {len(group)} entities.")
            for _, row in group.iterrows():
                rows.append({**row.to_dict(), "Gene_Spearman_Warning": "raw_scores file unavailable"})
            continue

        entities = group["Entity"].tolist()
        spearman_results = compute_gene_level_spearman(raw_df, entities, min_n_per_entity=min_n_per_entity)

        # Clinical Magnitude: Single_Gene only, batched mutation lookup across every gene
        # surviving for this drug in this perturbation-type group.
        mutant_map: Dict[str, Set[str]] = {}
        if pert_type == "Single_Gene" and mutation_csv is not None and mutation_csv.exists():
            mutant_map = load_mutation_status_batch(
                mutation_csv, set(entities), raw_df.index.tolist(),
            )

        for _, row in group.iterrows():
            entity = row["Entity"]
            out_row: Dict[str, Any] = dict(row.to_dict())
            sp = spearman_results.get(entity, {"N": 0, "Rho": None, "P_Value": None, "Warning": "not computed"})
            out_row.update({
                "Gene_Spearman_N": sp["N"], "Gene_Spearman_Rho": sp["Rho"],
                "Gene_Spearman_P_Value": sp["P_Value"], "Gene_Spearman_Warning": sp["Warning"],
            })

            if pert_type != "Single_Gene":
                out_row.update({
                    "Clinical_Magnitude_Applicable": False,
                    "Clinical_Magnitude_Note": "Clinical Magnitude needs one HugoSymbol to look up real "
                                               "mutation/expression status against -- only computed for "
                                               "Single_Gene entities.",
                })
                rows.append(out_row)
                continue

            out_row["Clinical_Magnitude_Applicable"] = True
            mutant_ids = mutant_map.get(entity, set())
            gap, gap_diag = compute_mutation_conditioned_gap(
                raw_df["actual_aac"], mutant_ids, stat="median", min_group_n=min_group_n,
            )
            ci_diag = compute_gap_bootstrap_ci(
                raw_df["actual_aac"], mutant_ids, stat="median", n_boot=n_boot, rng=rng,
            )
            entity_effect = row.get("Median_Score")
            ratio = clinical_magnitude_ratio(entity_effect, gap) if gap is not None else None

            out_row.update({
                "Mutation_N_Mutant": gap_diag.get("N_Mutant"), "Mutation_N_Wildtype": gap_diag.get("N_Wildtype"),
                "Mutation_Gap": gap_diag.get("Gap"), "Mutation_Gap_MWU_p": gap_diag.get("Mann_Whitney_p"),
                "Mutation_Gap_CI_95": ci_diag.get("Bootstrap_CI_95"),
                "Mutation_Gap_CI_Excludes_Zero": ci_diag.get("CI_Excludes_Zero"),
                "Mutation_Gap_Warning": gap_diag.get("Warning") or ci_diag.get("Warning"),
                "Clinical_Magnitude_Ratio": round(ratio, 6) if ratio is not None else None,
            })

            if expression_header is not None:
                expr_col = find_expression_column(expression_header, entity)
                if expr_col is not None:
                    expr_series = pd.read_csv(
                        expression_csv, usecols=["Unnamed: 0", expr_col], index_col=0
                    )[expr_col].reindex(raw_df.index)
                    rho, expr_diag = compute_expression_conditioned_correlation(
                        raw_df["actual_aac"], expr_series, min_n=min_n_expression,
                    )
                    out_row.update({
                        "Expression_Corr_N": expr_diag.get("N"), "Expression_Corr_Rho": expr_diag.get("Rho"),
                        "Expression_Corr_P_Value": expr_diag.get("P_Value"),
                        "Expression_Corr_Warning": expr_diag.get("Warning"),
                    })
                else:
                    out_row["Expression_Corr_Warning"] = f"No expression column found for gene '{entity}'."

            rows.append(out_row)

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "PIGE Calibration Pipeline -- Script 2: Gene-Level Spearman (all perturbation types) "
            "+ Clinical Magnitude (Single_Gene only), run on the entities that survived Script 1's "
            "Gates 0-4 (Call != 'None')."
        ),
        epilog=(
            "Example:\n"
            "  python calibration_pipeline/gene_spearman_clinical_magnitude.py "
            "--calibration_results calibration_pipeline/output/Alpelisib/Calibration_Gates0to4_Breast.csv "
            "--pige_base_dir \"data/output_data/train_test_batch_results_latest/"
            "batch4_alpelisib-20261227T212853Z-1-001/batch4_alpelisib\" "
            "--mutation_csv data/input_data/OmicsSomaticMutations.csv "
            "--expression_csv data/input_data/OmicsExpressionProteinCodingGenesTPMLogp1BatchCorrected.csv "
            "--out_dir calibration_pipeline/output/Alpelisib"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--calibration_results", required=True,
                         help="Script 1's combined output CSV (Calibration_Gates0to4_<tag>.csv).")
    parser.add_argument("--pige_base_dir", required=True,
                         help="Same base dir passed to Script 1 for this drug.")
    parser.add_argument("--test_cohort", default="gdsc0_true_test",
                         help="Cohort to read raw_scores from (default: gdsc0_true_test, matching "
                              "Script 1's Gate 4 pass/fail cohort).")
    parser.add_argument("--mutation_csv", default=None, help="Path to DepMap OmicsSomaticMutations.csv.")
    parser.add_argument("--expression_csv", default=None,
                         help="Path to OmicsExpressionProteinCodingGenesTPMLogp1BatchCorrected.csv.")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--min_n_per_entity", type=int, default=MIN_N_PER_ENTITY)
    parser.add_argument("--min_group_n", type=int, default=MIN_GROUP_N)
    parser.add_argument("--min_n_expression", type=int, default=MIN_N_EXPRESSION)
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    base_dir = Path(args.pige_base_dir)
    mutation_csv = Path(args.mutation_csv) if args.mutation_csv else None
    expression_csv = Path(args.expression_csv) if args.expression_csv else None
    rng = np.random.default_rng(args.seed)

    calibration_results = pd.read_csv(args.calibration_results)
    print(f"[*] Loaded {len(calibration_results)} rows from {args.calibration_results}")

    result_df = run_script2(
        calibration_results, base_dir, args.test_cohort, mutation_csv, expression_csv,
        min_n_per_entity=args.min_n_per_entity, min_group_n=args.min_group_n,
        min_n_expression=args.min_n_expression, n_boot=args.n_boot, rng=rng,
    )

    if result_df.empty:
        print("\n[*] Nothing to write.")
        return

    csv_path = out_path / "Gene_Spearman_Clinical_Magnitude.csv"
    result_df.to_csv(csv_path, index=False)
    print(f"\n[*] Combined results written to {csv_path.resolve()}")

    excel_path = out_path / "Gene_Spearman_Clinical_Magnitude.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        result_df.to_excel(writer, sheet_name="Results", index=False)
    print(f"[*] Combined Excel workbook (single sheet) written to {excel_path.resolve()}")

    n_cm = int(result_df.get("Clinical_Magnitude_Applicable", pd.Series(dtype=bool)).sum())
    print(f"\n[*] Clinical Magnitude computed for {n_cm}/{len(result_df)} rows (Single_Gene entities only).")
    print(f"[*] Done. Results in {out_path.resolve()}")


if __name__ == "__main__":
    main()
