"""
calibration_pipeline/threshold_calibration.py -- Script 1 of 6: Gates 0-4
(statistical calibration & stability), consolidated from
PIGE_Threshold_Calibration_V2.py / _V3.py / _V4.py / _Medcouple.py / _EmpiricalFloor.py
into one clean implementation.

This replaces the V2->V3->V4 patch chain (V3 duplicates V2's Gate 2/3 code instead of
importing it; V4 imports Gate 1 bound functions from V2/Medcouple but has no Gate 2/3/4
of its own) with a single, non-duplicated pipeline. Nothing here is a new statistical
method -- every gate below is the SAME method already reviewed/validated in those five
files, just assembled in one place with the two corrections the user specified:

  - Gate 1 now ALWAYS uses medcouple (not double-MAD as a parallel option), an
    empirical/permutation-derived floor (not the flat 0.005 constant), and a
    cluster-bootstrap stability check upgraded from plain-percentile to BCa
    (bias-corrected and accelerated) confidence intervals via
    scipy.stats.bootstrap(method="BCa") -- see cluster_bootstrap_stability_gate_bca().
    Gate 3's per-entity bootstrap stays plain percentile (not upgraded): a median
    statistic is naturally less skewed than Gate 1's ratio statistic, so the BCa
    correction has much lower expected payoff there (decided in prior discussion,
    not re-litigated here).
  - Gate 4's PASS/FAIL criterion is the gdsc0_true_test cohort ALONE (CI-excludes-zero
    + FDR-significant + above the Gate-1 magnitude bound, i.e. the test cohort's own
    Call != "None"). ctrpv2 (the cohort the model was trained on) is calibrated and
    reported alongside purely for provenance/optimism-bias comparison -- it is NEVER
    required to independently pass. This is a deliberate change from V2/V3's
    compare_test_train_provenance(), which treated agreement between the two cohorts
    as part of the hit-calling logic; here only the test cohort's own result is the
    "Call", and the train-cohort comparison is an attached diagnostic column.

KNOWN, NOT-YET-FIXED LIMITATION carried into this script's output (deliberately, not
silently): Double_Pathway's synergy score (importance_double - (importance1 +
importance2), computed in src/model_interpretability/virtual_knockout.py) is known to
collapse to a float32-precision-dominated near-zero distribution with byte-identical
duplicate values across unrelated pathway pairs -- confirmed across Afatinib and
Alpelisib runs, both cohorts, "Drug-specific 95th percentile threshold: 0.0000" in the
production knockout logs. The fix (recasting the trained checkpoint to float64 for
inference and rerunning the knockout *scoring* step, not retraining) has NOT yet been
authorized/applied. Every Double_Pathway output row from this script is tagged with a
Precision_Caveat flag so this is never silently reported as a clean result.

Separately, DoubleGeneKO's ctrpv2 (train) cohort has its own, unrelated, previously
documented mislabeled-train-file bug (PIGE_Threshold_Calibration_V2_Explained.md): some
entity columns in that file are actually pathway-graph EDGE-importance entities that
leaked in from a different part of the pipeline, not real double-gene-KO pairs. Confirmed
mechanistically in src/model_interpretability/virtual_knockout.py: real double-KO pair
names are built as f"{entity1} <-> {entity2}" (line 361), while edge-importance entities
are built as f"{source_name} \u2192 {target_name}" (line 719, a plain right arrow) -- a
totally different naming convention from a totally different computation. This is
therefore DETECTABLE, not just flaggable: filter_mislabeled_double_gene_entities() below
drops any entity column containing that arrow character before Double_Gene/ctrpv2 is used
for Gate 4 provenance, and only prints a warning when such columns are actually found in
a given run (not unconditionally). Since ctrpv2 is provenance-only here, this was never
able to block a Double_Gene test-cohort Call regardless.

This script does NOT touch src/ -- it is a standalone consolidation living outside the
core package, per the agreed calibration_pipeline/ architecture.

USAGE
-----
Minimal example, real paths on this machine, for Alpelisib (a pan-cancer run -- 40 cell
lines spanning breast/lung/leukemia/etc., not restricted to one cancer type, and with no
ctrpv2 cohort generated for it here -- --cancer_type/--model_csv are omitted so every cell
line already in the raw_scores file is used as-is, and the missing ctrpv2 file is skipped
gracefully, leaving Gate 4's provenance columns blank for this drug):

    python calibration_pipeline/threshold_calibration.py ^
        --drugs_list calibration_pipeline/drugs_Alpelisib.txt ^
        --pige_base_dir data/output_data/interpretability2 ^
        --out_dir calibration_pipeline/output/Alpelisib

(PowerShell/cmd line-continuation is "^"; use a backslash on the same command in bash/WSL.)
`--drugs_list` is a plain text file, one drug name per line (matching the raw_scores
filename's drug segment exactly). `--pige_base_dir` must contain
SingleGeneKO/SinglePathwayKO/DoubleGeneKO/DoublePathwayKO subfolders, each with
<cohort>/raw_scores/<drug>_<cohort>_knockout_raw_scores.csv underneath -- confirmed this
machine's complete (all four perturbation types) Alpelisib set lives under
data/output_data/interpretability2/ (data/output_data/interpretability/ is missing
Alpelisib's SinglePathwayKO raw_scores, so it is NOT a complete source for this drug).

For a drug whose knockout run WAS restricted to one cancer type at generation time (e.g.
Afatinib's breast-specific interpretability_breast_train_test run, which also has a real
ctrpv2 cohort), add the cancer-type filter and both cohorts are compared:

    python calibration_pipeline/threshold_calibration.py ^
        --drugs_list drugs_list_test.txt ^
        --pige_base_dir data/output_data/interpretability_breast_train_test ^
        --cancer_type Breast --model_csv data/input_data/Model.csv ^
        --test_cohort gdsc0_true_test --train_cohort ctrpv2 ^
        --out_dir calibration_pipeline/output/Afatinib_Breast

Add `--training_metrics_dir <dir>` (searched recursively for
fold_*_metrics_<drug>.csv, written by src/train/plotting.py) to also populate Gate 0 --
omit it if that file isn't available for a given run; Gate 0 just reports "not found"
rather than failing. Run `python calibration_pipeline/threshold_calibration.py --help`
for every tunable (Gate 1's mc_k/floor_percentile/n_bootstrap_gate1, Gate 2's alpha_fdr,
Gate 3's n_boot, min_n/min_n_per_entity, etc.) -- all have the defaults described above.
"""

import argparse
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, mannwhitneyu
from scipy.stats import bootstrap as scipy_bootstrap

warnings.filterwarnings("ignore")

MAD_CONST = 1.4826  # scales MAD to be comparable to SD under normality (kept for the
                     # medcouple fallback's symmetric-MAD reference only; double-MAD
                     # itself is no longer offered as a parallel Gate 1 option)

# README.md's own documented pooled benchmarks (see README.md: "Spearman rho=0.84 in
# 5-fold cross-validation on CTRPv2 training data", "Spearman rho=0.56 on external GDSC2
# validation"). These are POOLED across drugs, not per-drug -- no per-drug benchmark
# table exists anywhere in this repo (searched and confirmed absent). Comparing one
# drug's own achieved Spearman against these is a soft, diagnostic signal only, never a
# hard pass/fail gate -- Gate 0 reports it, it does not block anything downstream.
README_BENCHMARK_SPEARMAN_CV = 0.84
README_BENCHMARK_SPEARMAN_EXTERNAL = 0.56

KO_FOLDERS = {
    "Single_Pathway": "SinglePathwayKO",
    "Single_Gene": "SingleGeneKO",
    "Double_Pathway": "DoublePathwayKO",
    "Double_Gene": "DoubleGeneKO",
}
DOUBLE_PERTURBATIONS = {"Double_Pathway", "Double_Gene"}


# =================================================================================================
# Shared utilities -- ported, not imported, from V2/V3/Medcouple/EmpiricalFloor/V4 (see each
# function's docstring for which file it was ported from; logic is unchanged unless noted).
# =================================================================================================

def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """Manual BH-FDR correction (no statsmodels dependency). Unchanged from V2/V3."""
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    if n == 0:
        return pvals
    order = np.argsort(pvals)
    ranked = pvals[order]
    bh = ranked * n / (np.arange(n) + 1)
    bh = np.minimum.accumulate(bh[::-1])[::-1]
    bh = np.clip(bh, 0, 1)
    q = np.empty(n)
    q[order] = bh
    return q


def bootstrap_median_ci(
    scores: np.ndarray, n_boot: int = 2000, alpha: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float]:
    """Gate 3 -- real bootstrap: resample n-from-n with replacement, percentile CI on the
    median. Unchanged from V2/V3. Kept as plain percentile (not upgraded to BCa) -- a
    median statistic is naturally less skewed than Gate 1's ratio statistic, so BCa's
    bias/acceleration correction has much lower expected payoff here."""
    if rng is None:
        rng = np.random.default_rng(42)
    n = len(scores)
    boot_medians = np.empty(n_boot)
    for i in range(n_boot):
        sample = rng.choice(scores, size=n, replace=True)
        boot_medians[i] = np.median(sample)
    lo, hi = np.percentile(boot_medians, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def bootstrap_median_ci_bca(
    scores: np.ndarray, n_boot: int = 2000, confidence_level: float = 0.95,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[Optional[float], Optional[float]]:
    """Gate 3 comparison-only BCa variant of bootstrap_median_ci(), added to let the real
    data show whether BCa's bias/acceleration correction actually moves a per-entity
    median CI here, before deciding whether to make it the primary Gate 3 method. Computed
    ALONGSIDE the existing plain-percentile CI, never replacing it -- Call still depends
    only on CI_Excludes_Zero from the plain-percentile version.

    Cost: cheap. The jackknife step BCa needs for the acceleration constant costs exactly
    n extra one-off evaluations of np.median (n = this entity's own cell-line count, ~8-34
    in this project's cohorts) -- negligible next to the n_boot=2000 resamples already
    being computed either way. Runs once per entity, so total added cost scales with
    entity count (up to ~2,000 for Single_Gene, ~1,225 pairs for the Double_* types) --
    on the order of seconds to low minutes for a full drug, not "heavy."

    Returns (None, None) if BCa fails or is degenerate for this entity (e.g. a
    near-constant score vector breaks the acceleration estimate) -- callers should treat
    that as "not computable for this entity", not as evidence of symmetry.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    scores = np.asarray(scores, dtype=float)
    try:
        res = scipy_bootstrap(
            (scores,), np.median, n_resamples=n_boot, vectorized=True,
            method="BCa", confidence_level=confidence_level, random_state=rng,
        )
        lo, hi = float(res.confidence_interval.low), float(res.confidence_interval.high)
        if np.isnan(lo) or np.isnan(hi):
            return None, None
        return lo, hi
    except Exception:
        return None, None


def load_cohort(raw_scores_path: Path, cell_lines: list, source_tag: str, min_n: int) -> Optional[pd.DataFrame]:
    """Load one raw_scores CSV, filter to cell_lines, tag provenance. Returns None if
    under min_n. Unchanged from V2/V3."""
    if not raw_scores_path.exists():
        return None
    df = pd.read_csv(raw_scores_path, index_col=0)
    if cell_lines:
        df = df[df.index.isin(cell_lines)]
    if len(df) < min_n:
        print(f"    [!] {raw_scores_path.name} ({source_tag}): only {len(df)} matching cell lines "
              f"(< min_n={min_n}). Excluding from calibration -- not enough N for stable stats.")
        return None
    df = df.drop(columns=[c for c in ["predicted_aac", "actual_aac"] if c in df.columns])
    df = df.select_dtypes(include=[np.number]).copy()
    df["__source__"] = source_tag
    return df


def filter_mislabeled_double_gene_entities(
    entity_df: pd.DataFrame, pert_type: str, cohort_tag: str,
) -> Tuple[pd.DataFrame, int, List[str]]:
    """Drops DoubleGeneKO/ctrpv2's confirmed mislabeled entities before calibration.

    PIGE_Threshold_Calibration_V2_Explained.md documents a confirmed, quantified bug:
    some entity columns in the DoubleGeneKO ctrpv2 raw-scores file are actually
    pathway-graph EDGE-importance entities that leaked in from a different part of the
    pipeline, not real double-gene-KO pairs. The two are mechanically distinguishable by
    naming convention, confirmed directly in src/model_interpretability/virtual_knockout.py:
    a real double-KO pair is named f"{entity1} <-> {entity2}" (line 361, both gene and
    pathway doubles), while an edge-importance entity is named
    f"{source_name} \u2192 {target_name}" (line 719, plain right arrow) -- a totally
    different computation. Only applies to (pert_type == "Double_Gene",
    cohort_tag == "ctrpv2"); a no-op for every other (perturbation, cohort) combination.

    Returns (cleaned_df, n_dropped, dropped_column_names).
    """
    if pert_type != "Double_Gene" or cohort_tag != "ctrpv2":
        return entity_df, 0, []
    entity_cols = [c for c in entity_df.columns if c != "__source__"]
    mislabeled_cols = [c for c in entity_cols if "\u2192" in c]
    if not mislabeled_cols:
        return entity_df, 0, []
    return entity_df.drop(columns=mislabeled_cols), len(mislabeled_cols), mislabeled_cols


def medcouple(x: np.ndarray) -> float:
    """Brys, Hubert & Struyf (2004) robust skewness statistic. Unchanged from
    PIGE_Threshold_Calibration_Medcouple.py -- see that file's docstring for the full
    rationale, including the documented tie-correction simplification."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 3:
        return 0.0

    med = np.median(x)
    z = x - med
    if np.allclose(z, 0.0):
        return 0.0

    z_minus = z[z <= 0]
    z_plus = z[z >= 0]
    zi = z_minus[:, None]
    zj = z_plus[None, :]
    denom = zj - zi
    numer = zi + zj
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(denom != 0, numer / denom, np.nan)

    h_valid = h[~np.isnan(h)]
    if h_valid.size == 0:
        return 0.0
    return float(np.median(h_valid))


def compute_medcouple_bound(
    entity_medians: pd.Series,
    mc_k: float = 1.5,
    min_effect_floor: float = 0.005,
    min_entities: int = 20,
) -> Tuple[float, float, Dict[str, Any]]:
    """Gate 1 point estimate -- Hubert & Vandervieren (2008) adjusted-boxplot fence.
    Unchanged from PIGE_Threshold_Calibration_Medcouple.py. Returns
    (target_bound, shield_bound, diagnostic)."""
    entity_medians = pd.Series(entity_medians).dropna()
    n = len(entity_medians)
    center = float(np.median(entity_medians)) if n else 0.0
    symmetric_mad = float(np.median(np.abs(entity_medians - center))) * MAD_CONST if n else 0.0

    if n < min_entities:
        natural = mc_k * symmetric_mad
        bound = max(min_effect_floor, natural)
        floor_binding = min_effect_floor > natural
        diagnostic = {
            "N_Entities_Background": n, "Global_Median": round(center, 6),
            "Medcouple": float("nan"), "Used_Symmetric_Fallback": True,
            "Q1": float("nan"), "Q3": float("nan"), "IQR": float("nan"),
            "Lower_Fence_Raw": float("nan"), "Upper_Fence_Raw": float("nan"),
            "Min_Effect_Floor": round(float(min_effect_floor), 6),
            "Target_Natural_Bound": round(natural, 6), "Shield_Natural_Bound": round(natural, 6),
            "Target_Bound": round(bound, 6), "Shield_Bound": round(bound, 6),
            "Target_Floor_Binding": bool(floor_binding), "Shield_Floor_Binding": bool(floor_binding),
        }
        return bound, bound, diagnostic

    mc = medcouple(entity_medians.values)
    q1, q3 = np.percentile(entity_medians.values, [25, 75])
    iqr = q3 - q1

    if mc >= 0:
        lower_fence = q1 - 1.5 * np.exp(-4.0 * mc) * iqr
        upper_fence = q3 + 1.5 * np.exp(3.0 * mc) * iqr
    else:
        lower_fence = q1 - 1.5 * np.exp(-3.0 * mc) * iqr
        upper_fence = q3 + 1.5 * np.exp(4.0 * mc) * iqr

    target_natural = max(upper_fence, 0.0)
    shield_natural = max(-lower_fence, 0.0)
    target_bound = max(min_effect_floor, target_natural)
    shield_bound = max(min_effect_floor, shield_natural)

    diagnostic = {
        "N_Entities_Background": n, "Global_Median": round(center, 6),
        "Medcouple": round(mc, 4), "Used_Symmetric_Fallback": False,
        "Q1": round(float(q1), 6), "Q3": round(float(q3), 6), "IQR": round(float(iqr), 6),
        "Lower_Fence_Raw": round(float(lower_fence), 6), "Upper_Fence_Raw": round(float(upper_fence), 6),
        "Min_Effect_Floor": round(float(min_effect_floor), 6),
        "Target_Natural_Bound": round(target_natural, 6), "Shield_Natural_Bound": round(shield_natural, 6),
        "Target_Bound": round(target_bound, 6), "Shield_Bound": round(shield_bound, 6),
        "Target_Floor_Binding": bool(min_effect_floor > target_natural),
        "Shield_Floor_Binding": bool(min_effect_floor > shield_natural),
        "Symmetric_Bound_Fallback_Reference": round(mc_k * symmetric_mad, 6),
    }
    return target_bound, shield_bound, diagnostic


def permutation_null_effects(
    scores: np.ndarray, n_perm: int = 2000, stat: str = "median",
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Sign-flip permutation null for one entity's own score vector. Unchanged from
    PIGE_Threshold_Calibration_EmpiricalFloor.py."""
    if rng is None:
        rng = np.random.default_rng(42)
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    if n == 0:
        return np.zeros(0)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    permuted = scores[None, :] * signs
    null_stat = np.median(permuted, axis=1) if stat == "median" else permuted.mean(axis=1)
    return np.abs(null_stat)


def compute_empirical_floor(
    entity_df: pd.DataFrame, stat: str = "median", percentile: float = 95.0,
    n_perm: int = 2000, min_n_per_entity: int = 8, max_entities: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float, Dict[str, Any]]:
    """Gate 1 floor -- permutation-derived, replacing the flat 0.005 constant. Unchanged
    from PIGE_Threshold_Calibration_EmpiricalFloor.py, with `asymmetry_ratio` always None
    (symmetric): per that module's own docstring, every (drug, perturbation, cohort)
    combination checked so far failed to survive multiple-comparison correction for a
    real Target/Shield asymmetry in the floor itself, so target_floor == shield_floor
    here until a future check finds one that does."""
    if rng is None:
        rng = np.random.default_rng(42)
    entity_cols = [c for c in entity_df.columns if c != "__source__"]
    if max_entities is not None and len(entity_cols) > max_entities:
        entity_cols = entity_cols[:max_entities]

    pooled_abs: list = []
    n_entities_used = 0
    for entity in entity_cols:
        scores = entity_df[entity].dropna().values
        if len(scores) < min_n_per_entity:
            continue
        pooled_abs.append(permutation_null_effects(scores, n_perm=n_perm, stat=stat, rng=rng))
        n_entities_used += 1

    if not pooled_abs:
        empty_diag = {
            "Empirical_Floor_N_Entities_Used": 0, "Empirical_Floor_N_Null_Samples": 0,
            "Empirical_Floor_Percentile": percentile, "Effective_Min_Effect_Floor": 0.0,
        }
        return 0.0, 0.0, empty_diag

    pooled_arr = np.concatenate(pooled_abs)
    shared_floor = float(np.percentile(pooled_arr, percentile))
    diagnostic = {
        "Empirical_Floor_N_Entities_Used": n_entities_used,
        "Empirical_Floor_N_Null_Samples": int(pooled_arr.size),
        "Empirical_Floor_Percentile": percentile,
        "Effective_Min_Effect_Floor": round(shared_floor, 8),
    }
    return shared_floor, shared_floor, diagnostic


def cluster_bootstrap_stability_gate_bca(
    entity_df: pd.DataFrame,
    bound_fn_kwargs: Dict[str, Any],
    n_bootstrap: int = 2000,
    min_cell_lines_for_ci: int = 10,
    confidence_level: float = 0.95,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    """Gate 1 stability validation -- is the medcouple point estimate's Target/Shield
    asymmetry stable under cell-line resampling, or could it just as easily be pure
    sampling noise?

    Ported from PIGE_Threshold_Calibration_V4.py's cluster_bootstrap_stability_gate(),
    with one upgrade: the confidence interval on the Target/Shield ratio is now
    bias-corrected and accelerated (BCa, via scipy.stats.bootstrap) instead of a plain
    percentile interval. BCa corrects for skew in the ratio statistic's own sampling
    distribution and for bias between the sample estimate and the true resampling
    center -- both plausible here since a ratio of two one-sided spread estimates is not
    symmetric by construction. The two-sided p-value for "ratio != 1" is still read off
    the RAW bootstrap distribution's sign split (same convention V4 used), since BCa does
    not itself produce a p-value -- only the CI endpoints are BCa-corrected.

    Resampling unit is whole CELL LINES (rows), not individual entity values -- every
    entity shares the same underlying cell lines, so resampling values independently
    would be pseudoreplication (see V4's module docstring for the full rationale).

    Args:
        entity_df: cell lines x entity columns, plus "__source__".
        bound_fn_kwargs: kwargs for compute_medcouple_bound (mc_k, min_effect_floor,
            min_entities) -- the already-computed empirical floor goes in here as
            min_effect_floor so the stability check applies the exact same floor the
            point estimate used.
        n_bootstrap: bootstrap resamples (BCa's jackknife step adds n_rows more, cheap).
        min_cell_lines_for_ci: below this many unique cell lines, there are too few
            independent units to bootstrap meaningfully -- falls back to the symmetric
            bound with a warning instead of reporting a fabricated-precision CI.
        confidence_level: BCa CI level.

    Returns: diagnostic dict with Point_Ratio, Bootstrap_CI_95 (BCa), Cluster_Bootstrap_P_Value,
        CI_Excludes_1, Final_Target_Bound/Final_Shield_Bound (asymmetric if CI excludes 1,
        else both set to the symmetric reference bound).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    entity_cols = [c for c in entity_df.columns if c != "__source__"]
    matrix = entity_df[entity_cols].to_numpy(dtype=float)
    n_rows, n_entities = matrix.shape
    min_effect_floor = float(bound_fn_kwargs.get("min_effect_floor", 0.0))

    def _bound_and_ratio(row_idx: np.ndarray) -> Optional[Tuple[float, float, float, Dict[str, Any]]]:
        mat = matrix[row_idx, :]
        medians = pd.Series(np.nanmedian(mat, axis=0), index=entity_cols).dropna()
        if len(medians) < 3:
            return None
        target_bound, shield_bound, diag = compute_medcouple_bound(medians, **bound_fn_kwargs)
        target_natural = diag.get("Target_Natural_Bound")
        shield_natural = diag.get("Shield_Natural_Bound")
        if target_natural is None or shield_natural is None or shield_natural <= 0:
            return None
        return float(target_natural), float(shield_natural), float(target_natural / shield_natural), diag

    all_rows = np.arange(n_rows)
    point = _bound_and_ratio(all_rows)
    if point is None:
        return {
            "Point_Target_Natural": None, "Point_Shield_Natural": None, "Point_Ratio": None,
            "N_Cell_Lines": n_rows, "N_Entities": n_entities,
            "N_Bootstrap_Resamples": 0, "Bootstrap_CI_95": None,
            "Cluster_Bootstrap_P_Value": None, "CI_Excludes_1": False,
            "Symmetric_Bound_Reference": None,
            "Final_Target_Bound": None, "Final_Shield_Bound": None,
            "Warning": "Point estimate could not be computed (fewer than 3 valid entity medians).",
        }

    point_target_natural, point_shield_natural, point_ratio, point_diag = point
    point_target_bound = max(min_effect_floor, point_target_natural)
    point_shield_bound = max(min_effect_floor, point_shield_natural)
    symmetric_natural = point_diag.get(
        "Symmetric_Bound_Fallback_Reference", max(point_target_natural, point_shield_natural)
    )
    symmetric_bound = max(min_effect_floor, symmetric_natural)

    base: Dict[str, Any] = {
        "Point_Target_Natural": round(point_target_natural, 8),
        "Point_Shield_Natural": round(point_shield_natural, 8),
        "Point_Ratio": round(point_ratio, 4),
        "N_Cell_Lines": n_rows, "N_Entities": n_entities,
        "Symmetric_Bound_Reference": round(symmetric_bound, 8),
    }

    if n_rows < min_cell_lines_for_ci:
        base.update({
            "N_Bootstrap_Resamples": 0, "Bootstrap_CI_95": None,
            "Cluster_Bootstrap_P_Value": None, "CI_Excludes_1": False,
            "Final_Target_Bound": round(symmetric_bound, 8), "Final_Shield_Bound": round(symmetric_bound, 8),
            "Warning": (
                f"Only {n_rows} unique cell lines (< min_cell_lines_for_ci={min_cell_lines_for_ci}) -- "
                f"too few independent units to bootstrap. Falling back to the symmetric bound."
            ),
        })
        return base

    def ratio_statistic(idx) -> float:
        idx = np.asarray(idx, dtype=int)
        result = _bound_and_ratio(idx)
        return result[2] if result is not None else np.nan

    try:
        boot_res = scipy_bootstrap(
            (all_rows,), ratio_statistic, n_resamples=n_bootstrap, vectorized=False,
            method="BCa", confidence_level=confidence_level, random_state=rng,
        )
        boot_dist = np.asarray(boot_res.bootstrap_distribution, dtype=float)
        boot_dist = boot_dist[~np.isnan(boot_dist)]
        ci_lo = float(boot_res.confidence_interval.low)
        ci_hi = float(boot_res.confidence_interval.high)
        if np.isnan(ci_lo) or np.isnan(ci_hi) or boot_dist.size < 100:
            raise ValueError("BCa produced a degenerate interval or too few valid resamples.")
    except Exception as exc:
        base.update({
            "N_Bootstrap_Resamples": 0, "Bootstrap_CI_95": None,
            "Cluster_Bootstrap_P_Value": None, "CI_Excludes_1": False,
            "Final_Target_Bound": round(symmetric_bound, 8), "Final_Shield_Bound": round(symmetric_bound, 8),
            "Warning": f"BCa bootstrap failed or degenerate ({exc}) -- falling back to the symmetric bound.",
        })
        return base

    frac_le_1 = float(np.mean(boot_dist <= 1.0))
    frac_ge_1 = float(np.mean(boot_dist >= 1.0))
    p_value = float(min(1.0, 2 * min(frac_le_1, frac_ge_1)))
    ci_excludes_1 = (ci_lo > 1.0) or (ci_hi < 1.0)

    final_target_bound = point_target_bound if ci_excludes_1 else symmetric_bound
    final_shield_bound = point_shield_bound if ci_excludes_1 else symmetric_bound

    base.update({
        "N_Bootstrap_Resamples": int(boot_dist.size),
        "Bootstrap_CI_95": (round(ci_lo, 4), round(ci_hi, 4)),
        "Cluster_Bootstrap_P_Value": round(p_value, 6),
        "CI_Excludes_1": bool(ci_excludes_1),
        "Final_Target_Bound": round(final_target_bound, 8),
        "Final_Shield_Bound": round(final_shield_bound, 8),
        "Warning": None,
    })
    return base


def gate1_magnitude_bound(
    entity_df: pd.DataFrame,
    stat: str = "median",
    floor_percentile: float = 95.0,
    floor_n_perm: int = 2000,
    mc_k: float = 1.5,
    min_entities: int = 20,
    min_n_per_entity: int = 8,
    n_bootstrap: int = 2000,
    min_cell_lines_for_ci: int = 10,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float, Dict[str, Any]]:
    """Gate 1, assembled: empirical floor -> medcouple point estimate -> BCa cluster-
    bootstrap stability check -> symmetric fallback if the asymmetry doesn't survive.

    Returns (final_target_bound, final_shield_bound, diagnostic) where diagnostic merges
    the floor diagnostic, the medcouple point-estimate diagnostic, and the stability-gate
    diagnostic into one dict for full provenance.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    entity_cols = [c for c in entity_df.columns if c != "__source__"]
    entity_medians_global = entity_df[entity_cols].median()

    shared_floor, _, floor_diag = compute_empirical_floor(
        entity_df, stat=stat, percentile=floor_percentile, n_perm=floor_n_perm,
        min_n_per_entity=min_n_per_entity, rng=rng,
    )

    bound_fn_kwargs = {"mc_k": mc_k, "min_effect_floor": shared_floor, "min_entities": min_entities}
    point_target, point_shield, point_diag = compute_medcouple_bound(entity_medians_global, **bound_fn_kwargs)

    stability = cluster_bootstrap_stability_gate_bca(
        entity_df, bound_fn_kwargs, n_bootstrap=n_bootstrap,
        min_cell_lines_for_ci=min_cell_lines_for_ci, rng=rng,
    )

    final_target = stability.get("Final_Target_Bound")
    final_shield = stability.get("Final_Shield_Bound")
    if final_target is None:
        final_target = point_target
    if final_shield is None:
        final_shield = point_shield

    diagnostic = {
        "Magnitude_Method": "medcouple", "Floor_Method": "empirical",
        **floor_diag, **point_diag, **stability,
    }
    return float(final_target), float(final_shield), diagnostic


# =================================================================================================
# Gate 0 -- model-training validity (reporting/diagnostic only, never blocks downstream gates)
# =================================================================================================

def find_training_metrics_csv(training_metrics_dir: Path, drug: str) -> Optional[Path]:
    """Locate the per-drug training-metrics CSV written by src/train/plotting.py
    (fold_<n>_metrics_<safe_drug_name>.csv, columns include 'Epoch' and
    'Internal Val Spearman'). Searched recursively since training runs are written to
    timestamped per-drug subfolders with no fixed naming convention across runs."""
    safe_drug_name = "".join(c if c.isalnum() else "_" for c in drug)
    matches = sorted(training_metrics_dir.rglob(f"fold_*_metrics_{safe_drug_name}.csv"))
    return matches[-1] if matches else None


def gate0_model_training_validity(
    drug: str, training_metrics_dir: Optional[Path],
) -> Dict[str, Any]:
    """Reports epochs completed and the best achieved internal validation Spearman for
    this drug's training run, compared (loosely, diagnostically) against README.md's own
    documented pooled benchmarks. This is NOT a pass/fail gate -- it is attached to the
    output so a reviewer can see, for example, that a drug's run never improved past a
    low Spearman, or stopped after very few epochs, before trusting that drug's Gate 1-4
    results.

    Simplification, documented rather than hidden: the production best-epoch selection
    (src/train/metrics.py:select_best_epoch_from_metrics) uses a smoothed average of
    GDSC0_true_test Spearman+Pearson across epochs, which needs the full per-epoch GDSC
    dict structure not present in the per-drug CSV this reads. This instead reports the
    simpler "best Internal Val Spearman reached at any epoch" -- a legitimate but
    different statistic; do not conflate the two if cross-checking against a specific
    checkpoint's own selected-epoch log line.
    """
    result: Dict[str, Any] = {
        "Drug": drug, "Training_Metrics_Found": False, "Epochs_Completed": None,
        "Best_Internal_Val_Spearman": None, "Best_Internal_Val_Spearman_Epoch": None,
        "Benchmark_CV_Spearman": README_BENCHMARK_SPEARMAN_CV,
        "Benchmark_External_Spearman": README_BENCHMARK_SPEARMAN_EXTERNAL,
        "Below_External_Benchmark": None, "Warning": None,
    }
    if training_metrics_dir is None:
        result["Warning"] = "No --training_metrics_dir provided -- Gate 0 not evaluated."
        return result

    csv_path = find_training_metrics_csv(training_metrics_dir, drug)
    if csv_path is None:
        result["Warning"] = f"No fold_*_metrics_{drug}.csv found under {training_metrics_dir}."
        return result

    df = pd.read_csv(csv_path)
    if "Internal Val Spearman" not in df.columns or df["Internal Val Spearman"].dropna().empty:
        result["Warning"] = f"{csv_path.name} has no usable 'Internal Val Spearman' values."
        return result

    spearman_col = df["Internal Val Spearman"].dropna()
    best_idx = spearman_col.idxmax()
    best_spearman = float(spearman_col.loc[best_idx])
    best_epoch = int(df.loc[best_idx, "Epoch"]) if "Epoch" in df.columns else None
    epochs_completed = int(df["Epoch"].max()) if "Epoch" in df.columns else len(df)

    result.update({
        "Training_Metrics_Found": True,
        "Source_File": str(csv_path),
        "Epochs_Completed": epochs_completed,
        "Best_Internal_Val_Spearman": round(best_spearman, 4),
        "Best_Internal_Val_Spearman_Epoch": best_epoch,
        "Below_External_Benchmark": bool(best_spearman < README_BENCHMARK_SPEARMAN_EXTERNAL),
    })
    if best_spearman < README_BENCHMARK_SPEARMAN_EXTERNAL:
        result["Warning"] = (
            f"Best internal val Spearman ({best_spearman:.4f}) is below README's documented "
            f"external GDSC2 benchmark ({README_BENCHMARK_SPEARMAN_EXTERNAL}) -- a pooled, "
            f"not per-drug, reference point, but worth reviewing this drug's own training "
            f"curve before trusting its downstream calibration results."
        )
    return result


# =================================================================================================
# Gate 2 (Wilcoxon + BH-FDR) + Gate 3 (per-entity bootstrap median CI), combined with Gate 1's
# bound into one per-entity Call -- this IS calibrate_perturbation() from V2/V3, with Gate 1
# replaced by gate1_magnitude_bound() above.
# =================================================================================================

def calibrate_perturbation(
    entity_df: pd.DataFrame,
    drug_name: str,
    pert_type: str,
    is_double_ko: bool,
    alpha_fdr: float = 0.05,
    mc_k: float = 1.5,
    min_entities: int = 20,
    floor_percentile: float = 95.0,
    floor_n_perm: int = 2000,
    min_n_per_entity: int = 8,
    n_boot: int = 2000,
    n_bootstrap_gate1: int = 2000,
    min_cell_lines_for_ci: int = 10,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """entity_df: rows = cell lines, columns = entities (+ '__source__'). Runs Gate 1
    (gate1_magnitude_bound), Gate 2 (Wilcoxon signed-rank + BH-FDR), Gate 3 (bootstrap
    median CI) and combines them into a per-entity Call. Returns (hits_df, gate1_diagnostic).
    """
    if rng is None:
        rng = np.random.default_rng(42)
    entity_cols = [c for c in entity_df.columns if c != "__source__"]

    target_bound, shield_bound, gate1_diagnostic = gate1_magnitude_bound(
        entity_df, stat="median", floor_percentile=floor_percentile, floor_n_perm=floor_n_perm,
        mc_k=mc_k, min_entities=min_entities, min_n_per_entity=min_n_per_entity,
        n_bootstrap=n_bootstrap_gate1, min_cell_lines_for_ci=min_cell_lines_for_ci, rng=rng,
    )

    rows = []
    pvals = []
    row_meta = []
    for entity in entity_cols:
        scores = entity_df[entity].dropna().values
        if len(scores) < min_n_per_entity:
            continue

        med = float(np.median(scores))
        nonzero = scores[scores != 0]
        p_val = np.nan
        if len(nonzero) >= 6:
            try:
                _, p_val = wilcoxon(nonzero, zero_method="wilcox", alternative="two-sided")
            except ValueError:
                p_val = np.nan

        lo_ci, hi_ci = bootstrap_median_ci(scores, n_boot=n_boot, rng=rng)
        ci_excludes_zero = (lo_ci > 0) or (hi_ci < 0)

        lo_ci_bca, hi_ci_bca = bootstrap_median_ci_bca(scores, n_boot=n_boot, rng=rng)
        ci_excludes_zero_bca = (
            (lo_ci_bca > 0) or (hi_ci_bca < 0) if lo_ci_bca is not None else None
        )

        pvals.append(p_val if not np.isnan(p_val) else 1.0)
        row_meta.append((entity, med, len(scores), lo_ci, hi_ci, ci_excludes_zero,
                          lo_ci_bca, hi_ci_bca, ci_excludes_zero_bca))

    if not row_meta:
        return pd.DataFrame(), gate1_diagnostic

    q_vals = benjamini_hochberg(np.array(pvals))

    for (entity, med, n, lo_ci, hi_ci, ci_ok, lo_ci_bca, hi_ci_bca, ci_ok_bca), q in zip(row_meta, q_vals):
        magnitude_flag = (med >= target_bound) if med >= 0 else (med <= -shield_bound)
        significant = (q <= alpha_fdr) and magnitude_flag and ci_ok

        if is_double_ko:
            # Negative synergy = knocking out both genes/pathways drops predicted response LESS
            # than the sum of their individual drops (sub-additive) -- consistent with the two
            # entities sitting in the same signaling axis, not textbook synthetic lethality.
            # Positive synergy = the double knockout drops response far MORE than either alone
            # predicts (super-additive) -- each entity alone is near-dispensable but losing both
            # together is not, which is the actual redundancy relationship synthetic lethality
            # describes. Both directions were already being computed by Gates 1-3 above; only the
            # label assignment was previously discarding the positive case as "None".
            if significant and med < 0:
                direction = "Same_Pathway_Overlap"
            elif significant and med > 0:
                direction = "Synthetic_Lethal_Candidate"
            else:
                direction = "None"
        else:
            if significant and med > 0:
                direction = "Target"
            elif significant and med < 0:
                direction = "Shield"
            else:
                direction = "None"

        rows.append({
            "Drug": drug_name, "Perturbation": pert_type, "Entity": entity,
            "N_cell_lines": n, "Median_Score": round(med, 6),
            "Boot_CI_Low": round(lo_ci, 6), "Boot_CI_High": round(hi_ci, 6),
            "CI_Excludes_Zero": ci_ok,
            "Boot_CI_Low_BCa": round(lo_ci_bca, 6) if lo_ci_bca is not None else None,
            "Boot_CI_High_BCa": round(hi_ci_bca, 6) if hi_ci_bca is not None else None,
            "CI_Excludes_Zero_BCa": ci_ok_bca,
            "Wilcoxon_q_BH": round(q, 6),
            "Target_Bound": round(target_bound, 8), "Shield_Bound": round(shield_bound, 8),
            "Above_Bound": magnitude_flag, "Call": direction,
        })

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(by="Median_Score", key=lambda s: s.abs(), ascending=False)
    return out, gate1_diagnostic


# =================================================================================================
# Gate 4 -- gdsc0_true_test is the SOLE pass/fail cohort; ctrpv2 is provenance-only.
# =================================================================================================

def gate4_cross_cohort_provenance(
    df_test: pd.DataFrame,
    df_train: pd.DataFrame,
    test_calls: pd.DataFrame,
    train_calls: pd.DataFrame,
    alpha_fdr: float = 0.05,
    min_n_per_entity: int = 8,
) -> pd.DataFrame:
    """Per-entity optimism-bias AUDIT comparing the test (gdsc0_true_test) cohort's own
    Call against ctrpv2 (train)'s Call + effect-size shift. This is a DIAGNOSTIC column
    only -- per the corrected spec, the test cohort's own Call (from calibrate_perturbation
    on df_test) is the final, reportable result regardless of what this function says.
    Ported from V2/V3's compare_test_train_provenance(), relabeled: 'train_only_*'
    outcomes here mean "ctrpv2 called it but the held-out test cohort didn't" -- still
    worth a reviewer's attention (classic overfitting signature) but no longer blocking.
    """
    if df_test is None or df_train is None:
        return pd.DataFrame()

    test_call_map = (
        dict(zip(test_calls["Entity"], test_calls["Call"]))
        if test_calls is not None and not test_calls.empty else {}
    )
    train_call_map = (
        dict(zip(train_calls["Entity"], train_calls["Call"]))
        if train_calls is not None and not train_calls.empty else {}
    )

    shared_entities = sorted(
        (set(c for c in df_test.columns if c != "__source__")
         & set(c for c in df_train.columns if c != "__source__"))
    )

    pvals = []
    row_meta = []
    for entity in shared_entities:
        test_scores = df_test[entity].dropna().values
        train_scores = df_train[entity].dropna().values
        if len(test_scores) < min_n_per_entity or len(train_scores) < min_n_per_entity:
            continue
        try:
            _, mwu_p = mannwhitneyu(test_scores, train_scores, alternative="two-sided")
        except ValueError:
            mwu_p = np.nan
        pvals.append(mwu_p if not np.isnan(mwu_p) else 1.0)
        row_meta.append((entity, float(np.median(test_scores)), float(np.median(train_scores)), mwu_p))

    if not row_meta:
        return pd.DataFrame()

    q_vals = benjamini_hochberg(np.array(pvals))

    rows = []
    for (entity, test_med, train_med, mwu_p), q in zip(row_meta, q_vals):
        call_test = test_call_map.get(entity, "None")
        call_train = train_call_map.get(entity, "None")
        magnitude_shift = bool(q <= alpha_fdr)

        if call_test != "None" and call_train != "None":
            status = "both_confirmed_magnitude_shift" if magnitude_shift else "both_confirmed"
        elif call_train != "None" and call_test == "None":
            status = "train_only_optimism_flag"
        elif call_test != "None" and call_train == "None":
            status = "test_only_not_seen_in_train"
        else:
            status = "magnitude_shift_no_call" if magnitude_shift else "both_none"

        rows.append({
            "Entity": entity, "Call_Test_FINAL": call_test, "Call_Train_Provenance_Only": call_train,
            "Test_Median": round(test_med, 6), "Train_Median": round(train_med, 6),
            "MWU_p": round(float(mwu_p), 6) if not np.isnan(mwu_p) else np.nan,
            "MWU_q_BH": round(float(q), 6), "Magnitude_Shift_Flag": magnitude_shift,
            "Provenance_Status": status,
        })

    out = pd.DataFrame(rows)
    if not out.empty:
        status_priority = {
            "train_only_optimism_flag": 0, "test_only_not_seen_in_train": 1,
            "both_confirmed_magnitude_shift": 2, "magnitude_shift_no_call": 3,
            "both_confirmed": 4, "both_none": 5,
        }
        out["_sort"] = out["Provenance_Status"].map(status_priority)
        out = out.sort_values(by=["_sort", "MWU_q_BH"]).drop(columns="_sort")
    return out


# =================================================================================================
# Orchestration -- one drug at a time, across all four perturbation types.
# =================================================================================================

def run_calibration_for_drug(
    drug: str,
    base_dir: Path,
    cell_lines: list,
    test_cohort: str,
    train_cohort: str,
    min_n: int,
    alpha_fdr: float,
    training_metrics_dir: Optional[Path],
    rng: Optional[np.random.Generator] = None,
    **gate1_kwargs: Any,
) -> Dict[str, Any]:
    """Runs Gate 0 once, then Gates 1-4 for every perturbation type, for one drug.

    Returns a dict:
      'gate0': Gate 0 diagnostic dict.
      'final_calls': concatenated DataFrame -- one row per (Perturbation, Entity), the
        FINAL reportable Call (test/gdsc0_true_test cohort only), Gate 1-3 diagnostics,
        and a Precision_Caveat column flagging Double_Pathway's known float32 issue.
      'provenance': concatenated DataFrame -- Gate 4's train-cohort comparison, diagnostic only.
      'gate1_diagnostics': list of per-(perturbation) Gate 1 full diagnostic dicts.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    gate0 = gate0_model_training_validity(drug, training_metrics_dir)

    final_rows = []
    provenance_rows = []
    gate1_diag_rows = []

    for pert_type, folder in KO_FOLDERS.items():
        is_double = pert_type in DOUBLE_PERTURBATIONS
        test_path = base_dir / folder / test_cohort / "raw_scores" / f"{drug}_{test_cohort}_knockout_raw_scores.csv"
        train_path = base_dir / folder / train_cohort / "raw_scores" / f"{drug}_{train_cohort}_knockout_raw_scores.csv"

        df_test = load_cohort(test_path, cell_lines, test_cohort, min_n)
        if df_test is None:
            print(f"    [!] {drug}/{pert_type}: {test_cohort} (pass/fail cohort) missing or too small -- skipping.")
            continue

        test_calls, test_gate1_diag = calibrate_perturbation(
            df_test, drug, pert_type, is_double, alpha_fdr=alpha_fdr, rng=rng, **gate1_kwargs,
        )
        if test_calls.empty:
            continue

        test_gate1_diag = dict(test_gate1_diag)
        test_gate1_diag.update({"Drug": drug, "Perturbation": pert_type, "Cohort": test_cohort})
        gate1_diag_rows.append(test_gate1_diag)

        df_train = load_cohort(train_path, cell_lines, train_cohort, min_n)
        train_calls = pd.DataFrame()
        if df_train is not None:
            df_train, n_mislabeled, mislabeled_cols = filter_mislabeled_double_gene_entities(
                df_train, pert_type, train_cohort
            )
            if n_mislabeled > 0:
                print(f"    [!] {drug}/{pert_type}/{train_cohort}: dropped {n_mislabeled} mislabeled "
                      f"edge-importance entities (arrow-named, not real '<->' gene pairs) before "
                      f"calibrating this provenance-only cohort -- see "
                      f"PIGE_Threshold_Calibration_V2_Explained.md. Does not affect the test-cohort "
                      f"Call, which never depends on this file.")
            train_calls, train_gate1_diag = calibrate_perturbation(
                df_train, drug, pert_type, is_double, alpha_fdr=alpha_fdr, rng=rng, **gate1_kwargs,
            )
            if not train_calls.empty:
                prov = gate4_cross_cohort_provenance(
                    df_test, df_train, test_calls, train_calls,
                    alpha_fdr=alpha_fdr, min_n_per_entity=gate1_kwargs.get("min_n_per_entity", 8),
                )
                if not prov.empty:
                    prov.insert(0, "Drug", drug)
                    prov.insert(1, "Perturbation", pert_type)
                    provenance_rows.append(prov)

        final = test_calls.copy()
        final["Precision_Caveat"] = (
            "Double_Pathway synergy score is known to collapse under float32 precision "
            "(duplicate byte-identical values, drug-specific 95th percentile threshold reported "
            "as 0.0000) -- fix (float64 inference recast + knockout-analysis rerun) not yet "
            "applied. Treat this perturbation type's Calls as provisional until that fix lands."
            if pert_type == "Double_Pathway" else ""
        )
        final_rows.append(final)

    final_calls = pd.concat(final_rows, ignore_index=True) if final_rows else pd.DataFrame()
    provenance = pd.concat(provenance_rows, ignore_index=True) if provenance_rows else pd.DataFrame()

    return {
        "gate0": gate0, "final_calls": final_calls, "provenance": provenance,
        "gate1_diagnostics": gate1_diag_rows,
    }


def _prefix_columns(df: pd.DataFrame, prefix: str, exclude: List[str]) -> pd.DataFrame:
    """Renames every column to f'{prefix}{col}' except join keys in `exclude`, so merging
    several gates' diagnostics into one combined sheet never silently collides two
    same-named columns from different gates (e.g. both Gate 1 and Gate 2/3 have their own
    notion of 'Target_Bound')."""
    return df.rename(columns={c: f"{prefix}{c}" for c in df.columns if c not in exclude})


def _build_combined_table(
    gate0_df: pd.DataFrame, final_df: pd.DataFrame,
    gate1_diag_df: pd.DataFrame, provenance_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merges Gate 0 (per drug), Gate 1's full diagnostic (per drug+perturbation), and
    Gate 4's provenance audit (per drug+perturbation+entity) onto the entity-level Gate
    2/3 Call table (final_df) into ONE flat table -- single CSV, single Excel sheet, no
    per-gate files. A drug with zero surviving entities (e.g. every perturbation type's
    test-cohort file was missing/too small) would otherwise vanish from the output
    entirely once merged onto final_df; a placeholder row (Entity/Call left blank) is
    added for it so its Gate 0 result is never silently dropped.
    """
    combined_df = final_df.copy()

    if not gate0_df.empty:
        drugs_with_calls = set(combined_df["Drug"].unique()) if not combined_df.empty else set()
        missing = gate0_df[~gate0_df["Drug"].isin(drugs_with_calls)]
        if not missing.empty:
            placeholder = missing[["Drug"]].copy()
            for col in combined_df.columns:
                if col != "Drug":
                    placeholder[col] = None
            combined_df = pd.concat([combined_df, placeholder], ignore_index=True)

        combined_df = combined_df.merge(
            _prefix_columns(gate0_df, "Gate0_", ["Drug"]), on="Drug", how="left",
        )

    if not combined_df.empty and not gate1_diag_df.empty:
        gate1_merge = gate1_diag_df.drop(columns=["Cohort"], errors="ignore")
        combined_df = combined_df.merge(
            _prefix_columns(gate1_merge, "Gate1_", ["Drug", "Perturbation"]),
            on=["Drug", "Perturbation"], how="left",
        )

    if not combined_df.empty and not provenance_df.empty:
        prov_merge = provenance_df.drop(columns=["Call_Test_FINAL"], errors="ignore")
        combined_df = combined_df.merge(
            _prefix_columns(prov_merge, "Gate4_", ["Drug", "Perturbation", "Entity"]),
            on=["Drug", "Perturbation", "Entity"], how="left",
        )

    return combined_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "PIGE Calibration Pipeline -- Script 1: Gates 0-4 (threshold calibration & stability). "
            "gdsc0_true_test is the sole pass/fail cohort (Gate 4); ctrpv2 is reported for "
            "provenance/comparison only, never required to pass."
        ),
        epilog=(
            "Example (pan-cancer drug, e.g. Alpelisib -- omit --cancer_type/--model_csv):\n"
            "  python calibration_pipeline/threshold_calibration.py "
            "--drugs_list calibration_pipeline/drugs_Alpelisib.txt "
            "--pige_base_dir data/output_data/interpretability2 "
            "--out_dir calibration_pipeline/output/Alpelisib\n\n"
            "Example (single-cancer-type run with a real train cohort, e.g. Afatinib/Breast):\n"
            "  python calibration_pipeline/threshold_calibration.py "
            "--drugs_list drugs_list_test.txt "
            "--pige_base_dir data/output_data/interpretability_breast_train_test "
            "--cancer_type Breast --model_csv data/input_data/Model.csv "
            "--out_dir calibration_pipeline/output/Afatinib_Breast\n\n"
            "See this file's module docstring for the full explanation of both examples."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--cancer_type", default=None,
                         help="Substring match against DepMap Model.csv's OncotreePrimaryDisease, used "
                              "to additionally restrict each raw_scores cohort to one cancer type (e.g. "
                              "'Breast') before calibrating -- for a run whose own knockout cohort was "
                              "ALREADY restricted to one cancer type at generation time. Omit this (and "
                              "--model_csv) for a drug whose cohort is pan-cancer by design (e.g. "
                              "Alpelisib's real cohort spans breast/lung/leukemia/etc.) -- every cell "
                              "line already present in that drug's raw_scores file is then used as-is, "
                              "since re-filtering after the fact would just be an arbitrary post-hoc "
                              "subset of a cohort that was never cancer-type-specific to begin with.")
    parser.add_argument("--model_csv", default=None,
                         help="Path to DepMap Model.csv. Required only if --cancer_type is given.")
    parser.add_argument("--drugs_list", required=True, help="Path to a text file, one drug per line")
    parser.add_argument("--pige_base_dir", required=True,
                         help="Base dir containing SinglePathwayKO/SingleGeneKO/DoublePathwayKO/DoubleGeneKO")
    parser.add_argument("--test_cohort", default="gdsc0_true_test",
                         help="Sole pass/fail cohort for Gate 4 (default: gdsc0_true_test).")
    parser.add_argument("--train_cohort", default="ctrpv2",
                         help="Provenance-only cohort for Gate 4 (default: ctrpv2 -- the cohort the "
                              "model was trained on; never required to pass).")
    parser.add_argument("--training_metrics_dir", type=Path, default=None,
                         help="Directory to search recursively for fold_*_metrics_<drug>.csv "
                              "(written by src/train/plotting.py) for Gate 0. Optional -- Gate 0 "
                              "reports 'not found' rather than failing if omitted or no match exists.")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--min_n", type=int, default=10)
    parser.add_argument("--alpha_fdr", type=float, default=0.05)
    parser.add_argument("--mc_k", type=float, default=1.5,
                         help="Medcouple adjusted-boxplot fence multiplier (1.5 = classic Tukey).")
    parser.add_argument("--min_entities", type=int, default=20,
                         help="Below this many background entities, medcouple falls back to symmetric MAD.")
    parser.add_argument("--floor_percentile", type=float, default=95.0,
                         help="Percentile of the pooled permutation-null |effect| distribution used as "
                              "the empirical Gate 1 floor.")
    parser.add_argument("--floor_n_perm", type=int, default=2000)
    parser.add_argument("--min_n_per_entity", type=int, default=8)
    parser.add_argument("--n_boot", type=int, default=2000, help="Gate 3 per-entity bootstrap resamples.")
    parser.add_argument("--n_bootstrap_gate1", type=int, default=2000,
                         help="Gate 1 cluster-bootstrap (BCa) resamples.")
    parser.add_argument("--min_cell_lines_for_ci", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    base_dir = Path(args.pige_base_dir)
    rng = np.random.default_rng(args.seed)

    if args.cancer_type:
        if not args.model_csv:
            parser.error("--model_csv is required when --cancer_type is given.")
        df_model = pd.read_csv(args.model_csv)
        cell_lines = df_model[df_model["OncotreePrimaryDisease"].str.contains(
            args.cancer_type, case=False, na=False)]["ModelID"].dropna().unique().tolist()
        print(f"[*] {len(cell_lines)} cell lines match cancer type '{args.cancer_type}' -- every "
              f"raw_scores cohort will be additionally restricted to this list.")
        output_tag = args.cancer_type
    else:
        cell_lines = []  # load_cohort() applies no filter when this is empty -- every cell line
                          # already present in each drug's own raw_scores file is used as-is.
        print("[*] No --cancer_type given -- using every cell line already present in each drug's "
              "own raw_scores file, with no additional cancer-type restriction.")
        output_tag = "AllCohorts"
    print(f"[*] Gate 4 pass/fail cohort: {args.test_cohort}; provenance-only cohort: {args.train_cohort}")

    with open(args.drugs_list) as f:
        drugs = [l.strip() for l in f if l.strip()]

    gate1_kwargs = dict(
        mc_k=args.mc_k, min_entities=args.min_entities,
        floor_percentile=args.floor_percentile, floor_n_perm=args.floor_n_perm,
        min_n_per_entity=args.min_n_per_entity, n_boot=args.n_boot,
        n_bootstrap_gate1=args.n_bootstrap_gate1, min_cell_lines_for_ci=args.min_cell_lines_for_ci,
    )

    all_gate0 = []
    all_final = []
    all_provenance = []
    all_gate1_diag = []

    for drug in drugs:
        print(f"\n[*] {drug}")
        result = run_calibration_for_drug(
            drug, base_dir, cell_lines, args.test_cohort, args.train_cohort,
            args.min_n, args.alpha_fdr, args.training_metrics_dir, rng=rng, **gate1_kwargs,
        )
        all_gate0.append(result["gate0"])
        if not result["final_calls"].empty:
            all_final.append(result["final_calls"])
        if not result["provenance"].empty:
            all_provenance.append(result["provenance"])
        all_gate1_diag.extend(result["gate1_diagnostics"])

        gate0 = result["gate0"]
        if gate0.get("Training_Metrics_Found"):
            print(f"    [Gate 0] Epochs completed: {gate0['Epochs_Completed']}, "
                  f"Best Internal Val Spearman: {gate0['Best_Internal_Val_Spearman']} "
                  f"(epoch {gate0['Best_Internal_Val_Spearman_Epoch']})")
            if gate0.get("Warning"):
                print(f"    [Gate 0][!] {gate0['Warning']}")
        else:
            print(f"    [Gate 0] {gate0.get('Warning')}")

        if not result["final_calls"].empty:
            call_counts = result["final_calls"]["Call"].value_counts().to_dict()
            print(f"    [Gates 1-4] Call counts ({args.test_cohort}): {call_counts}")

    gate0_df = pd.DataFrame(all_gate0)
    final_df = pd.concat(all_final, ignore_index=True) if all_final else pd.DataFrame()
    provenance_df = pd.concat(all_provenance, ignore_index=True) if all_provenance else pd.DataFrame()
    gate1_diag_df = pd.DataFrame(all_gate1_diag)

    combined_df = _build_combined_table(gate0_df, final_df, gate1_diag_df, provenance_df)

    if combined_df.empty:
        print("\n[*] No entities survived Gates 1-3 for any drug/perturbation, and no Gate 0 "
              "results either -- nothing to write.")
    else:
        csv_path = out_path / f"Calibration_Gates0to4_{output_tag}.csv"
        combined_df.to_csv(csv_path, index=False)
        print(f"\n[*] Combined per-entity results (Gates 0-4, one table) written to {csv_path.resolve()}")

        excel_path = out_path / f"Calibration_Gates0to4_{output_tag}.xlsx"
        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            combined_df.to_excel(writer, sheet_name="Calibration_Results", index=False)
        print(f"[*] Combined Excel workbook (single sheet) written to {excel_path.resolve()}")

    print(f"\n[*] Done. Results in {out_path.resolve()}")


if __name__ == "__main__":
    main()
