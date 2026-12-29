"""
calibration_pipeline/clinical_evidence_lookup.py -- Script 3 of 6.

Curated-knowledge annotation check: for every SINGLE-GENE entity that survived Script 1's
Gates 0-4 (Call != "None"), look up what three independent, already-curated knowledge bases
already know about that gene -- independent of anything in this project's own model or data.
Only Single_Gene entities are looked up here: CIViC/DGIdb/OncoKB all key off one HugoSymbol,
and none has a pathway- or gene-pair-level concept to query against (confirmed for OncoKB
directly against its own Swagger spec this session: `annotate/mutations/byProteinChange`
takes a single hugoSymbol + a single protein-change alteration, nothing else).

Three sources, each a DIFFERENT kind of check:

1. CIViC (https://civicdb.org) -- community-curated clinical evidence items, no API key.
   Ported unchanged from PIGE_CIViC_DGIdb_Lookup.py: uses CIViC's nightly bulk TSV exports
   (not the live GraphQL API -- see that file's docstring for why), joined locally.

2. DGIdb (https://dgidb.org) -- aggregated gene-drug interaction claims from ~30 source DBs,
   no clinical grading, no API key. Ported unchanged from PIGE_CIViC_DGIdb_Lookup.py: live
   GraphQL `interactions(geneNames: [...])` query, Relay-paginated.

3. OncoKB (https://www.oncokb.org) -- NEW in this script. Variant-level oncogenicity and
   FDA-style therapeutic actionability levels (1-4, R1-R2). Requires a free, REGISTERED API
   token (`--oncokb_api_token` or the ONCOKB_API_TOKEN env var) -- confirmed via this
   project's own OncoKB registration. Endpoint and schema confirmed directly against OncoKB's
   live Swagger spec (https://www.oncokb.org/api/v1/v2/api-docs?group=Public%20APIs, v1.7.0)
   this session, NOT assumed from memory:
     GET https://www.oncokb.org/api/v1/annotate/mutations/byProteinChange
     params: hugoSymbol, alteration (e.g. "V600E", no "p." prefix), tumorType (OncoTree code,
       optional, omitted here -- this project's cancer-type labels come from DepMap's
       OncotreePrimaryDisease, not an OncoTree code, and mapping one is out of scope).
     auth: `Authorization: Bearer <token>` header (not itself documented in the Swagger spec,
       but the standard, confirmed convention used by every third-party OncoKB client).
     response fields used: oncogenic, mutationEffect.knownEffect, highestSensitiveLevel,
       highestResistanceLevel, treatments[].drugs[].drugName, treatments[].level,
       geneSummary, variantSummary, geneExist, variantExist, hotspot, vus.

   OncoKB's core endpoint needs a SPECIFIC protein change (e.g. "PIK3CA H1047R"), not just a
   gene symbol -- a gene-level-only query (alteration omitted) still runs and reports
   `geneExist`/`geneSummary`, but `oncogenic` is almost always "Unknown" without a variant.
   So for each surviving gene, this queries (a) the gene alone once (does OncoKB recognize
   this gene at all), plus (b) once per DISTINCT real, observed HOTSPOT mutation for that
   gene in this drug's own cohort (from OmicsSomaticMutations.csv's `ProteinChange` /
   `Hotspot` columns, already available from Script 2's omics loading) -- hotspot-only to
   keep the per-gene call count small and focused on the alterations most likely to already
   carry an OncoKB annotation, not every single observed low-impact variant. Results across
   all queries for one gene are summarized into the single best (lowest-level) result, same
   pattern as CIViC/DGIdb's per-gene summarization.

   No endpoint here accepts expression/fold-change/pathway-level data, and there is no
   pair-level endpoint for a Double_Gene/Double_Pathway pair -- a null OncoKB result
   must be reported as "not independently confirmed by OncoKB", never "disproven", since
   OncoKB's absence of an entry is just as consistent with "not yet curated" as with
   "not oncogenic".

This script does NOT touch src/. All three sources are optional and independently toggleable
(--skip_civic / --skip_dgidb / --skip_oncokb) so a missing OncoKB token doesn't block CIViC/DGIdb.

USAGE
-----
    python calibration_pipeline/clinical_evidence_lookup.py ^
        --calibration_results calibration_pipeline/output/Alpelisib/Calibration_Gates0to4_Breast.csv ^
        --pige_base_dir "data/output_data/train_test_batch_results_latest/batch4_alpelisib-20261227T212853Z-1-001/batch4_alpelisib" ^
        --drug_name Alpelisib --mutation_csv data/input_data/OmicsSomaticMutations.csv ^
        --oncokb_api_token %ONCOKB_API_TOKEN%% ^
        --out_dir calibration_pipeline/output/Alpelisib

(PowerShell/cmd line-continuation is "^"; use a backslash on the same command in bash/WSL.)
Omit --oncokb_api_token (and leave ONCOKB_API_TOKEN unset) to run CIViC+DGIdb only -- OncoKB
is skipped with a clear message, not silently faked. Run with --help for every tunable.
"""

import argparse
import os
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

EVIDENCE_LEVEL_RANK = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}  # CIViC: A = strongest
ONCOKB_LEVEL_RANK = {  # lower = stronger/better-supported actionability
    "LEVEL_1": 0, "LEVEL_2": 1, "LEVEL_3A": 2, "LEVEL_3B": 3, "LEVEL_4": 4,
    "LEVEL_R1": 5, "LEVEL_R2": 6,
}

CIVIC_NIGHTLY_BASE = "https://civicdb.org/downloads/nightly"
CIVIC_NIGHTLY_FILES = {
    "variants": "nightly-VariantSummaries.tsv",
    "evidence": "nightly-ClinicalEvidenceSummaries.tsv",
}
DGIDB_GRAPHQL_URL = "https://dgidb.org/api/graphql"
DGIDB_QUERY = """
query($genes: [String!], $after: String) {
  interactions(geneNames: $genes, first: 500, after: $after) {
    nodes {
      gene { name }
      drug { name }
      interactionScore
      sources { sourceDbName }
    }
    pageInfo { hasNextPage endCursor }
    totalCount
  }
}
"""
ONCOKB_BASE_URL = "https://www.oncokb.org/api/v1"
ONCOKB_ANNOTATE_PATH = "/annotate/mutations/byProteinChange"


# =================================================================================================
# CIViC -- ported unchanged from PIGE_CIViC_DGIdb_Lookup.py.
# =================================================================================================

def download_civic_nightly(cache_dir: Path, force_refresh: bool = False) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key, fname in CIVIC_NIGHTLY_FILES.items():
        p = cache_dir / fname
        if force_refresh or not p.exists():
            url = f"{CIVIC_NIGHTLY_BASE}/{fname}"
            print(f"[*] Downloading {url}")
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            p.write_bytes(resp.content)
        else:
            print(f"[*] Using cached {p}")
        paths[key] = p
    return paths


def build_civic_gene_evidence(paths: dict) -> pd.DataFrame:
    variants = pd.read_csv(paths["variants"], sep="\t", dtype=str)
    evidence = pd.read_csv(paths["evidence"], sep="\t", dtype=str)
    variants = variants.dropna(subset=["gene", "single_variant_molecular_profile_id"]).copy()
    variants["gene"] = variants["gene"].str.upper().str.strip()
    variant_gene_map = (
        variants[["single_variant_molecular_profile_id", "gene"]]
        .drop_duplicates()
        .rename(columns={"single_variant_molecular_profile_id": "molecular_profile_id"})
    )
    return evidence.merge(variant_gene_map, on="molecular_profile_id", how="inner")


def summarize_civic(gene_evidence_df: pd.DataFrame, genes: List[str], drug_name: Optional[str]) -> pd.DataFrame:
    drug_name_lower = drug_name.lower() if drug_name else None
    rows = []
    for gene in genes:
        sub = gene_evidence_df[gene_evidence_df["gene"] == gene.upper()]
        if sub.empty:
            rows.append({
                "Gene": gene, "CIViC_N_Evidence_Items": 0, "CIViC_Best_Evidence_Level": None,
                "CIViC_Diseases": "", "CIViC_Therapies": "", "CIViC_Drug_Specific_Hit": False,
                "CIViC_Drug_Specific_Best_Level": None,
            })
            continue
        levels = sub["evidence_level"].map(EVIDENCE_LEVEL_RANK)
        best_level = sub["evidence_level"].iloc[int(levels.values.argmin())] if levels.notna().any() else None
        diseases = sorted(set(sub["disease"].dropna()))
        therapies_flat = sorted(set(
            t.strip() for cell in sub["therapies"].dropna() for t in cell.split(",") if t.strip()
        ))
        drug_hit_mask = pd.Series(False, index=sub.index)
        drug_specific_best_level = None
        if drug_name_lower:
            drug_hit_mask = sub["therapies"].fillna("").str.lower().str.contains(drug_name_lower)
            if drug_hit_mask.any():
                sub_hit = sub[drug_hit_mask]
                lv = sub_hit["evidence_level"].map(EVIDENCE_LEVEL_RANK)
                if lv.notna().any():
                    drug_specific_best_level = sub_hit["evidence_level"].iloc[int(lv.values.argmin())]

        def _truncate(items, n=5):
            s = "; ".join(items[:n])
            return s + ("..." if len(items) > n else "")

        rows.append({
            "Gene": gene, "CIViC_N_Evidence_Items": int(len(sub)), "CIViC_Best_Evidence_Level": best_level,
            "CIViC_Diseases": _truncate(diseases), "CIViC_Therapies": _truncate(therapies_flat),
            "CIViC_Drug_Specific_Hit": bool(drug_hit_mask.any()),
            "CIViC_Drug_Specific_Best_Level": drug_specific_best_level,
        })
    return pd.DataFrame(rows)


# =================================================================================================
# DGIdb -- ported unchanged from PIGE_CIViC_DGIdb_Lookup.py.
# =================================================================================================

def query_dgidb_interactions(
    genes: List[str], batch_size: int = 25, sleep_sec: float = 0.3, max_pages_per_batch: int = 20,
) -> pd.DataFrame:
    rows = []
    gene_batches = [genes[i:i + batch_size] for i in range(0, len(genes), batch_size)]
    for bi, batch in enumerate(gene_batches):
        after = None
        for _ in range(max_pages_per_batch):
            payload = {"query": DGIDB_QUERY, "variables": {"genes": batch, "after": after}}
            resp = requests.post(DGIDB_GRAPHQL_URL, json=payload, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            if "errors" in data:
                raise RuntimeError(f"DGIdb GraphQL error: {data['errors']}")
            block = data["data"]["interactions"]
            for node in block["nodes"]:
                rows.append({
                    "Gene": node["gene"]["name"].upper(), "Drug": node["drug"]["name"],
                    "Interaction_Score": node["interactionScore"],
                    "Sources": ";".join(s["sourceDbName"] for s in node["sources"]),
                })
            if not block["pageInfo"]["hasNextPage"]:
                break
            after = block["pageInfo"]["endCursor"]
            time.sleep(sleep_sec)
        print(f"[*] DGIdb batch {bi + 1}/{len(gene_batches)} done ({len(rows)} interactions so far)")
        time.sleep(sleep_sec)
    return pd.DataFrame(rows)


def summarize_dgidb(interactions_df: pd.DataFrame, genes: List[str], drug_name: Optional[str]) -> pd.DataFrame:
    drug_name_lower = drug_name.lower() if drug_name else None
    rows = []
    for gene in genes:
        sub = interactions_df[interactions_df["Gene"] == gene.upper()] if not interactions_df.empty else interactions_df
        if sub.empty:
            rows.append({
                "Gene": gene, "DGIdb_N_Interactions": 0, "DGIdb_N_Distinct_Drugs": 0,
                "DGIdb_Top_Drugs": "", "DGIdb_Drug_Specific_Hit": False, "DGIdb_Drug_Specific_Score": None,
            })
            continue
        top = sub.sort_values("Interaction_Score", ascending=False)
        top_drugs = "; ".join(top["Drug"].head(5).tolist())
        hit_mask = pd.Series(False, index=sub.index)
        drug_score = None
        if drug_name_lower:
            hit_mask = sub["Drug"].str.lower().str.contains(drug_name_lower)
            if hit_mask.any():
                drug_score = float(sub.loc[hit_mask, "Interaction_Score"].max())
        rows.append({
            "Gene": gene, "DGIdb_N_Interactions": int(len(sub)), "DGIdb_N_Distinct_Drugs": int(sub["Drug"].nunique()),
            "DGIdb_Top_Drugs": top_drugs, "DGIdb_Drug_Specific_Hit": bool(hit_mask.any()),
            "DGIdb_Drug_Specific_Score": drug_score,
        })
    return pd.DataFrame(rows)


# =================================================================================================
# OncoKB -- new. Endpoint/schema confirmed directly against OncoKB's live Swagger spec this
# session (see module docstring).
# =================================================================================================

def strip_protein_change_prefix(protein_change: str) -> Optional[str]:
    """OmicsSomaticMutations.csv's ProteinChange is "p.H1047R"-style (confirmed directly
    against the real file); OncoKB's `alteration` parameter wants "H1047R" (no "p." prefix,
    confirmed examples in OncoKB's own docs/clients: "V600E", "T790M", "G12D")."""
    if not isinstance(protein_change, str):
        return None
    return protein_change[2:] if protein_change.startswith("p.") else protein_change


def find_observed_hotspot_mutations_batch(
    mutation_csv_path: Path, genes: Set[str], cell_lines: list, chunksize: int = 500_000,
) -> Dict[str, Set[str]]:
    """Scans OmicsSomaticMutations.csv ONCE for every gene simultaneously (same batching
    pattern as gene_spearman_clinical_magnitude.py's load_mutation_status_batch), collecting
    distinct observed, stripped ProteinChange values WHERE Hotspot == True -- restricting to
    hotspots keeps the OncoKB call count per gene small and focused on the mutations most
    likely to already carry a curated annotation, rather than querying every single observed
    low-impact passenger variant.

    Returns {gene: set of distinct "H1047R"-style alteration strings}. A gene with zero
    observed hotspot mutations in this cohort still gets an (empty) entry.
    """
    cell_lines_set = set(cell_lines)
    result: Dict[str, Set[str]] = {g: set() for g in genes}
    if not genes:
        return result
    usecols = ["HugoSymbol", "ModelID", "ProteinChange", "Hotspot"]
    for chunk in pd.read_csv(mutation_csv_path, usecols=usecols, chunksize=chunksize):
        hit = chunk[
            chunk["HugoSymbol"].isin(genes) & chunk["ModelID"].isin(cell_lines_set)
            & (chunk["Hotspot"] == True)  # noqa: E712 -- pandas bool column, `is True` would break vectorization
        ]
        if len(hit):
            for gene, group in hit.groupby("HugoSymbol"):
                stripped = {strip_protein_change_prefix(p) for p in group["ProteinChange"].dropna().unique()}
                result[gene].update(p for p in stripped if p)
    return result


def query_oncokb_by_protein_change(
    api_token: str, hugo_symbol: str, alteration: Optional[str] = None,
    tumor_type: Optional[str] = None, timeout: int = 30,
) -> Optional[dict]:
    """GET https://www.oncokb.org/api/v1/annotate/mutations/byProteinChange -- params and
    response fields confirmed directly against OncoKB's live Swagger spec (v1.7.0) this
    session. `alteration=None` still runs (gene-level-only query); OncoKB's `oncogenic` field
    is almost always "Unknown" without a specific alteration, but `geneExist`/`geneSummary`
    are still populated. Returns None (with a printed warning) on any HTTP error rather than
    raising, so one bad gene/alteration doesn't abort the whole batch.
    """
    headers = {"Authorization": f"Bearer {api_token}"}
    params: Dict[str, str] = {"hugoSymbol": hugo_symbol}
    if alteration:
        params["alteration"] = alteration
    if tumor_type:
        params["tumorType"] = tumor_type
    try:
        resp = requests.get(ONCOKB_BASE_URL + ONCOKB_ANNOTATE_PATH, headers=headers, params=params, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        print(f"    [!] OncoKB query failed for {hugo_symbol} ({alteration or 'gene-level'}): {exc}")
        return None


def _oncokb_level_rank(level: Optional[str]) -> int:
    return ONCOKB_LEVEL_RANK.get(level, 99)


def summarize_oncokb_responses(
    responses: List[Tuple[Optional[str], Optional[dict]]], drug_name: Optional[str],
) -> Dict[str, Any]:
    """Reduces every (alteration, response) pair queried for one gene into a single best
    (lowest-level / most-oncogenic) summary row, same per-gene-summarization pattern as
    summarize_civic()/summarize_dgidb(). `responses` includes the gene-level-only query
    (alteration=None) plus one entry per distinct observed hotspot alteration.
    """
    drug_name_lower = drug_name.lower() if drug_name else None
    valid = [(alt, r) for alt, r in responses if r is not None]
    if not valid:
        return {
            "OncoKB_Gene_Exists": None, "OncoKB_Variant_Exists": None,
            "OncoKB_Best_Oncogenic": None, "OncoKB_Best_Mutation_Effect": None,
            "OncoKB_Highest_Sensitive_Level": None, "OncoKB_Highest_Resistance_Level": None,
            "OncoKB_Gene_Summary": None, "OncoKB_Alterations_Checked": "",
            "OncoKB_Drug_Specific_Hit": False, "OncoKB_Drug_Specific_Level": None,
            "OncoKB_Note": "All OncoKB queries failed or none were attempted -- not independently "
                           "confirmed by OncoKB (this is NOT evidence the gene is non-oncogenic).",
        }

    oncogenic_rank = {"Oncogenic": 0, "Likely Oncogenic": 1, "Resistance": 2, "Inconclusive": 3,
                       "Likely Neutral": 4, "Unknown": 5}
    best_onco_alt, best_onco_resp = min(
        valid, key=lambda pair: oncogenic_rank.get((pair[1] or {}).get("oncogenic"), 99)
    )
    gene_exist = any((r or {}).get("geneExist") for _, r in valid)
    variant_exist = any((r or {}).get("variantExist") for _, r in valid)

    best_sensitive = None
    best_resistance = None
    gene_summary = None
    drug_hits: List[Tuple[str, str]] = []  # (drug, level)
    for alt, resp in valid:
        if resp is None:
            continue
        gene_summary = gene_summary or resp.get("geneSummary") or None
        sens = resp.get("highestSensitiveLevel")
        if sens and (best_sensitive is None or _oncokb_level_rank(sens) < _oncokb_level_rank(best_sensitive)):
            best_sensitive = sens
        resist = resp.get("highestResistanceLevel")
        if resist and (best_resistance is None or _oncokb_level_rank(resist) < _oncokb_level_rank(best_resistance)):
            best_resistance = resist
        for t in resp.get("treatments") or []:
            level = t.get("level")
            for d in t.get("drugs") or []:
                name = d.get("drugName")
                if name:
                    drug_hits.append((name, level))

    drug_specific_level = None
    drug_specific_hit = False
    if drug_name_lower:
        matches = [(name, level) for name, level in drug_hits if drug_name_lower in name.lower()]
        if matches:
            drug_specific_hit = True
            drug_specific_level = min(matches, key=lambda pair: _oncokb_level_rank(pair[1]))[1]

    checked = [alt if alt else "(gene-level)" for alt, _ in valid]
    return {
        "OncoKB_Gene_Exists": gene_exist, "OncoKB_Variant_Exists": variant_exist,
        "OncoKB_Best_Oncogenic": (best_onco_resp or {}).get("oncogenic"),
        "OncoKB_Best_Mutation_Effect": ((best_onco_resp or {}).get("mutationEffect") or {}).get("knownEffect"),
        "OncoKB_Highest_Sensitive_Level": best_sensitive, "OncoKB_Highest_Resistance_Level": best_resistance,
        "OncoKB_Gene_Summary": gene_summary, "OncoKB_Alterations_Checked": "; ".join(checked),
        "OncoKB_Drug_Specific_Hit": drug_specific_hit, "OncoKB_Drug_Specific_Level": drug_specific_level,
        "OncoKB_Note": None,
    }


def run_oncokb_lookup(
    genes: List[str], drug_name: Optional[str], api_token: str,
    mutation_csv: Optional[Path], cell_lines: Optional[list], sleep_sec: float = 0.2,
) -> pd.DataFrame:
    hotspot_map: Dict[str, Set[str]] = {g: set() for g in genes}
    if mutation_csv is not None and mutation_csv.exists() and cell_lines:
        hotspot_map = find_observed_hotspot_mutations_batch(mutation_csv, set(genes), cell_lines)

    rows = []
    for i, gene in enumerate(genes):
        responses: List[Tuple[Optional[str], Optional[dict]]] = []
        responses.append((None, query_oncokb_by_protein_change(api_token, gene, alteration=None)))
        time.sleep(sleep_sec)
        for alt in sorted(hotspot_map.get(gene, set())):
            responses.append((alt, query_oncokb_by_protein_change(api_token, gene, alteration=alt)))
            time.sleep(sleep_sec)
        summary = summarize_oncokb_responses(responses, drug_name)
        summary["Gene"] = gene
        rows.append(summary)
        print(f"[*] OncoKB {i + 1}/{len(genes)}: {gene} "
              f"({len(responses)} quer{'y' if len(responses) == 1 else 'ies'}, "
              f"{len(hotspot_map.get(gene, set()))} observed hotspot alteration(s) in this cohort)")
    return pd.DataFrame(rows)


# =================================================================================================
# Orchestration
# =================================================================================================

def load_single_gene_survivors(calibration_results: pd.DataFrame) -> List[str]:
    survivors = calibration_results[
        (calibration_results["Perturbation"] == "Single_Gene")
        & (calibration_results["Call"].isin(["Target", "Shield"]))
    ]
    return sorted(set(survivors["Entity"].dropna().astype(str)))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "PIGE Calibration Pipeline -- Script 3: CIViC + DGIdb + OncoKB clinical-evidence "
            "lookup for Single_Gene entities that survived Script 1 (Call != 'None')."
        ),
        epilog=(
            "Example (CIViC + DGIdb only, no OncoKB token):\n"
            "  python calibration_pipeline/clinical_evidence_lookup.py "
            "--calibration_results calibration_pipeline/output/Alpelisib/Calibration_Gates0to4_Breast.csv "
            "--drug_name Alpelisib --out_dir calibration_pipeline/output/Alpelisib\n\n"
            "Add --oncokb_api_token (or set ONCOKB_API_TOKEN) plus --mutation_csv and --pige_base_dir "
            "to also run OncoKB."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--calibration_results", required=True,
                         help="Script 1's combined output CSV (Calibration_Gates0to4_<tag>.csv).")
    parser.add_argument("--drug_name", required=True, help="Used to flag drug-specific hits in all three sources.")
    parser.add_argument("--out_dir", required=True)

    parser.add_argument("--skip_civic", action="store_true")
    parser.add_argument("--civic_cache_dir", type=Path, default=Path("CIViC_Cache"),
                         help="Where CIViC's nightly TSV exports are cached. Safe to delete -- re-downloaded next run.")
    parser.add_argument("--force_refresh_civic", action="store_true")

    parser.add_argument("--skip_dgidb", action="store_true")
    parser.add_argument("--dgidb_batch_size", type=int, default=25)
    parser.add_argument("--dgidb_sleep", type=float, default=0.3)

    parser.add_argument("--skip_oncokb", action="store_true")
    parser.add_argument("--oncokb_api_token", default=None,
                         help="OncoKB API token. Falls back to the ONCOKB_API_TOKEN env var. If neither "
                              "is set, OncoKB is skipped with a clear message (not run with a fake token).")
    parser.add_argument("--mutation_csv", default=None,
                         help="Path to DepMap OmicsSomaticMutations.csv -- needed for OncoKB's "
                              "per-gene observed-hotspot-alteration lookup.")
    parser.add_argument("--pige_base_dir", default=None,
                         help="Base dir used by Script 1, needed to pull this cohort's cell-line IDs "
                              "for the OncoKB hotspot-mutation lookup (reads one SingleGeneKO raw_scores "
                              "file's index).")
    parser.add_argument("--test_cohort", default="gdsc0_true_test")
    parser.add_argument("--oncokb_sleep", type=float, default=0.2)

    parser.add_argument("--max_genes", type=int, default=None, help="Quick-test cap before running the full list.")
    args = parser.parse_args()

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    calibration_results = pd.read_csv(args.calibration_results)
    genes = load_single_gene_survivors(calibration_results)
    if args.max_genes:
        genes = genes[: args.max_genes]
    print(f"[*] {len(genes)} unique Single_Gene survivors (Call in Target/Shield) to look up "
          f"(drug_name={args.drug_name!r})")
    if not genes:
        print("[*] Nothing to do.")
        return

    civic_summary = pd.DataFrame({"Gene": genes})
    if not args.skip_civic:
        paths = download_civic_nightly(args.civic_cache_dir, args.force_refresh_civic)
        gene_evidence_df = build_civic_gene_evidence(paths)
        civic_summary = summarize_civic(gene_evidence_df, genes, args.drug_name)

    dgidb_summary = pd.DataFrame({"Gene": genes})
    if not args.skip_dgidb:
        interactions_df = query_dgidb_interactions(genes, batch_size=args.dgidb_batch_size, sleep_sec=args.dgidb_sleep)
        dgidb_summary = summarize_dgidb(interactions_df, genes, args.drug_name)

    oncokb_summary = pd.DataFrame({"Gene": genes})
    api_token = args.oncokb_api_token or os.environ.get("ONCOKB_API_TOKEN")
    if args.skip_oncokb:
        print("[*] --skip_oncokb set -- OncoKB not run.")
    elif not api_token:
        print("[*] No OncoKB API token (--oncokb_api_token / ONCOKB_API_TOKEN) -- OncoKB skipped. "
              "This is NOT the same as 'not oncogenic': it means OncoKB simply wasn't checked.")
    elif not args.mutation_csv or not args.pige_base_dir:
        print("[*] OncoKB token provided but --mutation_csv/--pige_base_dir missing -- OncoKB skipped "
              "(needed for the per-gene observed-hotspot-alteration lookup).")
    else:
        mutation_csv = Path(args.mutation_csv)
        raw_path = (
            Path(args.pige_base_dir) / "SingleGeneKO" / args.test_cohort / "raw_scores"
            / f"{args.drug_name}_{args.test_cohort}_knockout_raw_scores.csv"
        )
        if not raw_path.exists():
            print(f"[*] {raw_path} not found -- OncoKB skipped (no cell-line list to scope the "
                  f"hotspot-mutation lookup to).")
        else:
            cell_lines = pd.read_csv(raw_path, index_col=0).index.tolist()
            oncokb_summary = run_oncokb_lookup(
                genes, args.drug_name, api_token, mutation_csv, cell_lines, sleep_sec=args.oncokb_sleep,
            )

    combined = civic_summary.merge(dgidb_summary, on="Gene", how="outer").merge(oncokb_summary, on="Gene", how="outer")

    csv_path = out_path / "Clinical_Evidence_Lookup.csv"
    combined.to_csv(csv_path, index=False)
    print(f"\n[*] Combined CIViC + DGIdb + OncoKB lookup written to {csv_path.resolve()}")

    excel_path = out_path / "Clinical_Evidence_Lookup.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        combined.to_excel(writer, sheet_name="Results", index=False)
    print(f"[*] Combined Excel workbook (single sheet) written to {excel_path.resolve()}")

    n_civic = int((combined.get("CIViC_N_Evidence_Items", 0) > 0).sum()) if "CIViC_N_Evidence_Items" in combined else 0
    n_dgidb = int((combined.get("DGIdb_N_Interactions", 0) > 0).sum()) if "DGIdb_N_Interactions" in combined else 0
    n_oncokb = int((combined.get("OncoKB_Gene_Exists") == True).sum()) if "OncoKB_Gene_Exists" in combined else 0
    n_drug_specific = int((
        combined.get("CIViC_Drug_Specific_Hit", False)
        | combined.get("DGIdb_Drug_Specific_Hit", False)
        | combined.get("OncoKB_Drug_Specific_Hit", False)
    ).sum())
    print(f"\n[*] {len(combined)} genes checked; {n_civic} have >=1 CIViC evidence item; "
          f"{n_dgidb} have >=1 DGIdb interaction; {n_oncokb} exist in OncoKB; "
          f"{n_drug_specific} have a hit specific to drug_name='{args.drug_name}' in any source.")
    print(f"[*] Done. Results in {out_path.resolve()}")


if __name__ == "__main__":
    main()
