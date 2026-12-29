"""
calibration_pipeline/synlethdb_lookup.py -- Script 5 of 6: SynLethDB cross-reference.
Synthetic_Lethal_Candidate pairs.

Only entities called "Synthetic_Lethal_Candidate" are checked here -- NOT "Same_Pathway_Overlap".
threshold_calibration.py's double-knockout synergy score is
`(baseline - double_KO) - (importance1 + importance2)`: a POSITIVE, significant value means the
double knockout drops predicted response far MORE than either single knockout predicts (each gene
alone is near-dispensable, losing both is not) -- the actual redundancy relationship synthetic
lethality describes, now labeled "Synthetic_Lethal_Candidate". A NEGATIVE, significant value means
the double knockout drops response LESS than the sum of the individual drops (sub-additive),
consistent with the two genes sitting in the same signaling axis rather than being synthetic
lethal -- now labeled "Same_Pathway_Overlap" and intentionally excluded from this lookup, since
checking non-SL-by-definition pairs against an SL database was comparing different concepts.

Only Double_Gene entities are looked up here: SynLethDB (https://synlethdb.com) is a gene-pair
database (every row is x_type=Gene, relation=SL, y_type=Gene) -- it has no pathway-level concept,
so Double_Pathway Synthetic_Lethal_Candidate pairs cannot be matched against it directly (a
pathway-level extension would need to expand each pathway pair into its member genes via the
pickled pathway graph's 'genes' node attribute and check for any SL-flagged gene pair across the
two sets -- not done here, out of this script's scope).

Also worth keeping in mind even for a correctly-signed pair: SynLethDB's SL/NONSL labels come from
general cell-viability screens (no drug involved), while our synergy score is specific to one
drug's predicted response. These are related but distinct constructs -- a real match here is a
genuine confirmatory signal, but a non-match does not disprove our finding, since the pair may
simply not have been tested in a comparable (drug-agnostic viability) context.

Uses two local bulk TSV exports (not SynLethDB's web UI, which is JS-rendered and has no confirmed
API/bulk-download mechanics reachable by this project's tooling): `Human.SL.detailed.tsv` (positive
SL pairs) and `Human.non.SL.detailed.tsv` (pairs explicitly tested and found NOT synthetic lethal --
a real negative-control set, which CIViC/DGIdb don't have an equivalent of). Both must already exist
locally (default: `SynLethDB/` at the repo root) -- this script does not download them.

Each row's `rel_source` names the evidence method (e.g. "CRISPR/CRISPRi", "High Throughput",
"GenomeRNAi", "Computational Prediction", "Text Mining", "Decipher", "Synlethality"). These are NOT
equally trustworthy: CRISPR/CRISPRi, High/Low Throughput, RNAi Screen, GenomeRNAi, and Drug Screen
are real experimental assays; Computational Prediction, Text Mining, Decipher, and Synlethality are
predictions or curated-database cross-references, not direct experimental evidence. This script tiers
every row as "experimental" (matches one of the experimental keywords, possibly combined with other
tags) or "weak" (prediction/text-mining/curation only), and classifies each of our pipeline's gene
pairs by the STRONGEST evidence on each side (SL vs NONSL) -- not just by whether any label exists --
because the same pair can appear in both files with conflicting labels from different-quality
sources. Confirmed example: CDKN2A<->TP53 is labeled SL only by "Computational Prediction", but
labeled NONSL by "High Throughput;CRISPR/CRISPRi" (real CRISPR screens in A549/HeLa/293T) -- the
stronger evidence says this pair is NOT synthetic lethal, despite a weaker source saying it is.

Verdict categories (per pair):
  Not_Found                        -- pair absent from both files entirely.
  SL_Strong                        -- SL backed by >=1 experimental row, no NONSL claim at all.
  SL_WeakOnly                      -- SL backed only by prediction/text-mining, no NONSL claim.
  NONSL_Strong                     -- NONSL backed by >=1 experimental row, no SL claim at all.
  NONSL_WeakOnly                   -- NONSL backed only by weak evidence, no SL claim.
  Conflicting_BothStrong           -- experimental evidence for BOTH SL and NONSL.
  SL_Strong_weakNONSLconflict      -- experimental SL evidence, but a weaker NONSL claim also exists.
  NONSL_Strong_weakSLconflict      -- experimental NONSL evidence, but a weaker SL claim also exists.
  Conflicting_BothWeak             -- only weak evidence on both sides, disagreeing.

Expect most pairs to be Not_Found: SynLethDB's ~38k curated/tested SL pairs are a tiny fraction of
the combinatorial space of any model's own candidate pairs, so a null result here means "not yet
documented either way", never "disproven".

This script does NOT touch src/.

USAGE
-----
    python calibration_pipeline/synlethdb_lookup.py ^
        --calibration_results calibration_pipeline/output/Afatinib/Calibration_Gates0to4_Breast.csv ^
        --drug_name Afatinib --out_dir calibration_pipeline/output/Afatinib

(PowerShell/cmd line-continuation is "^"; use a backslash on the same command in bash/WSL.)
Run with --help for every tunable.
"""

import argparse
from pathlib import Path
from typing import List

import pandas as pd

EXPERIMENTAL_KEYWORDS = [
    "CRISPR", "High Throughput", "Low Throughput", "RNAi Screen", "GenomeRNAi", "Drug Screen",
]


def is_experimental(source: str) -> bool:
    source = source or ""
    return any(kw.lower() in source.lower() for kw in EXPERIMENTAL_KEYWORDS)


def load_synlethdb(sl_path: Path, nonsl_path: Path) -> pd.DataFrame:
    sl = pd.read_csv(sl_path, sep="\t", dtype=str)
    sl["relation"] = "SL"
    nonsl = pd.read_csv(nonsl_path, sep="\t", dtype=str)
    nonsl["relation"] = "NONSL"
    combined = pd.concat([sl, nonsl], ignore_index=True, sort=False)

    combined["gene1"] = combined["x_name"].astype(str).str.upper().str.strip()
    combined["gene2"] = combined["y_name"].astype(str).str.upper().str.strip()
    lo = combined[["gene1", "gene2"]].min(axis=1)
    hi = combined[["gene1", "gene2"]].max(axis=1)
    combined["pair_key"] = lo + "|" + hi

    combined["rel_source"] = combined["rel_source"].fillna("")
    combined["is_experimental"] = combined["rel_source"].apply(is_experimental)
    return combined


def load_double_gene_survivors(calibration_results: pd.DataFrame) -> List[str]:
    survivors = calibration_results[
        (calibration_results["Perturbation"] == "Double_Gene")
        & (calibration_results["Call"] == "Synthetic_Lethal_Candidate")
    ]
    return sorted(set(survivors["Entity"].dropna().astype(str)))


def classify_pair(entity: str, synlethdb: pd.DataFrame) -> dict:
    parts = [p.strip().upper() for p in entity.split("<->")]
    if len(parts) != 2:
        return {"Entity": entity, "SynLethDB_Verdict": "Invalid_Entity_Format",
                "SynLethDB_N_Evidence_Rows": 0, "SynLethDB_Evidence_Detail": "",
                "SynLethDB_Cell_Lines": "", "SynLethDB_PubMed_IDs": ""}

    g1, g2 = sorted(parts)
    key = f"{g1}|{g2}"
    rows = synlethdb[synlethdb["pair_key"] == key]
    if rows.empty:
        return {"Entity": entity, "SynLethDB_Verdict": "Not_Found",
                "SynLethDB_N_Evidence_Rows": 0, "SynLethDB_Evidence_Detail": "",
                "SynLethDB_Cell_Lines": "", "SynLethDB_PubMed_IDs": ""}

    sl_exp = bool(((rows["relation"] == "SL") & rows["is_experimental"]).any())
    sl_comp = bool(((rows["relation"] == "SL") & ~rows["is_experimental"]).any())
    nonsl_exp = bool(((rows["relation"] == "NONSL") & rows["is_experimental"]).any())
    nonsl_comp = bool(((rows["relation"] == "NONSL") & ~rows["is_experimental"]).any())
    has_sl = sl_exp or sl_comp
    has_nonsl = nonsl_exp or nonsl_comp

    if has_sl and has_nonsl:
        if sl_exp and nonsl_exp:
            verdict = "Conflicting_BothStrong"
        elif sl_exp:
            verdict = "SL_Strong_weakNONSLconflict"
        elif nonsl_exp:
            verdict = "NONSL_Strong_weakSLconflict"
        else:
            verdict = "Conflicting_BothWeak"
    elif has_sl:
        verdict = "SL_Strong" if sl_exp else "SL_WeakOnly"
    else:
        verdict = "NONSL_Strong" if nonsl_exp else "NONSL_WeakOnly"

    detail = "; ".join(f"{r.relation}:{r.rel_source}" for r in rows.itertuples())
    cell_lines = "; ".join(sorted({c for c in rows.get("cell_line", pd.Series(dtype=str)).dropna().astype(str) if c and c != '""'}))
    pubmed_ids = "; ".join(sorted({p for p in rows.get("pubmed_id", pd.Series(dtype=str)).dropna().astype(str) if p}))

    return {
        "Entity": entity,
        "SynLethDB_Verdict": verdict,
        "SynLethDB_N_Evidence_Rows": int(len(rows)),
        "SynLethDB_Evidence_Detail": detail,
        "SynLethDB_Cell_Lines": cell_lines,
        "SynLethDB_PubMed_IDs": pubmed_ids,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "PIGE Calibration Pipeline -- SynLethDB cross-reference for Double_Gene "
            "Synthetic_Lethal_Candidate pairs that survived Script 1 "
            "(Perturbation == 'Double_Gene', Call == 'Synthetic_Lethal_Candidate')."
        ),
        epilog=(
            "Example:\n"
            "  python calibration_pipeline/synlethdb_lookup.py "
            "--calibration_results calibration_pipeline/output/Afatinib/Calibration_Gates0to4_Breast.csv "
            "--drug_name Afatinib --out_dir calibration_pipeline/output/Afatinib"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--calibration_results", required=True,
                         help="Script 1's combined output CSV (Calibration_Gates0to4_<tag>.csv).")
    parser.add_argument("--drug_name", required=True, help="Used only for logging/output naming.")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--synlethdb_dir", type=Path, default=Path("SynLethDB"),
                         help="Directory containing Human.SL.detailed.tsv and Human.non.SL.detailed.tsv.")
    parser.add_argument("--max_pairs", type=int, default=None, help="Quick-test cap before running the full list.")
    args = parser.parse_args()

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    calibration_results = pd.read_csv(args.calibration_results)
    pairs = load_double_gene_survivors(calibration_results)
    if args.max_pairs:
        pairs = pairs[: args.max_pairs]
    print(f"[*] {len(pairs)} unique Double_Gene Synthetic_Lethal_Candidate survivors to look up "
          f"(drug_name={args.drug_name!r})")
    if not pairs:
        print("[*] Nothing to do.")
        return

    sl_path = args.synlethdb_dir / "Human.SL.detailed.tsv"
    nonsl_path = args.synlethdb_dir / "Human.non.SL.detailed.tsv"
    if not sl_path.exists() or not nonsl_path.exists():
        print(f"[*] SynLethDB files not found under {args.synlethdb_dir.resolve()} -- skipping.")
        return

    synlethdb = load_synlethdb(sl_path, nonsl_path)
    print(f"[*] Loaded SynLethDB: {len(synlethdb)} rows, {synlethdb['pair_key'].nunique()} unique gene pairs.")

    results = [classify_pair(p, synlethdb) for p in pairs]
    combined = pd.DataFrame(results)

    csv_path = out_path / "SynLethDB_Lookup.csv"
    combined.to_csv(csv_path, index=False)

    counts = combined["SynLethDB_Verdict"].value_counts()
    print(f"\n[*] Verdict counts:\n{counts.to_string()}")
    n_found = int((combined["SynLethDB_Verdict"] != "Not_Found").sum())
    print(f"\n[*] {len(combined)} pairs checked; {n_found} found in SynLethDB (either file).")
    print(f"[*] Written to {csv_path.resolve()}")


if __name__ == "__main__":
    main()
