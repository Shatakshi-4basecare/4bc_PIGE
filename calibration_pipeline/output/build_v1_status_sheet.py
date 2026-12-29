"""One-off script: appends a 'V1 Build Status (Detailed)' sheet to
PIGE_Calibration_Gates_Overview.xlsx, matching the existing 'Detailed Reference' sheet's
exact column format and cell styling. Scratch script, not part of calibration_pipeline/."""

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

SRC = r"D:\RNA_Project_&_Synthetic_Lethality\PIGE\PIGE_Calibration_Gates_Overview.xlsx"

HEADER = [
    "Gate / Check Name",
    "What It Checks (In Detail)",
    "Example (Real Project Numbers)",
    "How It Works",
    "Why It's Necessary",
    "Is It a Legit / Established Method?",
]

ROWS = [
    # Gate 0
    (
        "Gate 0 - Model Quality",
        "Built in calibration_pipeline/threshold_calibration.py (gate0_model_training_validity, "
        "find_training_metrics_csv). Diagnostic-only, exactly as originally scoped: reports "
        "Epochs_Completed and Best_Internal_Val_Spearman per drug, does not block anything "
        "downstream.",
        "On the real Alpelisib/Breast sanity run this session, no --training_metrics_dir was "
        "supplied, so Gate 0 correctly reported 'not found' for that drug rather than crashing or "
        "fabricating a number -- the graceful-missing-input path was exercised, but Gate 0 has NOT "
        "yet been exercised against a real fold_*_metrics_<drug>.csv file in this build.",
        "Searches recursively for fold_*_metrics_<drug>.csv (written by src/train/plotting.py). "
        "Reads Epochs_Completed + Best_Internal_Val_Spearman and compares them loosely against the "
        "README's pooled benchmarks (CV=0.84, external=0.56) -- comparison only, no hard cutoff "
        "enforced.",
        "Same rationale as the original plan: without this, a poorly-trained model's knockout "
        "scores would flow into every statistical gate as if equally trustworthy as a well-trained "
        "model's.",
        "Unchanged from the original plan's assessment: standard ML practice applied as a formal "
        "gate, not a published statistical method. Still no fixed cutoff agreed with Charif -- this "
        "remains diagnostic/advisory in v1, exactly as planned.",
    ),
    # Gate 1
    (
        "Gate 1 - Magnitude Bound",
        "Built, but narrower than originally planned: Script 1's own module docstring states "
        "'Gate 1 now ALWAYS uses medcouple (not double-MAD as a parallel option)' -- the "
        "double-MAD-vs-medcouple DECISION RULE described in the original Detailed Reference sheet "
        "was NOT implemented; medcouple is the only fence shape used in v1.",
        "Real Alpelisib/Breast run (reduced resamples: 300 vs. production default 2000): PIK3CA "
        "itself (Alpelisib's known target) scored Median_Score=0.000862 vs. Target_Bound=0.000901 "
        "-- just missed the magnitude gate. Since this was a reduced-resample sanity run, not "
        "production settings, the bound itself may be noisier than a full 2000-resample run would "
        "give.",
        "compute_medcouple_bound() (Hubert & Vandervieren 2008 adjusted-boxplot fence) for the "
        "point estimate; compute_empirical_floor() (sign-flip permutation) for the floor; "
        "cluster_bootstrap_stability_gate_bca() for the stability check, upgraded from "
        "plain-percentile to BCa via scipy.stats.bootstrap(method='BCa') as explicitly requested "
        "this session.",
        "Unchanged from the original plan: separates 'real effect' from 'precisely-measured "
        "near-zero effect', which raw FDR-significance alone cannot do.",
        "Medcouple itself is unchanged, peer-reviewed (Brys, Hubert & Struyf 2004; Hubert & "
        "Vandervieren 2008). The BCa upgrade to the stability sub-check is also standard (Efron "
        "1987). The one thing that changed vs. the original plan is a SCOPE reduction (one fence "
        "shape, not a data-driven choice between two) -- legitimate, just not what Row 3 of "
        "Detailed Reference originally described.",
    ),
    # Gate 2
    (
        "Gate 2 - Significance (Wilcoxon + BH-FDR)",
        "Built unchanged. Same Wilcoxon signed-rank + Benjamini-Hochberg FDR logic ported directly "
        "from the V2/V3 lineage, with no changes to the test itself.",
        "Confirmed working on real Alpelisib/Breast data as part of the full Gates 0-4 run: 4,264 "
        "total entity rows carried a Gate 2 result feeding into the final Call.",
        "Unchanged from the original plan's description: per-entity Wilcoxon on that entity's own "
        "cell-line scores (within-entity), then BH-FDR across every entity in the run "
        "(between-entity).",
        "Unchanged -- textbook multiple-comparisons correction, still the most established gate in "
        "the pipeline.",
        "Unchanged assessment: standard, well-established statistics (Wilcoxon 1945; "
        "Benjamini-Hochberg 1995).",
    ),
    # EB
    (
        "Empirical Bayes (EB) Moderated t-test",
        "NOT built in v1. No limma-style empirical Bayes variance-shrinkage code exists anywhere "
        "in calibration_pipeline/.",
        "N/A -- not implemented, so no real-data example exists for this build.",
        "N/A.",
        "Its value (stabilizing small-n per-entity variance estimates, n=13-15) is unchanged from "
        "the original plan, but it was never built as part of Scripts 1-5.",
        "Already correctly scoped in the original plan as 'SECONDARY CROSS-CHECK ONLY', so its "
        "absence does not block v1 -- it remains an open v2 item if cross-method agreement "
        "checking against medcouple/Wilcoxon is wanted.",
    ),
    # Gate 3
    (
        "Gate 3 - Stability (Bootstrap CI)",
        "Built. Plain-percentile bootstrap (bootstrap_median_ci) stays the PRIMARY method driving "
        "the Call, exactly as decided ('Gate 3's per-entity bootstrap stays plain percentile (not "
        "upgraded)' -- Script 1's own docstring). A new BCa variant (bootstrap_median_ci_bca) was "
        "added as a PARALLEL, comparison-only column per this session's explicit request -- it "
        "does not replace or override the percentile result.",
        "Verified via synthetic-data unit test this session: bootstrap_median_ci_bca() produced a "
        "sane CI, e.g. (0.0362, 0.0569), on normal synthetic data -- confirms the BCa machinery "
        "itself works, independent of the real Alpelisib run.",
        "Writes Boot_CI_Low_BCa / Boot_CI_High_BCa / CI_Excludes_Zero_BCa alongside the original "
        "Boot_CI_Low / Boot_CI_High / CI_Excludes_Zero columns, so both can be read side-by-side "
        "per entity without one silently overriding the other.",
        "Unchanged from the original plan: resampling checks whether a result is stable across "
        "plausible alternate cell-line samples, not an artifact of exactly which cell lines were "
        "available.",
        "Unchanged assessment, with the original plan's own caveat honored: BCa is standard (Efron "
        "1987) but its jackknife-based acceleration term is less stable at n=13-15, which is "
        "exactly why it was added as a comparison column, not a silent replacement.",
    ),
    # Gate 4
    (
        "Gate 4 - Train/Test Provenance",
        "Built, and deliberately REFRAMED from the original plan: renamed "
        "gate4_cross_cohort_provenance(), and its Call_Train_Provenance_Only is now explicitly "
        "diagnostic-only -- it NEVER blocks the test cohort's own Call. This is a real change vs. "
        "the original V2/V3 design (and vs. this sheet's own original Row 7), which treated "
        "train/test agreement as part of the hit-calling logic.",
        "Confirmed on the real Alpelisib/Breast run: Gate 4 provenance was populated for 3,942 of "
        "4,264 total entity rows, with Provenance_Status values including 'train_only_optimism_"
        "flag', 'test_only_not_seen_in_train', and 'both_confirmed_magnitude_shift'.",
        "gdsc0_true_test is now the SOLE pass/fail cohort (CI-excludes-zero + FDR-significant + "
        "above Gate 1's bound, computed on the test cohort alone). ctrpv2 is calibrated and "
        "reported purely for provenance/optimism-bias comparison, attached as a diagnostic column, "
        "never gating the Call.",
        "Still catches the same failure mode as originally planned (effects that look real only on "
        "training data), just without letting a train/test disagreement veto an otherwise-valid "
        "test-cohort result.",
        "Unchanged assessment: train/test separation to detect overfitting is a foundational ML "
        "validation principle. The scoping change (diagnostic, not blocking) was an explicit "
        "design decision this session, not an accident.",
    ),
    # Empirical Floor
    (
        "Empirical Floor",
        "Built. Ported from PIGE_Threshold_Calibration_EmpiricalFloor.py specifically (not from "
        "V3.py's version) -- so the 'one confirmed unpacking bug in the V3.py implementation' "
        "flagged in the original plan's Row 8 does not apply to this build, since that buggy code "
        "path was never used as the source.",
        "Always symmetric in this build (asymmetry_ratio=None) -- per EmpiricalFloor.py's own "
        "documented finding that no checked (drug, perturbation, cohort) combination's Target/"
        "Shield asymmetry split survived multiple-comparison correction. This was carried over "
        "unchanged, not re-derived this session.",
        "Sign-flip permutation null, pooled across all entities in a (drug, perturbation type, "
        "cohort) run, 95th percentile taken as the shared floor S -- unchanged from the original "
        "plan's description.",
        "Unchanged: prevents a flat, one-size-fits-all constant from being wrong by orders of "
        "magnitude across different perturbation types (confirmed up to ~250x off for "
        "Double_Pathway in the original investigation).",
        "Unchanged assessment: sign-flip permutation is well-established; this specific pooled-null "
        "application remains a sound, bespoke extension. Status in this build: ported from the "
        "already-correct source file, not the buggy one -- no outstanding fix needed here.",
    ),
    # Gate 5 / Clinical Magnitude
    (
        "Gate 5 - Clinical Magnitude",
        "Built as part of calibration_pipeline/gene_spearman_clinical_magnitude.py (Script 2). "
        "Scoped to Single_Gene entities ONLY (needs exactly one HugoSymbol to look up mutation/"
        "expression status against) -- Single_Pathway/Double_Gene/Double_Pathway rows get "
        "Clinical_Magnitude_Applicable=False with an explanatory note, never a silently-"
        "approximated number.",
        "Confirmed on real Alpelisib/Breast data: of 380 total survivor rows from Script 1 (Call "
        "!= 'None'), 225 were Single_Gene and eligible. Mutation_Gap came back None/NaN for ALL "
        "225 in this specific 25-cell-line test cohort (0 of 225 had >=8 mutant cell lines for "
        "their own gene) -- confirmed this is correct, honest 'insufficient data' behavior for a "
        "small cohort, not a bug, since most top-Target genes here (INSR, GSK3B, CASP7, EFNA1, "
        "etc.) are not commonly-mutated oncogenes.",
        "compute_mutation_conditioned_gap(), compute_gap_bootstrap_ci(), "
        "compute_expression_conditioned_correlation(), clinical_magnitude_ratio() all ported "
        "unchanged in logic from PIGE_Threshold_Calibration_ClinicalMagnitude.py. A new "
        "load_mutation_status_batch() replaces the original per-gene mutation scan with one that "
        "scans the mutation file ONCE per drug for all needed genes simultaneously (efficiency "
        "change only, not a logic change).",
        "Unchanged: statistical significance alone says nothing about whether an effect is large "
        "enough to be clinically meaningful.",
        "Unchanged assessment: the underlying principle is standard clinical-statistics practice; "
        "the specific Clinical_Magnitude_Ratio formula and cutoff remain bespoke/unvalidated, "
        "exactly as the original plan stated.",
    ),
    # Gene-Level Spearman
    (
        "Gene-Level Spearman (diagnostic)",
        "Built in Script 2, BROADER than originally planned: applied to ALL FOUR perturbation "
        "types for every surviving entity (not just a hand-picked top-3 genes), using the exact "
        "production formula confirmed via grep of src/model_interpretability/"
        "model_pathway_and_gene_interpretability.py (lines 538-541). Still uncorrected/diagnostic-"
        "only, matching the original plan's status -- a min_n_per_entity=8 gate was added before "
        "trusting any single result, which the production code itself does not apply.",
        "Confirmed on real Alpelisib/Breast data: computed for all 380 survivors, including all "
        "48/48 Double_Pathway rows (confirming the broadened 'all perturbation types' scope "
        "actually works, not just Single_Gene).",
        "spearmanr(scores, actual_aac) per entity, after dropping rows with missing actual_aac -- "
        "identical to the production inference-time formula, just applied more broadly (every "
        "survivor, not a hand-picked subset) and with a minimum-N gate added.",
        "Unchanged: shows directly that 'biologically known/relevant' and 'correlates with "
        "response in this specific population' are different claims that can disagree -- useful "
        "precisely because it can contradict other checks.",
        "Unchanged assessment: Spearman itself is completely standard; its use here remains "
        "informal/diagnostic (no FDR correction), not a formal gate -- same conclusion as "
        "originally planned, now on a wider entity set.",
    ),
    # DepMap CRISPR
    (
        "DepMap CRISPR Correlation",
        "Built as calibration_pipeline/depmap_crispr_correlation.py (Script 4), ported unchanged "
        "from the already-working PIGE_DepMap_CRISPR_Validation.py. The one real change: scoped to "
        "Script 1's Single_Gene Target/Shield SURVIVORS only, not every gene in the raw_scores "
        "file, per the project's established 'scope to survivors' convention.",
        "Confirmed end-to-end on real Alpelisib/Breast data: 225/225 survivor genes matched both "
        "the raw_scores file and the DepMap CRISPR panel's columns. Only 16 cell lines matched "
        "between this 25-cell-line Alpelisib cohort and the 1,361-cell-line DepMap CRISPR panel. "
        "10 genes flagged common-essential (restricted to the Breast lineage's 58-cell-line "
        "reference panel); 0 significant at q<=0.05 in this run.",
        "Unchanged core logic: Spearman between each gene's virtual knockout score and its real "
        "DepMap Chronos score, across matched cell lines, with BH-FDR across genes. "
        "Common-essential flagging still uses the FULL (or lineage-restricted) DepMap reference "
        "panel, not just the small survivor cohort, exactly as originally designed.",
        "Unchanged: this is genuine external, independent experimental validation -- real CRISPR "
        "knockouts, not another reprocessing of this project's own model output.",
        "Unchanged assessment: DepMap's CRISPR data is a large, peer-reviewed public resource; "
        "Spearman+FDR is standard. Still single-gene only -- no pair-level equivalent exists in "
        "this build either.",
    ),
    # CIViC/DGIdb
    (
        "CIViC / DGIdb Lookup",
        "Built as part of calibration_pipeline/clinical_evidence_lookup.py (Script 3), adapting "
        "the already-complete, already-working PIGE_CIViC_DGIdb_Lookup.py. Re-scoped to Script 1's "
        "Single_Gene survivors (Call in Target/Shield) via --calibration_results, rather than every "
        "gene column in a raw_scores file.",
        "Confirmed end-to-end on a real 10-gene subset of the Alpelisib/Breast survivors: CIViC's "
        "cached nightly TSV export was reused correctly; DGIdb's live GraphQL query returned 64 "
        "real interactions across those 10 genes, with 4/10 genes showing >=1 hit (e.g. ADGRG1 -> "
        "3 drugs including Osimertinib/Lapatinib; APP -> 51 distinct drugs).",
        "Unchanged from the original, already-working script: CIViC via cached nightly TSV bulk "
        "exports joined locally (no live API calls); DGIdb via live GraphQL, batched 25 genes per "
        "call. Both sources' per-gene summarization logic (best evidence level, drug-specific hit "
        "flag) ported unchanged.",
        "Unchanged: independent, already-published corroboration that doesn't depend on this "
        "project's own model or data at all.",
        "Unchanged assessment: both are real, actively maintained, widely-used public databases. "
        "Still single-gene only.",
    ),
    # SynLethDB
    (
        "SynLethDB Pair Lookup",
        "NOT built in v1. No SynLethDB integration code exists anywhere in calibration_pipeline/ "
        "or elsewhere in the repo.",
        "N/A -- not implemented.",
        "N/A.",
        "Unchanged, and now confirmed more concretely: with Scripts 3 and 4 both built and "
        "verified single-gene-only (DepMap CRISPR, CIViC, DGIdb, and the OncoKB integration below "
        "all key on one HugoSymbol), there is currently NO external corroboration source anywhere "
        "in this pipeline for a Double_Gene/Double_Pathway SL_candidate pair as a PAIR -- this gap "
        "is real and unfilled, not just theoretical.",
        "Unchanged assessment from the original plan: real, peer-reviewed database, legitimate in "
        "principle, with the same coverage caveat (a 'not found' pair most likely means 'never "
        "tested', not 'checked and found false'). This remains the single clearest, most concrete "
        "v2 priority.",
    ),
    # Omics Presence/Expression Lookup
    (
        "Omics Presence/Expression Lookup",
        "Partially covered, not built as its own standalone tool. The underlying machinery (real "
        "mutation-presence scan, real expression-column lookup) exists inside Script 2's Clinical "
        "Magnitude logic (load_mutation_status_batch, find_expression_column, "
        "compute_expression_conditioned_correlation) and IS exercised on real data every time "
        "Script 2 runs -- but there is no separate, reusable 'pull this one cell line's raw CN/"
        "expression/mutation value and show it next to a flagged quality concern' diagnostic "
        "matching the original plan's specific ACH-000668 use case.",
        "The original plan's own example (ACH-000668's EGFR expression overriding a quality-"
        "weighting flag) was a one-off manual investigation, not re-run or re-verified as part of "
        "this build.",
        "Script 2 reads OmicsSomaticMutations.csv and the expression TPM file directly, per gene, "
        "already -- but only in service of the Clinical Magnitude ratio, not as a general-purpose "
        "per-cell-line lookup tool.",
        "Unchanged: this check can overturn a conclusion drawn from a different check (e.g. a "
        "quality-weighting flag), which is exactly why the original plan wanted it kept manual/"
        "case-by-case rather than automated.",
        "Unchanged assessment: not a statistical method, a direct data lookup, as legitimate as "
        "the underlying DepMap data. Reusable-tool version remains unbuilt.",
    ),
    # Per-Cell-Line Quality Weighting
    (
        "Per-Cell-Line Quality Weighting",
        "Confirmed still excluded, exactly as the original plan already decided -- no new work "
        "done on this in this session, no change in status.",
        "Unchanged from the original plan's own empirical test (EGFR/Afatinib: excluding the "
        "single worst-predicted cell line by residual made the correlation WORSE, not better, "
        "directly contradicting the hypothesis).",
        "N/A -- not implemented, by design.",
        "Unchanged: this is exactly why it stays excluded, not a gap to fill in v2.",
        "Unchanged assessment: bespoke, unpublished formula, tested directly and found unreliable. "
        "Correctly excluded on real evidence.",
    ),
    # OncoKB
    (
        "OncoKB Patient Cross-Reference",
        "Built in calibration_pipeline/clinical_evidence_lookup.py (Script 3), but at a DIFFERENT "
        "SCOPE than originally planned -- this is the most important discrepancy in this whole "
        "sheet. What was built is a GENE/COHORT-level annotation lookup: for each Single_Gene "
        "survivor, it queries OncoKB once at the gene level plus once per distinct REAL, OBSERVED "
        "hotspot mutation found in THIS DRUG'S OWN COHORT (via OmicsSomaticMutations.csv's "
        "ProteinChange/Hotspot columns) -- it does NOT cross-reference one specific real patient's "
        "own tumor profile, which is what the original plan's Row 16 described ('cross-references "
        "it against one real patient's actual mutations'). No patient-level input exists anywhere "
        "in this pipeline.",
        "The original plan's Row 16 listed three endpoints (/annotate/oncokb, /annotate/oncokb-"
        "cnv, /annotate/oncokb-fusion) that were NOT independently confirmed and do not match "
        "reality. This session fetched OncoKB's live Swagger/OpenAPI spec directly "
        "(https://www.oncokb.org/api/v1/v2/api-docs?group=Public%20APIs, v1.7.0) and confirmed the "
        "real endpoint is GET /annotate/mutations/byProteinChange (params hugoSymbol, alteration, "
        "optional tumorType) -- only THIS endpoint was built; no CNV or fusion endpoint was "
        "confirmed or implemented. Parsing logic was verified against a synthetic mock matching "
        "this real confirmed schema (oncogenic='Oncogenic', highestSensitiveLevel='LEVEL_1', "
        "treatments[].drugs[].drugName='Alpelisib' all parsed and summarized correctly). The real, "
        "observed-hotspot-mutation lookup was also verified on real Alpelisib/Breast cohort data: "
        "PIK3CA correctly returned its known clinical hotspots (C420R, D350N, E542K, H1047L, "
        "H1047R); TP53 returned its classic hotspots (R175H, R248Q, R248W, etc.); a non-driver "
        "gene (ABCA7) correctly returned zero hotspots.",
        "GET https://www.oncokb.org/api/v1/annotate/mutations/byProteinChange, Bearer-token auth "
        "(header convention, not itself in the Swagger spec, but the standard documented "
        "convention used by every third-party OncoKB client). NOT YET LIVE-TESTED against a real "
        "HTTP call: the user has an OncoKB API key but had not yet provided it to this session as "
        "of this build -- Script 3's --oncokb_api_token / ONCOKB_API_TOKEN path is implemented and "
        "unit-tested against a synthetic mock only, and cleanly SKIPS (with a clear message, not a "
        "silent failure) when no token is present, which is exactly what happened in every real "
        "run performed this session.",
        "Still the step intended to turn a cohort-level Target/Shield/SL list into something with "
        "an independent oncogenicity/actionability-level annotation -- but in this build that "
        "annotation is COHORT-level (does this drug's own trial/training cohort carry a known "
        "oncogenic hotspot in this gene), not a specific individual patient's own tumor. Anyone "
        "using this output in a patient-facing context MUST NOT read it as patient-level "
        "confirmation -- that specific capability does not exist in v1.",
        "OncoKB itself is real, actively used, FDA-recognized. The ENDPOINT NAMES in the original "
        "plan were unconfirmed and are now known to be wrong; the endpoint and schema actually "
        "built were independently verified against OncoKB's own live API spec this session. "
        "Scope is narrower than planned (gene/cohort, not patient; SNV only, not CNV/fusion) and "
        "unverified end-to-end against a live key.",
    ),
]

STATUS_FILL = {
    "Built": PatternFill(start_color="00D9EAD3", end_color="00D9EAD3", fill_type="solid"),       # light green
    "Not built": PatternFill(start_color="00F4CCCC", end_color="00F4CCCC", fill_type="solid"),   # light red
    "Partial": PatternFill(start_color="00FFF2CC", end_color="00FFF2CC", fill_type="solid"),     # light yellow
}


def classify(first_col_text: str) -> str:
    return first_col_text  # unused placeholder, classification done inline below


wb = openpyxl.load_workbook(SRC)
ref = wb["Detailed Reference"]
sheet_name = "V1 Build Status (Detailed)"
if sheet_name in wb.sheetnames:
    del wb[sheet_name]
ws = wb.create_sheet(sheet_name)

HEADER_FONT = Font(name="Arial", size=11, bold=True, color="00FFFFFF")
HEADER_FILL = PatternFill(start_color="001F4E78", end_color="001F4E78", fill_type="solid")
HEADER_ALIGN = Alignment(horizontal="center", vertical="center", wrap_text=True)
BODY_FONT = Font(name="Arial", size=10, bold=False)
BODY_FONT_BOLD = Font(name="Arial", size=10, bold=True)
BODY_ALIGN = Alignment(horizontal="left", vertical="top", wrap_text=True)
THIN = Side(style="thin")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

for col_idx, header_text in enumerate(HEADER, start=1):
    cell = ws.cell(row=1, column=col_idx, value=header_text)
    cell.font = HEADER_FONT
    cell.fill = HEADER_FILL
    cell.alignment = HEADER_ALIGN
    cell.border = BORDER
ws.row_dimensions[1].height = 30

for r, row_data in enumerate(ROWS, start=2):
    for c, value in enumerate(row_data, start=1):
        cell = ws.cell(row=r, column=c, value=value)
        cell.font = BODY_FONT_BOLD if c == 1 else BODY_FONT
        cell.alignment = BODY_ALIGN
        cell.border = BORDER
    max_len = max(len(str(v)) for v in row_data)
    ws.row_dimensions[r].height = min(600, max(60, max_len * 0.62))

col_widths = {"A": 26.0, "B": 55.0, "C": 50.0, "D": 55.0, "E": 50.0, "F": 55.0}
for col, width in col_widths.items():
    ws.column_dimensions[col].width = width

ws.freeze_panes = "A2"

wb.save(SRC)
print(f"Sheet '{sheet_name}' written with {len(ROWS)} data rows + 1 header row.")
print("Sheets now:", wb.sheetnames)
