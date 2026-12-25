# PIGE Knockout Fix & Breast Threshold-Calibration — VM Handoff

**Purpose of this document:** this is a handoff for a Claude agent picking up this work on a VM with no memory of the originating conversation. It covers what was found, what was fixed, what was deliberately left alone, what's verified vs. assumed, and the exact immediate next step. Read it fully before touching anything. Sections marked **[LATEST]** reflect the most recent decisions in the conversation this was generated from — if anything elsewhere in this doc conflicts with a [LATEST] section, the [LATEST] section wins.

---

## 0. Standing rules — read this before doing anything

These were established explicitly by the user and must be honored without exception:

- **Never edit any file under `src/`, or any other original repository file, without asking first and getting explicit approval.** The user wants `src/` to remain byte-for-byte identical to the original repo at all times.
- **All fixes/experiments go into copies**, using the user's own naming convention: append `_2` to the filename (e.g. `model_pathway_and_gene_interpretability_2.py`). Even edits to a `_2` copy should be proposed and confirmed before applying, not applied silently.
- **The user wants to be told the truth, not reassured.** Do not volunteer unfounded recommendations or reflexively validate a choice. Give direct, grounded judgment calls when asked, flag real caveats honestly even when they complicate a "yes," and say so plainly when something is uncertain or unverified rather than glossing over it.
- **This feeds patient-facing clinical drug recommendations.** The bar for statistical/biological correctness is maximal, and claims must be verified against actual code — never assumed from documentation, variable names, or what "should" be true.
- Before any destructive git operation, run `git status` first. Never use `git add -A`/`git add .` blindly — review what's staged.

A process mistake happened once earlier in this work: an original `src/` file was edited directly without asking. It was caught and reverted via `git checkout --`, confirmed clean via `git diff`. Do not repeat this.

---

## 1. What PIGE is, briefly

PIGE (Pathway-Informed Graph Explanation) predicts anti-cancer drug response from multi-omics data + drug structure, using a pathway-interaction graph built from GO + OmniPath. A trained model (DPRM/SCM) is interpreted via **virtual knockout** — a structural-causal-model do-operator that "silences" a pathway or gene (or a pair of them) and measures the effect on predicted drug response. Four knockout modes exist: `pathway`, `gene`, `double_pathway`, `double_gene` (the "double" variants test pairwise/synthetic-lethal-style interactions).

Entry point for knockout: `src/model_interpretability/model_pathway_and_gene_interpretability.py` (`main`), driven by a YAML config, normally invoked via `run_step2_knockout.py <drugs> <config_filename>`.

Repo: this local checkout's `origin` remote is the **original upstream** repo, `https://github.com/charifbahloul/PIGE.git` (author: Charif Bahloul). The user's own deployment fork, used on VMs, is `Shatakshi-4basecare/4bc_PIGE` on GitHub.

---

## 2. Two bugs found in the original code — verified via git blame, both from the same original commit (`217d30d`, Charif Bahloul, 2026-01-07)

### Bug #1 — single-KO file reuse staleness (NOT fixed, left as-is — see §2.1 for why that's OK)

Location: `src/model_interpretability/model_pathway_and_gene_interpretability.py`, inside `process_drug_for_knockout`, around line 281:
```python
if not summary_path.exists() or not raw_scores_path.exists():
```
This check only verifies a single-KO results file *exists* at the expected path — it never checks whether that existing file was computed over the same `cell_lines_to_process` selection the *current* run needs. If an old file sits at that exact path from an earlier run with a different cell-line selection, it gets silently reused, and double-KO modes build on stale/mismatched single-KO data with no warning.

**#2.1 — Why this is being left unfixed:** the user's workflow uses a dedicated, never-reused `output_dir` per batch (a new config copy per batch, never editing an existing one in place). Under that discipline, this bug's precondition — a pre-existing file at the exact same path, computed under a *different* cell-line selection — can never occur. **The one thing that would reintroduce the risk: reusing the same `output_dir` for a later run with a *changed* `cell_lines_to_process`.** The user has confirmed they will not be adding cell lines to an existing batch's output directory, so this is accepted as a non-issue in practice, not fixed in code. If that workflow assumption ever changes, this needs revisiting.

### Bug #2 — `is_gene_knockout` loop-leak (FIXED, in the `_2.py` copy only)

This is the one that was actually fixed. Full mechanism:

- Line 199 (correct, computed once before the per-dataset loop): `is_gene_knockout = 'gene' in knockout_mode` — substring match.
- Line 741 in the **original** file (buggy, re-executed on every iteration of the per-dataset loop body): `is_gene_knockout = config.get('knockout_target') == 'gene'` — **exact-match**, not substring.

For `knockout_target = 'double_gene'`: line 199 correctly evaluates `True`. The buggy line 741 evaluates `False`, because `'double_gene' != 'gene'` exactly.

Since `is_gene_knockout` is a plain local variable with no reset between loop iterations, and `datasets_to_process: ["gdsc0_true_test", "ctrpv2"]` processes both datasets inside **one call** to `process_drug_for_knockout`, the wrong `False` set near the end of the `gdsc0_true_test` iteration (after its own CSV output is already correctly saved) silently persists into the start of the `ctrpv2` iteration. This corrupts, for `ctrpv2` only: the single-KO file lookup (loads `SinglePathwayKO` instead of `SingleGeneKO`), the entity pairing (builds pathway pairs instead of gene pairs), and labeling — while still saving to the correctly-named `DoubleGeneKO` output folder (folder naming is driven by a separate, unaffected lookup using the literal `config['knockout_target']` string).

**Scope confirmed empirically (actual output files were diffed, not just reasoned about):** `DoubleGeneKO/ctrpv2/raw_scores` contained pathway-pair rows (e.g. `BMP signaling pathway → activin receptor signaling pathway`) nearly identical to `DoublePathwayKO/ctrpv2`'s legitimate data. `DoubleGeneKO/gdsc0_true_test` was correctly gene-paired. Only `double_gene` mode is affected, and only for datasets processed after the first one in `datasets_to_process` — `gene`, `pathway`, and `double_pathway` are unaffected in every configuration checked (verified by code tracing for all three, and by direct file-diffing for `double_pathway` specifically).

**The fix applied** (in `model_pathway_and_gene_interpretability_2.py` only, line 745 in that file — line numbers differ by +4 there because the user independently added 2 debug print statements earlier in the file):
```python
# before (buggy, original, still present in src/model_interpretability/model_pathway_and_gene_interpretability.py):
is_gene_knockout = config.get('knockout_target') == 'gene'

# after (fixed, in the _2.py copy only):
is_gene_knockout = 'gene' in config.get('knockout_target', 'pathway')
```
This makes the buggy line logically identical to line 199, so it can never disagree with it again, for any mode, in any iteration. This was the user's deliberately chosen fix (over simply deleting the redundant reassignment line).

---

## 3. New files created this session (none of these touch the original `src/` files)

All three live in `train_test_knockout_run/` locally (a staging/review folder) — but **must be placed at the VM's project root** (sibling to `src/`, `data/`, `notebooks/`), not nested in a subfolder, because they resolve `PROJECT_ROOT = Path(__file__).resolve().parent` and expect the rest of the repo as siblings. Exception: `model_pathway_and_gene_interpretability_2.py` belongs in `src/model_interpretability/`, same relative location as the original.

- **`src/model_interpretability/model_pathway_and_gene_interpretability_2.py`** — copy of the original, with only the one-line fix above applied, plus two pre-existing user-added debug print statements (harmless, print `is_gene_knockout`/`dataset_name`/sample data at two points).
- **`run_step2_knockout_2.py`** — exact copy of the original `run_step2_knockout.py`, with only the import line changed to pull from the `_2` module:
  ```python
  from src.model_interpretability.model_pathway_and_gene_interpretability_2 import load_config, main as run_knockout_analysis
  ```
- **`run_pipeline_2.sh`** — copy of the original `run_pipeline.sh` (which trains → knockout → graphs per drug batch), with exactly 3 changes:
  1. Step2 calls `run_step2_knockout_2.py` instead of `run_step2_knockout.py` (so the fix actually applies — relevant for any run with 2+ `datasets_to_process`).
  2. A knockout config filename is now a **required** first CLI argument (`./run_pipeline_2.sh <config>.yaml`) — not defaulted, not auto-generated, so you always explicitly choose the `output_dir` a run writes to (this was a deliberate design choice — see §4 "Option B" rationale).
  3. `run_and_profile()` gained an optional 5th argument, forwarded to the python call after the drug list, used only to pass the config filename through to step2 — step1 (`run_step1_train.py`) and step3 (`run_step3_graphs.py`) are called exactly as in the original, completely untouched.

**Important, verified fact:** the original `run_pipeline.sh` calls `run_step2_knockout.py` with *no* config argument, so it always defaults to `config_knockout.yaml` — which only has `datasets_to_process: ["gdsc0_true_test"]` (one dataset). **Bug #2 can never manifest through the original `run_pipeline.sh`**, regardless of which module it imports, because there's no second dataset for the corrupted flag to leak into. The fix only matters for configs with 2+ datasets — i.e., the breast train/test config below.

---

## 4. The two knockout configs — what's native to the repo vs. not, and why both exist

| | `config_knockout.yaml` | `config_knockout_train_test.yaml` |
|---|---|---|
| **In git?** | Yes — tracked, part of the original repo | **No** — confirmed via `git log --follow` (empty) and absent from `git ls-files`. This is a locally-created, never-committed file, built during this work, not part of Charif's repo. |
| **Cell-line selection** | `use_top_bottom_n_cell_lines: 20` → top 20 sensitive + bottom 20 resistant by AAC, pan-cancer (40 cells total) | `cell_lines_to_process:` explicit list of 92 breast-cancer ACH-IDs (every `ModelID` in `Model.csv` whose `OncotreePrimaryDisease` contains "breast") |
| **Datasets processed** | `["gdsc0_true_test"]` only | `["gdsc0_true_test", "ctrpv2"]` — both the held-out test cohort and the training cohort |
| **`output_dir`** | `.../quickstart/interpretability` | `.../interpretability_breast_train_test` (note: the actual data on disk sits at `data/output_data/interpretability_breast_train_test`, **without** a `quickstart/` prefix — the config file's stated path currently says `.../quickstart/interpretability_breast_train_test`. This is an unresolved discrepancy; since the config has no git history, it's not possible to recover whether the config was edited after the data was generated, or whether a slightly different version produced the existing data. Flag this if paths don't line up when running.) |

**`cell_lines_to_process` as a mechanism is 100% original/native to the repo** — confirmed via `git blame`: the entire selection logic, including a related `use_all_selected_cell_lines_with_zero_aac` flag, was authored by Charif Bahloul in the same original commit (`217d30d`, 2026-01-07). Using it to scope an entire cohort by cancer type is a legitimate, intentional use of a feature the code already supports — just not something the repo's own tutorial/default config demonstrates.

**Why `config_knockout_train_test.yaml` restricts to breast specifically, with the *full* 92-cell cohort (not top/bottom-20), and runs *both* cohorts:** this config exists to feed a downstream, user-authored analysis — **threshold calibration** (`PIGE_Threshold_Calibration_V2/V3/V4.py`, `_EmpiricalBayes_V3.py` — none of these are part of Charif's repo; they're entirely the user's own work, built on top of PIGE's knockout output). That calibration needs:
1. **Cancer-type-specific scoping** — because perturbation effect-size scale likely differs across cancer types (different tissue-of-origin biology), pooling all cancer types would distort the significance thresholds for breast specifically.
2. **A properly sized, representative sample, not just extreme responders** — FDR correction (Benjamini-Hochberg) and bootstrap confidence intervals both need adequate N to be valid; the 40-cell extreme-responder sample from the default config would bias and underpower this.
3. **Both cohorts, matched by the same cancer-type filter** — to audit "optimism bias": whether apparent significant knockout effects are inflated on `ctrpv2` (training data) relative to `gdsc0_true_test` (truly held-out data).

**Two real caveats on this design, not independently resolved — flag to the user if they become relevant, don't just assume they're fine:**
- The 92 breast IDs get intersected separately against each dataset's own response file. `ctrpv2` and `gdsc0_true_test` are **not guaranteed to share the identical breast cell-line subset** — some residual population mismatch between the two cohorts being compared is possible and hasn't been quantified.
- The entire "optimism bias" premise depends on `gdsc0_true_test` genuinely excluding every cell line seen during `ctrpv2`-based training. This has **not been independently verified in code** — it's being trusted based on the dataset's name and a comment calling it "cell lines the model never trained on." If this guarantee doesn't actually hold, the audit's conclusions are undermined.

### Historical calibration runs — verified facts, not assumptions

Checked directly in the code and on disk:
- **`PIGE_Threshold_Calibration_V4.py`** hardcodes its default `--base_dir` as `data/output_data/interpretability_breast_train_test` (line ~431), `--drugs` defaults to `"Afatinib"`, `--cohorts` defaults to `"ctrpv2,gdsc0_true_test"`.
- **V3_demo and EmpiricalBayes_V3** output files are all named `Afatinib_Breast_*` (e.g. `Threshold_Calibration_V3_Breast.xlsx`), confirming `--cancer_type Breast`, Afatinib only.
- Confirmed by direct directory search: `data/output_data/interpretability` (what `config_knockout.yaml` actually produces) **has no `ctrpv2` subfolder anywhere** — so none of this calibration work could have come from the default config's output.
- **All calibration work so far has only ever been exercised on one drug: Afatinib.** It hasn't been stress-tested across multiple drugs yet.

---

## 5. [LATEST] Two separate, independent analysis tracks — do not conflate them

This was a point of real back-and-forth in the originating conversation and is worth being explicit about:

- **Track A — breast threshold calibration.** Uses `config_knockout_train_test.yaml` (breast-only, 92 cells, both cohorts), unchanged, as described above. Purpose: FDR-controlled significance thresholds + optimism-bias audit.
- **Track B — differential-importance analysis across cancer types, for 3-4 specific breast-relevant drugs.** Would use a **copy** of `config_knockout.yaml` (top/bottom-20, pan-cancer, no `cell_lines_to_process` — i.e., the config's *existing* settings already match what's needed, no redesign required) with only `output_dir` changed to avoid overwriting the existing quickstart demo output (`Erlotinib`/`Paclitaxel`/`Tamoxifen`/`Alpelisib` runs already live in `.../quickstart/interpretability`). Recommended drug candidates discussed (not yet finalized by the user): **Tamoxifen, Lapatinib, Alpelisib, Olaparib** — each FDA-approved specifically for breast cancer, each a different mechanism/subtype (SERM, HER2, PI3K-mutant, BRCA-mutant).

**These are not alternatives to each other and `config_knockout_train_test.yaml` cannot substitute for Track B** — it would just give breast cells again, defeating Track B's purpose (pan-cancer coverage).

**[LATEST — current decision]: Track B is explicitly deferred. The user has chosen to proceed with Track A only on this VM migration for now.** Do not create the Track B config or start that analysis unless the user explicitly asks for it. The Track B config has **not** been created yet — if asked for later, it should be a plain copy of `config_knockout.yaml` with only `output_dir` changed (and `drugs_list.txt` updated) once the user finalizes which 3-4 drugs to use.

---

## 6. [LATEST] Immediate next step — VM setup, Track A only

**Context confirmed:** this is a genuinely fresh VM (no prior VM to pull data/checkpoints from). Git/SSH auth to the user's fork is already set up on the VM. Checked and confirmed: **all raw input data needed (DepMap omics CSVs, GO/OmniPath pathway-setup files, all per-drug CTRPv2/GDSC0/GDSC2 response CSVs, drug SMILES/embeddings) is fully committed in the fork's git history** — verified actual blob sizes (tens of MB, not LFS pointers). So `git clone` alone brings everything needed; **no manual DepMap/data download or transfer from the user's desktop is required or wanted** (the user explicitly prefers everything to build from scratch on the VM). What is *not* in git and will be built fresh on first run: `data/intermediate_data/` (pathway graph pickle, processed omics pickle) and `data/output_data/quickstart/` (trained checkpoints) — this is expected and desired.

The only things that must be manually transferred are the 4 new files from §3/§4 above, since they're new work product that doesn't exist anywhere except the user's local machine (not data, not derivable — they encode a specific code fix).

### Exact steps

```bash
# 1. Clone the fork (brings all input data automatically)
git clone git@github.com:Shatakshi-4basecare/4bc_PIGE.git
cd 4bc_PIGE
ls data/input_data/          # sanity check: DepMap CSVs and pathway_interaction_input/ should be present

# 2. Build the environment
mamba create -n pige_atlas python=3.10
conda activate pige_atlas
mamba install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
pip install pandas numpy scipy scikit-learn matplotlib seaborn tqdm optuna networkx pyyaml rdkit
pip install sympy==1.13.1        # fixes a torch/sympy version conflict pip will flag
pip install torch_geometric
TORCH_VER=$(python -c "import torch; print(torch.__version__.split('+')[0])")
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-${TORCH_VER}+cu121.html
pip install pyvis goatools ptitprince omnipath
python -c "import torch; print('CUDA Available:', torch.cuda.is_available())"

# 3. The 4 new files arrive via scp from the user's Windows machine (not generated on the VM):
#    - src/model_interpretability/model_pathway_and_gene_interpretability_2.py
#    - run_step2_knockout_2.py          (project root, NOT train_test_knockout_run/)
#    - run_pipeline_2.sh                (project root)
#    - notebooks/configs/config_knockout_train_test.yaml
chmod +x run_pipeline_2.sh

# 4. Commit and push from the VM
git add src/model_interpretability/model_pathway_and_gene_interpretability_2.py run_step2_knockout_2.py run_pipeline_2.sh notebooks/configs/config_knockout_train_test.yaml
git status   # confirm ONLY these 4 files are staged before committing
git commit -m "Add is_gene_knockout fix (_2 copy), run_pipeline_2.sh, and breast train/test knockout config"
git push origin main

# 5. Run — full pipeline from scratch (train, then fixed knockout on both cohorts, then graphs)
tmux
conda activate pige_atlas
echo "Afatinib" > drugs_list.txt
./run_pipeline_2.sh config_knockout_train_test.yaml

# 6. Verify the fix actually worked
ls data/output_data/quickstart/interpretability_breast_train_test/DoubleGeneKO/ctrpv2/raw_scores/
# open the Afatinib raw_scores CSV: confirm real gene-pair rows (e.g. "GENE1 <-> GENE2"),
# NOT pathway names (e.g. "BMP signaling pathway -> activin receptor signaling pathway").
# If it still shows pathway names, the fix did not take effect -- stop and investigate
# before assuming anything downstream is trustworthy.
```

Afatinib was chosen deliberately for this first run because a known, verified "before" (buggy) output for it already exists locally — it's the cleanest drug to use to confirm the fix behaves correctly on a fresh environment before trusting it for new drugs.

Note on path discrepancy from §4: if step 6's path doesn't exist, check whether output actually landed at `data/output_data/interpretability_breast_train_test` (no `quickstart/`) instead — this mismatch between the config's stated path and the historically-used real path was never fully resolved.

---

## 7. Explicitly deferred — do not start without the user asking again

- Track B (all-cancer-types, 3-4 breast drugs) — config not yet created, drug list not finalized.
- Fixing Bug #1 (single-KO staleness) in code — left as-is; see §2.1 for the exact condition that would require revisiting this.
- Verifying the `gdsc0_true_test` true-holdout guarantee in code (flagged in §4, never independently checked).
- Quantifying actual breast-cell-line overlap between `ctrpv2` and `gdsc0_true_test` (flagged in §4).
- Any work on the older calibration-script issues from earlier in this project (EmpiricalBayes_V3 formula bugs, V3 empirical-floor unpacking bug, V4 stability/cross-cohort gating refinements, BCa bootstrap, shrinkage/soft-blend, OncoKB/cBioPortal/PubMed integrations) — these predate this specific fix/migration effort and were not revisited here; do not assume they're relevant or resolved.
