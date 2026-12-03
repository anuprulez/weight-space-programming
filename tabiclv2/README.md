# TabICLv2 KV-cache programming

This research harness evaluates gradient-free edits to fitted TabICL classifier and regressor caches. It uses frozen checkpoints, creates independent context/validation/test splits, and compares the original cache with an edit selected solely by validation performance. Classification reports accuracy; regression reports RMSE, MAE and R². An edit that fails to improve validation is discarded. Test metrics can still decline: selection does not guarantee improvement.

## Local classification data

Both `run_experiment.py` and `agent.py` now use `data/classification/` by default
for `--task classification`. Files are tab-separated with headers and a `label`
target column:

- `train.tabular`: 162 samples, 57,736 gene features, five classes.
- `test.tabular`: 54 samples, held out as supplied.

The training file is split with stratification into 121 context rows and 41
validation rows (seed 42 by default). Only validation performance selects cache
edits; the supplied test rows are evaluated after selection. No test rows are
added to training or validation.

By default, the 500 genes with highest variance **on context rows only** are
retained to keep this very wide dataset manageable. The same columns and order
are applied to validation and test. No log transform is applied. Use
`--max-features 1000` to change this or `--max-features 0` to retain every feature
(which can be expensive). Reports record the source paths, target, original and
used feature counts, and selected genes. Comparing feature limits using the test
score would invalidate the holdout.

```bash
conda activate tabiclv2
python run_experiment.py --task classification \
  --checkpoint models/tabicl-classifier-v2-20260212.ckpt \
  --estimators 1 --output results/classification-data.json

# Requires endpoint/model configuration as described below.
python agent.py --task classification \
  --checkpoint models/tabicl-classifier-v2-20260212.ckpt \
  --estimators 1 --output results/agent-classification-data.json
```

Verified with one estimator, seed 42, CPU and the default 500-feature selection:
all eight tests passed and the full local-data experiment completed. Baseline and
validation-selected test accuracy were both 0.5926 (32/54). The report is saved in
`results/classification-data.json`; this is one exploratory run, not a robust
benchmark.

Use `--data-dir /path/to/classification` for another train/test directory, and
`--target column` for a different label column. Use `--builtin` to explicitly run
the breast-cancer demo instead. `--csv file.csv --target column` still accepts a
single CSV with a generated 60/20/20 split. Regression retains its existing
behavior; the added data directory is classification only.

## Choose what to run

Both scripts accept `--mode baseline|kvcache|both` (default: `both`):

| Mode | Cache-edit search | Held-out test evaluation |
|---|---|---|
| `baseline` | Skipped | Original model only |
| `kvcache` | Enabled | Validation-selected cache only |
| `both` | Enabled | Original and selected cache, with metric deltas |

KV-cache search always measures the original validation score to determine
whether a candidate improves it. If no candidate improves validation, the
selected cache remains unchanged. `kvcache` does not force an edit. Unrequested
test metrics and deltas are `null` in the JSON report; `mode` records the choice.

```bash
python run_experiment.py --task classification --mode baseline --checkpoint models/tabicl-classifier-v2-20260212.ckpt --estimators 1 --output results/baseline.json
python run_experiment.py --task classification --mode kvcache --checkpoint models/tabicl-classifier-v2-20260212.ckpt --estimators 1 --output results/kvcache.json
python run_experiment.py --task classification --mode both --checkpoint models/tabicl-classifier-v2-20260212.ckpt --estimators 1 --output results/comparison.json
```

Use the same mode options with `agent.py` for model-guided search. Its `baseline`
mode runs directly without model or API-key configuration and makes no endpoint
calls. Its other modes require the endpoint configuration described below.

## Why validation gains may not improve the test score

The latest saved four-estimator agent run (`results/agent-comparison.json`) checked
17 candidates. Its chosen late-layer ICL key edit improved validation accuracy
from 24/41 (58.54%) to 27/41 (65.85%), but test accuracy stayed at 31/54 (57.41%):
one test error was fixed and one previously correct prediction was harmed.
Increasing prompt emphasis alone does not resolve this generalization gap.

New classification agent sessions now expose aggregate **validation-only**
confusion matrices, per-class recall/error counts, and per-candidate counts of
baseline errors fixed and correct predictions harmed. These appear in `inspect`,
`status` and check feedback, so the agent can reason about class confusions instead
of receiving only accuracy. Per-row labels, predictions and feature rows are not
included in this feedback. The original strict validation-accuracy selection rule
is unchanged. The feedback cannot guarantee gains on unseen samples.

Do not repeatedly choose prompts, seeds, feature limits or edits by their score
on this supplied test file: it would become development data. Further claims of
general improvement need a separate untouched evaluation set or a prespecified
outer cross-validation evaluation. Use distinct report names for new sessions.

## Classification metrics and comparison plots

New classification runs save accuracy, macro/weighted precision, recall and F1,
macro one-vs-rest ROC-AUC, macro average precision, and per-class metrics. The
five-class dataset uses a separate one-vs-rest ROC and PR curve per class.
Average precision summarizes the PR curve; it is not trapezoidal PR area.
Macro averages give each class equal weight; weighted averages use test support.
Undefined precision/recall is recorded as zero. ROC-AUC and average precision
are `null` for a class without both positives and negatives in the test set;
macro AUC/AP is then also `null`.

For an existing environment, install the new plot dependency:

```bash
conda activate tabiclv2
python -m pip install matplotlib==3.10.3
```

Run a paired comparison and generate all plots in one command:

```bash
python run_experiment.py --task classification --mode both \
  --checkpoint models/tabicl-classifier-v2-20260212.ckpt --estimators 1 \
  --output results/classification-comparison.json \
  --plot-dir results/classification-plots
```

For **LLM-proposed cache edits**, use `agent.py` instead with the same arguments,
your configured endpoint, and a distinct output/plot directory. The supplied
`classification-comparison.json` and plots use the four predefined edits, not an
LLM. Candidate selection still uses validation accuracy only; the new test
metrics and plots are generated after selection and are not sent to the agent.

Regenerate plots without loading the model or calling an LLM:

```bash
python plot_comparison.py --report results/classification-comparison.json \
  --output-dir results/classification-plots
```

The plotter requires a **new `--mode both` classification report** containing
probabilities and cache diagnostics. Older reports must be rerun. Single-mode
runs still save their requested classification metrics; `--plot-dir` is reserved
for paired comparisons so both paths share exactly the same fitted context,
features and test rows.

Each figure is exported as PNG and SVG:

- `metrics`: baseline and selected-cache scores side by side.
- `confusion_matrices`: counts and row-normalized percentages, showing which
  classes are confused.
- `roc` and `precision_recall`: paired curves for each class, with AUC/AP and
  reference lines.
- `prediction_changes`: samples fixed or harmed by the edit, plus changes in
  probability assigned to the true class.
- `cache_changes`: heatmap by normalization group, cache component, key/value
  and layer. Values are the measured relative L2 tensor changes in percent;
  zero means unchanged, gray means no tensor at that layer. The CSV also records
  changed element counts, shapes and maximum absolute changes.

`metrics.csv`, `per_class_metrics.csv` and `cache_changes.csv` support downstream
analysis. Reports save per-sample test labels, predictions and probabilities
locally for plotting, but no raw feature rows or full cache tensors. The edits
change dataset-specific fitted KV caches; pretrained model weights remain frozen.
A cache heatmap locates changes, but does not establish feature or causal
importance.

The verified one-estimator, seed-42 comparison on 54 test rows produced:

| Metric | Baseline | Selected cache |
|---|---:|---:|
| Accuracy | 0.5926 | 0.5926 |
| Macro precision | 0.6356 | 0.6343 |
| Macro recall | 0.5800 | 0.5800 |
| Macro F1 | 0.5910 | 0.5846 |
| Macro OvR ROC-AUC | 0.8129 | 0.8148 |
| Macro average precision | 0.6225 | 0.6083 |

The selected edit scaled centered ICL values by 0.8. Measured changes occur in
all 12 ICL value layers; keys and column caches are unchanged. This is a single
exploratory comparison and does not establish a general improvement.

## Background and scope

[Weight-space programming](https://rikiyat.github.io/blog/weight-space-programming/) describes LLMs reasoning about and directly editing network parameters. [Weights & Caches](https://arxiv.org/pdf/2611.20174) uses GPT-6 Astra to create reusable, gradient-free TabPFN cache programs, including slope reversal and sine-to-square transformations, evaluated on unseen synthetic datasets. Those are steering tasks, not evidence that edits improve TabICL accuracy. Its methods and numerical results do not transfer automatically. TabICL caches contain separate column-embedding and in-context-learning K/V entries ([upstream implementation](https://github.com/soda-inria/tabicl/blob/main/src/tabicl/_model/kv_cache.py)); these exploratory scaling operations are starting points, not reproductions of the paper's programs.

## Setup

Create and activate the CPU environment from this directory (Python 3.12,
TabICL 2.2.0, PyTorch 2.7.1). The TabICL version is pinned because this harness
uses its internal cache API.

```bash
cd /home/anup/weight-space-programming/weight-space-programming/tabiclv2
conda env create -f environment.yml
conda activate tabiclv2
```

The official [TabICLv2 checkpoints](https://huggingface.co/jingang/TabICL) are
stored locally under `models/` and excluded from Git. Both downloads were checked
against the publisher's SHA-256 values; `models/manifest.json` records their source
revision, sizes and checksums. Together they occupy about 214 MiB.

Run the fixed-candidate experiments without an LLM or API key:

```bash
python run_experiment.py --task classification --checkpoint models/tabicl-classifier-v2-20260212.ckpt --estimators 1 --output results/classification-local.json
python run_experiment.py --task regression --checkpoint models/tabicl-regressor-v2-20260212.ckpt --estimators 1 --output results/regression-local.json
```

Start with one estimator on CPU; increase `--estimators` for larger ensembles.
Classification uses the local data folder; regression uses bundled scikit-learn diabetes data. No dataset download is needed.
Reports contain validation trials and the final held-out comparison. CPU inference
can take several minutes. Use distinct output names to preserve existing reports.

To obtain the models again, install the environment and run:

```bash
hf download jingang/TabICL tabicl-classifier-v2-20260212.ckpt tabicl-regressor-v2-20260212.ckpt --revision 4dcd344ece2c00be9e831fdd35bed57b5ad83e19 --local-dir models
```

Alternatively, pass `--download` instead of `--checkpoint` to let TabICL obtain its
default checkpoint in the Hugging Face cache. Installation and downloads need
network access. The environment file installs CPU-only PyTorch; using `--device cuda`
requires replacing it with a CUDA-enabled PyTorch build suitable for your driver.

Defaults use the local classification files (or scikit-learn diabetes for regression), two ensemble members and CPU. `--device cuda`, `--estimators`, and `--seed` are configurable. Use `--csv data.csv --target column` for a local dataset. CSV data and labels must be compatible with TabICL and scikit-learn's splits. `--specs` accepts a JSON array, for example:

```
[{"operation":"center_scale","factor":0.9,"component":"icl_cache","kind":"value","layers":[0]}]
```

`scale` multiplies selected tensors, `center_scale` scales deviations about their sequence-axis mean, and `identity` is a no-op. Factors are restricted to [0.5, 1.5]. Optional `groups` select TabICL normalization groups. Caches are copied per candidate; shapes, dtype and device are retained. The API is based on TabICL internals and may require adaptation for another release. Results include checkpoint SHA-256, cache statistics, trial metrics, chosen spec and baseline/selected held-out metrics; positive delta for RMSE or MAE is worse. Fitted caches are dataset-specific, not updated checkpoint files. Repeat across seeds and independently held-out datasets before drawing conclusions; choosing configurations from the test results invalidates the holdout.

## Model-guided search

Create `tabiclv2/.env` (the agent reads it beside `agent.py`; a parent-directory `.env` requires `--env-file ../.env`):

```
OPENAI_BASE_URL=https://openwebui.uni-freiburg.de/api
OPENAI_API_KEY=your-api-key
OPENAI_MODEL=your-model-id
AGENT_MAX_TURNS=8
AGENT_TIMEOUT_SECONDS=180
```

Then run:

```
python agent.py --task classification --checkpoint models/tabicl-classifier-v2-20260212.ckpt --estimators 1 --output results/agent.json
python agent.py --task regression --checkpoint models/tabicl-regressor-v2-20260212.ckpt --estimators 1 --output results/agent-regression.json
```

The URL must support the OpenAI-compatible Chat Completions endpoint; include `/v1` in the base URL when needed. Use a GPT-6 model or another model available through that endpoint. A key is required for the default OpenAI endpoint; a compatible local endpoint can omit it. CLI options (`--model`, `--base-url`, `--rounds`, `--timeout`) override process environment variables, which override `.env`. Use `--env-file /path/to/file` for an alternative. `.env` is ignored by Git; do not put credentials in the shareable `.env.example` or in command-line arguments.

The driver combines [shared cache rules](prompts/rules_kv.md), a task-specific prompt and [the interaction protocol](prompts/agent_system.txt). The model calls `inspect`, `check`, `status` and `submit` by returning JSON actions. Each check records a hypothesis and predicted effect before scoring a candidate against validation data. The agent can submit a checked candidate only if it strictly improves validation, or choose the unchanged baseline. If the turn budget expires with no submission, the baseline is retained. The final held-out comparison happens after development and is not sent to the agent. Progress is written after every action to a `*.progress.json` file, and the final report includes the transcript. A network or process failure leaves progress for inspection; resuming a session is not currently supported.

Runtime instructions are assembled by `kvprogram/prompts.py` from exactly three
files: `prompts/agent_system.txt`, `prompts/rules_kv.md`, and the selected task
prompt. The remote model does not read `SKILL.md` or repository paths on its own.
New reports and progress records include `prompt.system_prompt`, file SHA-256
values, and the experiment context sent to the model, so prompt revisions can be
audited. Existing reports describe their earlier runs and are not rewritten.

The revised prompts describe the actual edit API, tie accuracy increments to the
validation sample size, use confusion/fixed/harmed counts, distinguish evidence
from conjecture, and reserve the last action for submission. They also explain
that key `scale` and `center_scale` with equal factors/selectors are equivalent
under softmax attention (up to numerical error). Different key-tensor norms do
not make these independent functional controls. General Python cache programs,
source inspection and recomputation are not exposed by this runtime; those need
implementation work rather than additional prompting. These prompt changes have
not been shown to improve held-out accuracy.

Only experiment configuration, cache statistics, validation metrics, hypotheses, and action feedback are sent to the endpoint, not raw rows or test labels; aggregate statistics can still contain sensitive information. The bounded set of built-in operations is deliberately narrower than the arbitrary programs and isolated execution environment in the paper. See the [skill](skills/tabicl-kv-edit/SKILL.md) and its [research protocol](skills/tabicl-kv-edit/references/research-protocol.md) for a detailed account of the differences.

## Verification

Run `python -m unittest discover -s tests -v`. Real evaluation requires dependencies and checkpoints. For stronger research claims use multiple held-out datasets, several seeds, paired comparisons, and uncertainty estimates.

Before the local-data integration, the supplied `environment.yml` was installed in a temporary Conda environment at
`/tmp/tabiclv2-verify`: all six tests and `pip check` passed, and both built-in dataset experiments
completed with the downloaded checkpoints. Verification reports are at
`/tmp/tabiclv2-classification-verified.json` and `/tmp/tabiclv2-regression-verified.json`.
Create the named environment using the setup commands for ongoing use; temporary
files may be removed by the system.

## Initial comparison

The included reports were produced with TabICL 2.2.0, CPU, one estimator and seed 42. Each uses a 60/20/20 context/validation/test split, and four fixed center-scaling candidates. This is a small exploratory comparison, not a statistically reliable benchmark.

| Dataset | Test metric | Original | Validation-selected cache |
|---|---:|---:|---:|
| Breast cancer (114 test rows) | accuracy | 0.9737 | 0.9737 (no edit selected) |
| Diabetes (89 test rows) | RMSE | 50.8764 | 50.9570 |
| Diabetes | R² | 0.5115 | 0.5099 |

For regression, scaling ICL values around their sequence mean by 0.8 improved validation RMSE from 50.7968 to 49.9838 but slightly worsened test RMSE. The classifier candidates tied the original validation accuracy, so the baseline was retained. The complete trial metrics and checkpoint hashes are in [classification.json](results/classification.json) and [regression.json](results/regression.json). Paths in those reports are specific to the machine used for the run. The model-guided search was not run for these results.
