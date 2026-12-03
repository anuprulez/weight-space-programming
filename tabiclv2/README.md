# TabICLv2 KV-cache programming

This research harness evaluates gradient-free edits to fitted TabICL classifier and regressor caches. It uses frozen checkpoints, creates independent context/validation/test splits, and compares the original cache with an edit selected solely by validation performance. Classification reports accuracy; regression reports RMSE, MAE and R². An edit that fails to improve validation is discarded. Test metrics can still decline: selection does not guarantee improvement.

## Background and scope

[Weight-space programming](https://rikiyat.github.io/blog/weight-space-programming/) describes LLMs reasoning about and directly editing network parameters. [Weights & Caches](https://arxiv.org/pdf/2611.20174) uses GPT-6 Astra to create reusable, gradient-free TabPFN cache programs, including slope reversal and sine-to-square transformations, evaluated on unseen synthetic datasets. Those are steering tasks, not evidence that edits improve TabICL accuracy. Its methods and numerical results do not transfer automatically. TabICL caches contain separate column-embedding and in-context-learning K/V entries ([upstream implementation](https://github.com/soda-inria/tabicl/blob/main/src/tabicl/_model/kv_cache.py)); these exploratory scaling operations are starting points, not reproductions of the paper's programs.

## Setup

Requires Python, PyTorch supported by your hardware, and TabICL v2.2.x. Install `python -m pip install -r requirements.txt` in an isolated environment. Provide the appropriate classifier/regressor checkpoint via `--checkpoint /path/to/checkpoint` or explicitly allow the package to obtain its default checkpoint with `--download`. Both dependencies and checkpoints require network access when not already installed. No checkpoint is included here.

```
python run_experiment.py --task classification --checkpoint /path/to/classifier.ckpt --output results/classification.json
python run_experiment.py --task regression --checkpoint /path/to/regressor.ckpt --output results/regression.json
```

Defaults use scikit-learn breast cancer and diabetes data, two ensemble members and CPU. `--device cuda`, `--estimators`, and `--seed` are configurable. Use `--csv data.csv --target column` for a local dataset. CSV data and labels must be compatible with TabICL and scikit-learn's splits. `--specs` accepts a JSON array, for example:

```
[{"operation":"center_scale","factor":0.9,"component":"icl_cache","kind":"value","layers":[0]}]
```

`scale` multiplies selected tensors, `center_scale` scales deviations about their sequence-axis mean, and `identity` is a no-op. Factors are restricted to [0.5, 1.5]. Optional `groups` select TabICL normalization groups. Caches are copied per candidate; shapes, dtype and device are retained. The API is based on TabICL internals and may require adaptation for another release. Results include checkpoint SHA-256, cache statistics, trial metrics, chosen spec and baseline/selected held-out metrics; positive delta for RMSE or MAE is worse. Fitted caches are dataset-specific, not updated checkpoint files. Repeat across seeds and independently held-out datasets before drawing conclusions; choosing configurations from the test results invalidates the holdout.

## Model-guided search

Edit the local `.env` file (a blank template is provided as `.env.example`):

```
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_API_KEY=your-key
OPENAI_MODEL=your-model-id
AGENT_MAX_TURNS=8
AGENT_TIMEOUT_SECONDS=180
```

Then run:

```
python agent.py --task classification --checkpoint /path/to/classifier.ckpt --output results/agent.json
python agent.py --task regression --checkpoint /path/to/regressor.ckpt --output results/agent-regression.json
```

The URL must support the OpenAI-compatible Chat Completions endpoint; include `/v1` in the base URL when needed. Use a GPT-6 model or another model available through that endpoint. A key is required for the default OpenAI endpoint; a compatible local endpoint can omit it. CLI options (`--model`, `--base-url`, `--rounds`, `--timeout`) override process environment variables, which override `.env`. Use `--env-file /path/to/file` for an alternative. `.env` is ignored by Git; do not put credentials in the shareable `.env.example` or in command-line arguments.

The driver combines [shared cache rules](prompts/rules_kv.md), a task-specific prompt and [the interaction protocol](prompts/agent_system.txt). The model calls `inspect`, `check`, `status` and `submit` by returning JSON actions. Each check records a hypothesis and predicted effect before scoring a candidate against validation data. The agent can submit a checked candidate only if it strictly improves validation, or choose the unchanged baseline. If the turn budget expires with no submission, the baseline is retained. The final held-out comparison happens after development and is not sent to the agent. Progress is written after every action to a `*.progress.json` file, and the final report includes the transcript. A network or process failure leaves progress for inspection; resuming a session is not currently supported.

Only cache statistics, validation metrics, hypotheses, and action feedback are sent to the endpoint, not raw rows or test labels; aggregate statistics can still contain sensitive information. The bounded set of built-in operations is deliberately narrower than the arbitrary programs and isolated execution environment in the paper. See the [skill](skills/tabicl-kv-edit/SKILL.md) and its [research protocol](skills/tabicl-kv-edit/references/research-protocol.md) for a detailed account of the differences.

## Verification

Run `python -m unittest discover -s tests -v`. Real evaluation requires dependencies and checkpoints. For stronger research claims use multiple held-out datasets, several seeds, paired comparisons, and uncertainty estimates.

## Initial comparison

The included reports were produced with TabICL 2.2.0, CPU, one estimator and seed 42. Each uses a 60/20/20 context/validation/test split, and four fixed center-scaling candidates. This is a small exploratory comparison, not a statistically reliable benchmark.

| Dataset | Test metric | Original | Validation-selected cache |
|---|---:|---:|---:|
| Breast cancer (114 test rows) | accuracy | 0.9737 | 0.9737 (no edit selected) |
| Diabetes (89 test rows) | RMSE | 50.8764 | 50.9570 |
| Diabetes | R² | 0.5115 | 0.5099 |

For regression, scaling ICL values around their sequence mean by 0.8 improved validation RMSE from 50.7968 to 49.9838 but slightly worsened test RMSE. The classifier candidates tied the original validation accuracy, so the baseline was retained. The complete trial metrics and checkpoint hashes are in [classification.json](results/classification.json) and [regression.json](results/regression.json). Paths in those reports are specific to the machine used for the run. The model-guided search was not run for these results.
