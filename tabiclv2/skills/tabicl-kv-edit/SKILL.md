---
name: tabicl-kv-edit
description: Design, check, submit and report gradient-free TabICLv2 KV-cache interventions for classification or regression.
---

# TabICL KV-cache programming

Read `README.md`, `prompts/rules_kv.md` and the relevant task prompt before conducting an experiment. The design is inspired by the agent protocol in Appendix C of [Weights & Caches](https://arxiv.org/pdf/2611.20174), adapted to TabICL's cache layout and accuracy rather than TabPFN steering. See `references/research-protocol.md` for the translation and limitations.

## Audience and runtime instructions

This file guides a maintainer working in the repository. The remote Chat
Completions agent cannot read files and is not given this skill automatically.
Its complete runtime instructions are assembled by `kvprogram/prompts.py` from
`prompts/agent_system.txt`, `prompts/rules_kv.md`, and the relevant task prompt.
The report and progress file record their exact text and hashes. Keep these
instructions consistent with the implemented Session and cache edit API.
Never instruct the runtime agent to use shell, source inspection, recompute,
closed-form fits or arbitrary Python unless those tools are actually implemented.

## Prepare

1. Establish the task, dataset, target, appropriate checkpoint, seed and compute device. Keep context, validation and test rows disjoint. The checkpoint must remain unchanged; record its SHA-256 and the package version.
2. Use `kv_cache=True`. Verify `model_kv_cache_` contains TabICL `col_cache` and `icl_cache` K/V tensors and record layer indices, shapes and statistics. TabICL's representations differ from TabPFN's; do not infer matching semantics.
3. Set endpoint details in `.env`, or supply environment variables or CLI overrides. Use `python agent.py --task ... --checkpoint ... --output ...`. Do not send sensitive aggregate information to an endpoint without appropriate authorization.

## Develop

1. Call `inspect`. State a concrete hypothesis, expected direction and selected cache tensors before each `check`. Reason about how keys affect attention selection and values affect attention output; neither guarantees a particular prediction change. Use classification confusion and fixed/harmed counts to constrain hypotheses. Scale and center_scale on keys with the same factor/selectors are attention-equivalent; do not treat them as independent mechanism tests.
2. Check reasoned candidate specs on validation queries. All candidates start from the original cache. Inspect feedback and use `status` to compare checks. Use an identity control when an implementation inconsistency warrants it; fresh-baseline checks do not accumulate, so an opposite edit is not an undo. Never treat a correlation as proof.
3. Keep the edit self-contained and derived from its cache. Preserve tensor names, shapes, dtype, device and finite values; do not modify model weights. Avoid gradients, training, learned cache-to-cache maps and precomputed dataset-specific arrays. The implemented model agent supports only the declarative edit language in the rules, not arbitrary Python.
4. Reserve the last turn for submission. Prefer the best supported checked candidate only if its primary validation score strictly beats baseline, otherwise submit candidate 0. No submission means baseline. Do not reuse the test result to tune candidates.

## Evaluate and report

After submission, compare baseline and selected cache on the same held-out rows. Report accuracy for classification; RMSE, MAE and R² for regression. Include context/validation/test sizes, seed, ensemble size, checkpoint hash, candidate history and uncertainties. A validation win can lose on test. Repeat using independent datasets and seeds before claiming transfer or robustness. The transcript is saved as experiment notes. Do not claim this project reproduces the paper's sandbox, hidden-dataset protocol, flexible edit programs or TabPFN-specific results.
