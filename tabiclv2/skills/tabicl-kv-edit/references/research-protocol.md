# Source review and implementation boundary

Source: [Weights & Caches](https://arxiv.org/pdf/2611.20174), Section 3.3 and
Appendix C, especially Listing 7 and task Listings 8–9 (reviewed 2026-12-03).
The paper's cache experiment develops Python programs with model/source access
and tests their steering behavior on new synthetic datasets. It permits
closed-form computations while disallowing training, target-cache learning and
stored artifacts. Its task is not ordinary classification accuracy improvement.

## This repository's actual interface

The remote LLM receives three concatenated runtime files:
`prompts/agent_system.txt`, `prompts/rules_kv.md`, and the selected task prompt.
`kvprogram/prompts.py` assembles them; reports and progress records save the exact
system text and each file's SHA-256. `SKILL.md` is maintainer guidance, not a
fourth runtime prompt. Instructions must not imply that the remote model can
read that file or follow its filesystem references.

The runtime implements inspect/status/check/submit, one scalar spec per check,
fresh cache copies, aggregate validation feedback, and a final selection. It has
no program execution, source reader, activation probe, recompute service or
multi-dataset hidden evaluator. No prompt changes this boundary. Supporting
cache-derived projections, rotations or general algorithms requires a new
execution interface and evaluation protocol, not an instruction to try harder.

## Prompt review outcomes

The prompts now distinguish data from conjectures, document the exact available
selectors and operations, use validation class error diagnostics, avoid redundant
attention-equivalent key operations, explain that later context caches are not
rebuilt, and reserve the final action for submission. They do not prescribe a
successful factor or use previous test results to direct search.

The original checkpoint and context remain fixed. A candidate is eligible only
with better validation accuracy (classification) or lower RMSE (regression).
The current evaluator uses row partitions of one dataset. It provides no evidence
by itself of transfer to unseen datasets, and repeated use of the test score for
development invalidates the holdout. A validation improvement may worsen test
performance. Prompt revisions are an experimental change, not an accuracy claim.
