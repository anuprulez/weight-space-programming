# Cache programming rules — TabICL adaptation

## Phases and goal

During development, inspect the fitted cache and make reasoned candidate interventions. The validation evaluator supplies metrics on query rows not used as context. Once a candidate is submitted, the driver compares it and the baseline on separate held-out query rows. These are row-level splits of one dataset, not the paper's independent hidden datasets. To claim a reusable algorithm generalizes, repeat the protocol on independently held-out datasets and seeds.

## Cache contract

The TabICL checkpoint and estimator settings remain fixed. `model_kv_cache_` maps normalization groups to `TabICLCache` objects. Each has `col_cache` (column embedding) and `icl_cache` (in-context learning), each exposing layer entries with `key` and `value` tensors. Tensors have leading batch dimensions followed by heads, sequence, and head width; the sequence axis is -2. Select only groups and layer indices shown by inspect. Keep every tensor's name, shape, dtype, device and finiteness; never alter weights, metadata, or input labels. A copied baseline is preserved for every candidate. Predictions must run through the ordinary estimator.

## Edit language

A spec is an object containing `operation` (identity, scale, center_scale), `factor` (finite number in [0.5, 1.5]), `component` (icl_cache or col_cache), and `kind` (key or value). `layers` and `groups` are optional nonempty lists of existing layer indices and group names. Default component is icl_cache, default kind is value, and default factor is 1. `scale` multiplies all entries. `center_scale` scales deviations from each sequence-axis mean; `identity` is a no-op. No candidate receives validation or test rows as input. These few scalar operations are the complete implemented language: no shell, arbitrary Python, recompute function, learned cache maps, stored vectors, or layer-specific programs are available in this agent.

## Research conduct

Use no training or gradients, including finite-difference gradient estimation. Reason from the cache and predictions; avoid claiming an observed change proves a mechanism. A causal explanation needs a prediction before the intervention and a suitable control (for example an identity or undo edit); even then it is only evidence. Do not construct paired target caches or fit a map to them. Do not embed precomputed cache tensors or example-specific lookup tables. A few reasoned scalar values are permitted. These restrictions are inspired by Appendix C of https://arxiv.org/pdf/2611.20174; unlike that work this bounded action interface does not provide a sandbox for generated code or independent hidden test datasets. The driver validates edits but does not implement the paper's full audit. TabPFN-specific interpretations need independent verification for TabICL.

## Interaction and evidence

Inspect first. Keep each check hypothesis and expected outcome specific. Compare results with baseline and, where possible, a control. Use status to review candidate history. Submit exactly one checked candidate or the unchanged baseline. Validation selection can overfit, especially when many checks reuse the same data. The test set is withheld from the agent during development; do not infer test improvement from validation. The session transcript serves as research notes and is saved with the report.
