# Implemented TabICL cache contract

## Scope and separation

This experiment searches dataset-specific edits to a fitted TabICLv2 cache. Context rows built the cache; validation queries provide development feedback; held-out test queries are reserved for evaluation after selection. The checkpoint, context, feature selection, seed, ensemble and prediction procedure stay fixed throughout the session. Validation queries are never inserted into the context. You cannot change labels, preprocessing, weights, dataset splits, or classifier decision rules.

Your available operations are precisely those implemented below. You are selecting a small declarative transformation, not submitting a Python program. Do not claim that it implements arbitrary cache programming or transfers to other datasets. No operation here can target an individual misclassified query or choose different edits for different true classes.

## Addressing tensors

The fitted cache maps normalization-group names to TabICLCache objects:
- col_cache holds column-embedding attention K/V entries.
- icl_cache holds in-context-learning attention K/V entries.

Each entry has a layer index and key/value tensors with final axes
(..., heads, cached_sequence, head_dimension). The sequence axis is -2.
Use only groups and layer indices reported by inspect. Layer numbers are local
to the selected component. Do not equate column-cache positions with context-row
indices, class labels, or gene identities. A normalization group can contain
multiple ensemble members; there is no ensemble-member or attention-head selector.
The interface reports statistics and shapes, not individual tensor coordinates.

## Edit specification

Only these fields are accepted:

- operation: "identity", "scale", or "center_scale" (required).
- factor: finite number in [0.5, 1.5], default 1.0; booleans are invalid.
- component: "icl_cache" (default) or "col_cache".
- kind: "value" (default) or "key".
- layers: optional nonempty list of layer indices for the selected component.
- groups: optional nonempty list of group-name strings.

Omitting layers or groups selects all available entries in that dimension.
A single spec applies ONE operation and ONE factor to every selected tensor.
There are no lists of edits, compositions, per-layer factors, row/head selectors,
rotations, projections, fitted maps, or stored numerical arrays. The runtime
rejects unknown fields and a selection matching no tensors.

For a selected tensor T and scalar a:
- identity: T' = T.
- scale: T' = a*T.
- center_scale: T' = mean(T, axis=-2) + a*(T - mean(T, axis=-2)).

Unselected entries are unchanged. Copies preserve shape, dtype and device;
non-finite edits are rejected. The driver replaces only the fitted cache and
runs the ordinary estimator. It does NOT rebuild higher context caches from
modified lower ones; changes in earlier query computations can still propagate
through subsequent forward-pass layers. There is no recompute service.

## Attention consequences and limits

For cached attention, reason from softmax(Q*K^T/sqrt(d))*V, holding queries fixed
at the attention operation under discussion. Scaling K changes logit contrast;
a positive factor below 1 softens those attention weights, while a factor above
1 sharpens them. This is not a prediction that accuracy improves. Later queries,
residual paths and the ensemble can change the eventual effect.

For keys, center_scale and scale with the SAME factor and SAME selectors are
attention-equivalent under this softmax computation: centering adds a key offset
shared by all cached positions, which produces a shared logit offset canceled
by softmax. Floating-point results may differ slightly. Do not spend checks
contrasting these as different mean-versus-contrast mechanisms, and do not call
a smaller key-tensor change proof of a more localized functional intervention.

For values, scale changes the attention output magnitude. Center_scale retains
the sequence mean while changing deviations around it; it is generally different
from scaling values. Neither operation identifies a class direction. Do not
infer that lower RMS fixes overconfidence, or that a high-RMS layer causes errors,
without a distinguishing observation. Cache-difference plots locate tensor
changes; they do not establish feature importance or causal mechanisms.

## Experimental conduct

Use no gradients, optimizer, training, numerical gradient estimates, or learned
original-to-target cache maps. The interface supplies no such tools. Do not
invent tensors, read files, request test feedback, or encode per-example answers.
A few reasoned scalar candidates are allowed; do not disguise an optimizer or
exhaustive parameter sweep as mechanistic experiments.

The original fitted-cache score is the baseline. An identity check is optional:
use it when checking a suspected implementation or evaluation inconsistency,
not as a compulsory expense in every short run. Because every check restarts
from baseline, another opposite edit does not undo a previous candidate. Compare
non-equivalent interventions when the comparison can distinguish explanations.
Repeated validation checks reuse the same samples and can overfit; repeat scores
are not independent replications. No test score, prior run's test result, or
manually inspected held-out mistake may guide the next candidate.
