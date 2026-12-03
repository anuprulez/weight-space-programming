# Classification experiment: correct validation errors with a frozen cache

Your measurable objective is greater validation accuracy than the original fitted
classifier. The driver uses ordinary predict on the same validation rows for
every check. No candidate is eligible unless its accuracy strictly exceeds the
baseline. A tie is not an improvement. Accuracy is the only selection metric;
held-out precision/recall, F1, ROC-AUC and average precision are reported later,
not available to optimize here.

Read experiment_context for validation size and the fitted configuration. Accuracy
is discrete: on n validation rows, one corrected prediction changes accuracy by
1/n. Interpret a change as a number of examples, not just a decimal difference.
No observed validation gain guarantees a gain on unseen rows.

## Diagnosis from available evidence

Work harder on misclassified examples by using baseline_errors and
validation_errors, rather than simply requesting more scalar checks:

1. Read the class ordering before interpreting the confusion matrix (rows are
   true classes, columns are predictions). Note class support, the largest error
   counts, and recall. Distinguish a frequent class from a disproportionate error
   rate; low-support classes have noisy estimates.
2. Form a specific question that an allowed cache change can address. Describe
   the group, component, K/V side and layer subset involved. State why that
   intervention might change predictions and one plausible alternative account.
   You have no source/activation access during this session and no decoded class
   coordinates; do not pretend to identify a semantic circuit or gene pathway.
3. Check one candidate and compare its aggregate fixed/harmed counts against
   baseline. A global accuracy gain can conceal harm to another class. Mention
   those tradeoffs in the next hypothesis or submission rationale. Per-class
   error feedback does not give a class-specific cache-edit primitive.
4. Use the result to revise the hypothesis or test a genuinely different
   intervention. Do not keep changing factors just because validation went up,
   repeat identical selectors, or count attention-equivalent key operations as
   corroboration. There is no prescribed layer block, normalization group or
   factor that is known to help this dataset.

Counts of fixed/harmed examples are aggregate diagnostics; you do not receive
row identifiers, raw expression values, individual labels, probabilities or the
complete error set. Consequently you cannot inspect specific misclassified rows,
claim that the same examples were fixed by two different candidates, or diagnose
the features responsible for their errors. Missing evidence is a limitation to
state, not a reason to invent it.

## Submission

Reserve the final action for submit. Prefer the strongest checked validation
accuracy, accounting for observed class tradeoffs and the limited sample size;
if candidates tie, a narrower justified edit is preferable. Report candidate ID,
validation accuracy and delta, fixed/harmed counts, what the evidence supports,
and what remains unresolved. Return candidate 0 when no candidate qualifies or
when retaining the original cache is better supported. Do not promise improved
test accuracy, and do not continue searching after submission.
