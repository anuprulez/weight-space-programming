"""Probability-based held-out classification metrics and locally saved plot data."""
import numpy as np
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             roc_auc_score, average_precision_score, confusion_matrix)


def classification_result(model, split, cache):
    original = model.model_kv_cache_
    try:
        model.model_kv_cache_ = cache
        probabilities = np.asarray(model.predict_proba(split[0]))
    finally:
        model.model_kv_cache_ = original
    classes = np.asarray(model.classes_)
    truth = np.asarray(split[1])
    if probabilities.shape != (len(truth), len(classes)) or not np.isfinite(probabilities).all():
        raise ValueError('Invalid classification probabilities')
    predicted = classes[probabilities.argmax(axis=1)]
    binary = (truth[:, None] == classes[None, :]).astype(int)
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=classes, zero_division=0)
    metrics = {'accuracy': float(accuracy_score(truth, predicted))}
    for average in ('macro', 'weighted'):
        p, r, f, _ = precision_recall_fscore_support(
            truth, predicted, labels=classes, average=average, zero_division=0)
        metrics.update({f'precision_{average}': float(p), f'recall_{average}': float(r),
                        f'f1_{average}': float(f)})
    per_class = []
    for i, label in enumerate(classes):
        valid = 0 < binary[:, i].sum() < len(truth)
        auc = float(roc_auc_score(binary[:, i], probabilities[:, i])) if valid else None
        ap = float(average_precision_score(binary[:, i], probabilities[:, i])) if valid else None
        per_class.append({'class': label.item() if hasattr(label, 'item') else label,
                          'precision': float(precision[i]), 'recall': float(recall[i]),
                          'f1': float(f1[i]), 'support': int(support[i]),
                          'roc_auc_ovr': auc, 'average_precision': ap})
    # Undefined classes are retained as null rather than silently dropped from macro averages.
    for metric, key in [('roc_auc_ovr_macro', 'roc_auc_ovr'), ('average_precision_macro', 'average_precision')]:
        vals = [row[key] for row in per_class]
        metrics[metric] = float(np.mean(vals)) if all(v is not None for v in vals) else None
    details = {'classes': classes.tolist(), 'y_true': truth.tolist(), 'y_pred': predicted.tolist(),
               'probabilities': probabilities.tolist(), 'per_class': per_class,
               'confusion_matrix': confusion_matrix(truth, predicted, labels=classes).tolist()}
    return metrics, details


def validation_feedback(model, split, cache, baseline_predictions=None):
    """Return aggregate validation errors; keep row predictions private to the driver."""
    original = model.model_kv_cache_
    try:
        model.model_kv_cache_ = cache
        predicted = np.asarray(model.predict(split[0]))
    finally:
        model.model_kv_cache_ = original
    truth = np.asarray(split[1])
    classes = np.asarray(model.classes_)
    correct = predicted == truth
    fixed = np.zeros(len(truth), dtype=bool)
    harmed = np.zeros(len(truth), dtype=bool)
    if baseline_predictions is not None:
        baseline_correct = np.asarray(baseline_predictions) == truth
        fixed = ~baseline_correct & correct
        harmed = baseline_correct & ~correct
    cm = confusion_matrix(truth, predicted, labels=classes)
    per_class = []
    for i, label in enumerate(classes):
        mask = truth == label
        support = int(mask.sum())
        row = {'class': label.item() if hasattr(label, 'item') else label,
               'support': support, 'misclassified': int((mask & ~correct).sum()),
               'recall': float(correct[mask].mean()) if support else None}
        if baseline_predictions is not None:
            row.update(fixed=int((mask & fixed).sum()), harmed=int((mask & harmed).sum()))
        per_class.append(row)
    summary = {'classes': classes.tolist(), 'confusion_matrix': cm.tolist(),
               'confusion_matrix_axes': 'rows=true, columns=predicted',
               'misclassified': int((~correct).sum()), 'per_class': per_class}
    if baseline_predictions is not None:
        summary.update(fixed=int(fixed.sum()), harmed=int(harmed.sum()),
                       remaining_errors=int((~correct).sum()))
    return {'accuracy': float(correct.mean())}, summary, predicted
