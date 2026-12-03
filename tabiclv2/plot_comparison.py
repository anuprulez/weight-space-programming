#!/usr/bin/env python3
"""Plot a single paired classification report produced with --mode both."""
import argparse
import csv
import json
from pathlib import Path


def plot_report(report_path, output_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import roc_curve, precision_recall_curve

    report = json.loads(Path(report_path).read_text())
    details = report.get('classification_details', {})
    if report.get('task') != 'classification' or not all(k in details for k in ('baseline', 'selected')):
        raise ValueError('Need a new classification report from --mode both (run_experiment.py or agent.py)')
    base, selected = details['baseline'], details['selected']
    if base['classes'] != selected['classes'] or base['y_true'] != selected['y_true']:
        raise ValueError('Baseline and selected predictions must share the same classes and test rows')
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    colors = ['#4878b8', '#e58b38']
    names = ['Baseline', 'Selected KV cache']
    def save(fig, name):
        fig.savefig(out / f'{name}.png', dpi=180, bbox_inches='tight')
        fig.savefig(out / f'{name}.svg', bbox_inches='tight')
        plt.close(fig)
    def table(name, rows):
        if rows:
            with (out / name).open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(rows)

    keys = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro',
            'roc_auc_ovr_macro', 'average_precision_macro']
    labels = ['Accuracy', 'Precision\n(macro)', 'Recall\n(macro)', 'F1\n(macro)',
              'ROC-AUC\n(macro OvR)', 'Average precision\n(macro OvR)']
    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = np.arange(len(keys))
    rows = []
    for i, (name, field) in enumerate(zip(names, ('baseline_test', 'selected_test'))):
        values = [report[field].get(k) for k in keys]
        bars = ax.bar(x + (i-.5)*.36, [v if v is not None else np.nan for v in values],
                      .36, label=name, color=colors[i])
        ax.bar_label(bars, labels=[f'{v:.3f}' if v is not None else 'N/A' for v in values], fontsize=8, padding=3)
        rows.append({'model': name, **report[field]})
    ax.set(xticks=x, xticklabels=labels, ylim=(0, 1.13), ylabel='Held-out score',
           title=f'Baseline vs selected KV cache • {len(base["y_true"])} test samples')
    ax.legend(loc='upper right', frameon=False)
    save(fig, 'metrics'); table('metrics.csv', rows)
    table('per_class_metrics.csv', [{'model': name, **row} for name, d in zip(names, (base, selected)) for row in d['per_class']])

    classes = base['classes']; truth = np.asarray(base['y_true'])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, name, d in zip(axes, names, (base, selected)):
        cm = np.asarray(d['confusion_matrix'])
        normalized = np.divide(cm, cm.sum(axis=1, keepdims=True), out=np.zeros_like(cm, dtype=float), where=cm.sum(axis=1, keepdims=True)!=0)
        im = ax.imshow(normalized, cmap='Blues', vmin=0, vmax=1)
        for (r, c), count in np.ndenumerate(cm):
            ax.text(c, r, f'{count}\n{normalized[r,c]:.0%}', ha='center', va='center',
                    color='white' if normalized[r,c]>.55 else 'black', fontsize=8)
        ax.set(xticks=range(len(classes)), yticks=range(len(classes)), xticklabels=classes,
               yticklabels=classes, xlabel='Predicted class', ylabel='True class', title=name)
    fig.colorbar(im, ax=list(axes), label='Fraction of true class', shrink=.8)
    save(fig, 'confusion_matrices')

    for curve in ('roc', 'precision_recall'):
        cols = min(3, len(classes)); nrows = int(np.ceil(len(classes)/cols))
        fig, axes = plt.subplots(nrows, cols, figsize=(4.3*cols, 3.8*nrows), squeeze=False)
        for i, (ax, label) in enumerate(zip(axes.flat, classes)):
            y = (truth == label).astype(int)
            if not 0 < y.sum() < len(y):
                ax.text(.5, .5, 'Undefined: test class absent\nor no negative samples', ha='center')
                ax.set_title(f'Class {label}'); continue
            for color, name, d in zip(colors, names, (base, selected)):
                probability = np.asarray(d['probabilities'])[:, i]
                if curve == 'roc':
                    xx, yy, _ = roc_curve(y, probability)
                    metric = d['per_class'][i]['roc_auc_ovr']
                    legend = f'{name}: AUC {metric:.3f}'
                else:
                    yy, xx, _ = precision_recall_curve(y, probability)
                    metric = d['per_class'][i]['average_precision']
                    legend = f'{name}: AP {metric:.3f}'
                ax.plot(xx, yy, label=legend, color=color, linewidth=2, alpha=.85,
                        drawstyle='steps-post' if curve == 'precision_recall' else 'default')
            if curve == 'roc':
                ax.plot([0,1], [0,1], '--', color='gray', linewidth=1)
                ax.set(xlabel='False positive rate', ylabel='True positive rate')
            else:
                ax.axhline(y.mean(), linestyle='--', color='gray', linewidth=1, label=f'Prevalence {y.mean():.2f}')
                ax.set(xlabel='Recall', ylabel='Precision')
            ax.set(title=f'Class {label} vs rest (n={int(y.sum())})', xlim=(0,1), ylim=(0,1.04))
            ax.legend(fontsize=7, loc='best', frameon=False)
        for ax in list(axes.flat)[len(classes):]: ax.set_visible(False)
        fig.suptitle('One-vs-rest ROC curves' if curve == 'roc' else 'One-vs-rest precision–recall curves')
        fig.tight_layout(); save(fig, curve)

    bpred, spred = np.asarray(base['y_pred']), np.asarray(selected['y_pred'])
    bcorrect, scorrect = bpred == truth, spred == truth
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    counts = [int((bcorrect & scorrect).sum()), int((~bcorrect & scorrect).sum()),
              int((bcorrect & ~scorrect).sum()), int((~bcorrect & ~scorrect).sum())]
    bars = axes[0].bar(['Both correct', 'Fixed by edit', 'Harmed by edit', 'Both wrong'], counts,
                       color=['#4878b8', '#43a477', '#cb5a59', '#999999'])
    axes[0].bar_label(bars); axes[0].tick_params(axis='x', labelrotation=15)
    axes[0].set(ylabel='Test samples', title='Which predictions changed?')
    index = np.array([classes.index(label) for label in truth.tolist()])
    bp = np.asarray(base['probabilities'])[np.arange(len(truth)), index]
    sp = np.asarray(selected['probabilities'])[np.arange(len(truth)), index]
    axes[1].scatter(bp, sp, c=np.where(~bcorrect & scorrect, '#43a477', np.where(bcorrect & ~scorrect, '#cb5a59', '#4878b8')), alpha=.8)
    axes[1].plot([0,1],[0,1], '--', color='gray')
    axes[1].set(xlabel='Baseline probability of true class', ylabel='Selected-cache probability of true class',
                xlim=(0,1), ylim=(0,1), title='Above diagonal = more confidence in true class')
    fig.tight_layout(); save(fig, 'prediction_changes')

    changes = report.get('cache_changes')
    if changes is None:
        raise ValueError('Report has no measured cache_changes; regenerate with the updated scripts')
    table('cache_changes.csv', changes)
    row_keys = list(dict.fromkeys((r['group'], r['component'], r['kind']) for r in changes))
    layers = sorted(set(r['layer'] for r in changes))
    heat = np.full((len(row_keys), len(layers)), np.nan)
    for r in changes:
        heat[row_keys.index((r['group'], r['component'], r['kind'])), layers.index(r['layer'])] = r['relative_l2'] if r['relative_l2'] is not None else np.nan
    fig, ax = plt.subplots(figsize=(max(8, len(layers)*.7), max(4, len(row_keys)*.36)))
    cmap = plt.get_cmap('YlOrRd').copy(); cmap.set_bad('#dddddd')
    im = ax.imshow(heat*100, cmap=cmap, vmin=0, vmax=max(1, float(np.nanmax(heat*100))), aspect='auto')
    if heat.size < 400:
        for (r,c), v in np.ndenumerate(heat):
            if np.isfinite(v): ax.text(c,r,f'{v*100:.1f}',ha='center',va='center',fontsize=7, color='white' if v > np.nanmax(heat)*.6 else 'black')
    ax.set(xticks=range(len(layers)), xticklabels=layers, yticks=range(len(row_keys)),
           yticklabels=[f'{g} | {c.replace("_cache", "")} | {k}' for g,c,k in row_keys],
           xlabel='Layer (gray = no tensor at this layer)', title='Measured KV-cache changes • model weights unchanged\n' +
           ('No edit selected' if report['selected_spec'] is None else
            f"{report['selected_spec']['operation']} × {report['selected_spec'].get('factor', 1)} | selected tensors measured below"))
    fig.colorbar(im, ax=ax, label='100 × ||selected − baseline||₂ / ||baseline||₂ (%)')
    fig.tight_layout(); save(fig, 'cache_changes')
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report', required=True, help='JSON from either experiment script with --mode both')
    p.add_argument('--output-dir', default=None)
    args = p.parse_args()
    try:
        out = plot_report(args.report, args.output_dir or str(Path(args.report).with_suffix('')) + '-plots')
    except ValueError as exc:
        p.error(str(exc))
    print(f'Plots (PNG/SVG) and CSV tables saved to {out}')


if __name__ == '__main__':
    main()
