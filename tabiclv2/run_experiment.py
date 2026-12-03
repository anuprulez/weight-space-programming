#!/usr/bin/env python3
import argparse
import json
from importlib.metadata import version
from kvprogram.cache import describe, edit
from kvprogram.experiment import setup, evaluate, utility, checkpoint_info, write_json, evaluate_test_modes


def parser():
    p = argparse.ArgumentParser(description='Compare original and validation-selected edited TabICL KV caches')
    p.add_argument('--task', choices=['classification', 'regression'], required=True)
    p.add_argument('--mode', choices=['baseline', 'kvcache', 'both'], default='both',
                   help='Run baseline only, validation-selected KV cache only, or compare both (default)')
    p.add_argument('--csv'); p.add_argument('--target'); p.add_argument('--checkpoint')
    p.add_argument('--data-dir', help='Classification directory containing train.tabular and test.tabular (TSV)')
    p.add_argument('--builtin', action='store_true', help='Use the bundled sklearn demo dataset')
    p.add_argument('--max-features', type=int, help='Top context-variance features; default 500 for local classification, all otherwise; 0 keeps all')
    p.add_argument('--download', action='store_true', help='Allow TabICL to download its default checkpoint')
    p.add_argument('--device', default='cpu'); p.add_argument('--estimators', type=int, default=2)
    p.add_argument('--seed', type=int, default=42); p.add_argument('--specs', help='JSON array of candidate edit specs')
    p.add_argument('--plot-dir', help='Save comparison PNG/SVG plots and CSV tables (classification --mode both only)')
    p.add_argument('--output', default='results/report.json')
    return p


def run(args, proposal=None):
    if args.plot_dir and (args.task != 'classification' or args.mode != 'both'):
        raise ValueError('--plot-dir requires --task classification --mode both')
    model, val, test, sizes = setup(args)
    baseline = model.model_kv_cache_
    summary = describe(baseline)
    val_base = evaluate(model, val, args.task, baseline)
    if args.mode == 'baseline':
        candidates = []
    elif proposal is not None:
        candidates = proposal(summary, val_base)
    elif args.specs:
        with open(args.specs) as f: candidates = json.load(f)
    else:
        candidates = [{'operation': 'center_scale', 'factor': f, 'component': 'icl_cache', 'kind': 'value'} for f in (.8, .9, 1.1, 1.2)]
    if not isinstance(candidates, list) or len(candidates) > 20:
        raise ValueError('Candidates must be a JSON array with at most 20 entries')
    trials, best, best_score = [], None, utility(args.task, val_base)
    for spec in candidates:
        try:
            metrics = evaluate(model, val, args.task, edit(baseline, spec))
            trials.append({'spec': spec, 'validation': metrics})
            if utility(args.task, metrics) > best_score:
                best, best_score = spec, utility(args.task, metrics)
        except (ValueError, RuntimeError) as exc:
            trials.append({'spec': spec, 'error': str(exc)})
    test_metrics = evaluate_test_modes(model, test, args.task, baseline, best, args.mode, collect_details=args.task == 'classification')
    report = {'mode': args.mode, 'task': args.task, 'dataset': model.experiment_data_['source'], 'data': model.experiment_data_,
              'target': model.experiment_data_['target'], 'seed': args.seed, 'sizes': sizes, 'estimators': args.estimators,
              'tabicl_version': version('tabicl'), 'checkpoint': checkpoint_info(model), 'cache_summary': summary,
              'baseline_validation': val_base, 'trials': trials, 'selected_spec': best,
              **test_metrics}
    write_json(args.output, report)
    print(json.dumps({k: report[k] for k in ('mode', 'selected_spec', 'baseline_test', 'selected_test', 'test_delta')}, indent=2))
    if args.plot_dir:
        from plot_comparison import plot_report
        plot_report(args.output, args.plot_dir)
        print(f'Comparison plots saved to {args.plot_dir}')
    return report

if __name__ == '__main__':
    run(parser().parse_args())
