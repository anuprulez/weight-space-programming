#!/usr/bin/env python3
import argparse
import json
from importlib.metadata import version
from kvprogram.cache import describe, edit
from kvprogram.experiment import setup, evaluate, utility, checkpoint_info, write_json


def parser():
    p = argparse.ArgumentParser(description='Compare original and validation-selected edited TabICL KV caches')
    p.add_argument('--task', choices=['classification', 'regression'], required=True)
    p.add_argument('--csv'); p.add_argument('--target'); p.add_argument('--checkpoint')
    p.add_argument('--download', action='store_true', help='Allow TabICL to download its default checkpoint')
    p.add_argument('--device', default='cpu'); p.add_argument('--estimators', type=int, default=2)
    p.add_argument('--seed', type=int, default=42); p.add_argument('--specs', help='JSON array of candidate edit specs')
    p.add_argument('--output', default='results/report.json')
    return p


def run(args, proposal=None):
    model, val, test, sizes = setup(args)
    baseline = model.model_kv_cache_
    summary = describe(baseline)
    val_base = evaluate(model, val, args.task, baseline)
    if proposal is not None:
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
    original_test = evaluate(model, test, args.task, baseline)
    edited_test = evaluate(model, test, args.task, edit(baseline, best)) if best else original_test.copy()
    report = {'task': args.task, 'dataset': args.csv or ('sklearn breast_cancer' if args.task == 'classification' else 'sklearn diabetes'),
              'target': args.target, 'seed': args.seed, 'sizes': sizes, 'estimators': args.estimators,
              'tabicl_version': version('tabicl'), 'checkpoint': checkpoint_info(model), 'cache_summary': summary,
              'baseline_validation': val_base, 'trials': trials, 'selected_spec': best,
              'baseline_test': original_test, 'selected_test': edited_test,
              'test_delta': {k: edited_test[k] - original_test[k] for k in original_test}}
    write_json(args.output, report)
    print(json.dumps({k: report[k] for k in ('selected_spec', 'baseline_test', 'selected_test', 'test_delta')}, indent=2))
    return report

if __name__ == '__main__':
    run(parser().parse_args())
