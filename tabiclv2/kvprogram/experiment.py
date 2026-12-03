"""Train-context / validation / held-out test evaluation for cache interventions."""
import hashlib
import json
from pathlib import Path


def score(task, y, prediction):
    from sklearn.metrics import accuracy_score, mean_squared_error, mean_absolute_error, r2_score
    if task == 'classification':
        return {'accuracy': float(accuracy_score(y, prediction))}
    return {'rmse': float(mean_squared_error(y, prediction) ** .5),
            'mae': float(mean_absolute_error(y, prediction)), 'r2': float(r2_score(y, prediction))}


def load_data(task, csv, target):
    if csv:
        import pandas as pd
        df = pd.read_csv(csv)
        if not target or target not in df:
            raise ValueError('--target must name a CSV column')
        if df[target].isna().any():
            raise ValueError('Target contains missing values')
        return df.drop(columns=[target]), df[target].to_numpy()
    from sklearn.datasets import load_breast_cancer, load_diabetes
    data = load_breast_cancer() if task == 'classification' else load_diabetes()
    return data.data, data.target


def subset(x, idx):
    return x.iloc[idx] if hasattr(x, 'iloc') else x[idx]


def prepare_data(args):
    """Keep a supplied test partition isolated from splitting and feature selection."""
    import numpy as np
    from sklearn.model_selection import train_test_split
    data_dir = getattr(args, 'data_dir', None)
    if data_dir and (args.csv or getattr(args, 'builtin', False)):
        raise ValueError('--data-dir cannot be combined with --csv or --builtin')
    if args.csv and getattr(args, 'builtin', False):
        raise ValueError('--csv cannot be combined with --builtin')
    if data_dir and args.task != 'classification':
        raise ValueError('--data-dir is supported for classification only')
    local = args.task == 'classification' and not args.csv and not getattr(args, 'builtin', False)
    target = args.target
    if local:
        import pandas as pd
        folder = Path(data_dir) if data_dir else Path(__file__).resolve().parents[1] / 'data' / 'classification'
        target = target or 'label'
        frames = [pd.read_csv(folder / name, sep='\t') for name in ('train.tabular', 'test.tabular')]
        for frame in frames:
            if target not in frame or frame[target].isna().any():
                raise ValueError(f'Both tabular files must contain a non-missing target column: {target}')
        x, y = frames[0].drop(columns=[target]), frames[0][target].to_numpy()
        xt, yt = frames[1].drop(columns=[target]), frames[1][target].to_numpy()
        if set(x.columns) != set(xt.columns):
            raise ValueError('Training and test feature columns differ')
        xt = xt.loc[:, x.columns]
        if not set(yt).issubset(set(y)):
            raise ValueError('Test labels include classes absent from training')
        source = {'train': str(folder / 'train.tabular'), 'test': str(folder / 'test.tabular')}
    else:
        x, y = load_data(args.task, args.csv, target)
        ids, test = train_test_split(np.arange(len(y)), test_size=.2, random_state=args.seed,
                                     stratify=y if args.task == 'classification' else None)
        xt, yt = subset(x, test), y[test]
        x, y = subset(x, ids), y[ids]
        source = args.csv or ('sklearn breast_cancer' if args.task == 'classification' else 'sklearn diabetes')
    train, val = train_test_split(np.arange(len(y)), test_size=.25, random_state=args.seed,
                                  stratify=y if args.task == 'classification' else None)
    xc, yc = subset(x, train), y[train]
    xv, yv = subset(x, val), y[val]
    original_features = x.shape[1]
    limit = getattr(args, 'max_features', None)
    if limit is None:
        limit = 500 if local else 0
    if limit < 0:
        raise ValueError('--max-features must be non-negative (0 keeps all)')
    selected = None
    if limit and original_features > limit:
        # Fit an unsupervised selector on context rows only, never validation/test.
        values = np.asarray(xc, dtype=float)
        variance = np.nanvar(values, axis=0)
        chosen = np.argsort(-np.nan_to_num(variance, nan=-np.inf), kind='stable')[:limit]
        selected = [str(x.columns[i]) if hasattr(x, 'columns') else int(i) for i in chosen]
        def columns(frame):
            return frame.iloc[:, chosen] if hasattr(frame, 'iloc') else frame[:, chosen]
        xc, xv, xt = columns(xc), columns(xv), columns(xt)
    info = {'source': source, 'target': target, 'original_features': original_features,
            'used_features': xc.shape[1], 'selection': 'context_variance' if selected else None,
            'selected_features': selected, 'validation_fraction_of_training': .25}
    return (xc, yc), (xv, yv), (xt, yt), info


def setup(args):
    from tabicl import TabICLClassifier, TabICLRegressor
    context, val, test, info = prepare_data(args)
    cls = TabICLClassifier if args.task == 'classification' else TabICLRegressor
    kwargs = dict(kv_cache=True, n_estimators=args.estimators, random_state=args.seed, device=args.device,
                  allow_auto_download=args.download)
    if args.checkpoint:
        if not Path(args.checkpoint).is_file():
            raise FileNotFoundError(f'Checkpoint not found: {args.checkpoint}')
        kwargs['model_path'] = args.checkpoint
    model = cls(**kwargs).fit(*context)
    model.experiment_data_ = info
    return model, val, test, {'train': len(context[1]), 'validation': len(val[1]), 'test': len(test[1])}


def checkpoint_info(model):
    path = Path(model.model_path_)
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return {'path': str(path), 'sha256': h.hexdigest()}


def evaluate(model, split, task, caches):
    original = model.model_kv_cache_
    try:
        model.model_kv_cache_ = caches
        return score(task, split[1], model.predict(split[0]))
    finally:
        model.model_kv_cache_ = original


def evaluate_test_modes(model, test, task, baseline, selected_spec, mode, collect_details=False):
    """Score only requested test paths, optionally saving probability and cache diagnostics."""
    from kvprogram.cache import edit, changes
    details = {}
    def measure(cache, name):
        if collect_details and task == 'classification':
            from kvprogram.classification import classification_result
            metrics, details[name] = classification_result(model, test, cache)
            return metrics
        return evaluate(model, test, task, cache)
    original = measure(baseline, 'baseline') if mode in ('baseline', 'both') else None
    selected = None
    edited = baseline
    if mode in ('kvcache', 'both'):
        edited = edit(baseline, selected_spec) if selected_spec else baseline
        if selected_spec or original is None:
            selected = measure(edited, 'selected')
        else:
            selected = original.copy()
            if 'baseline' in details:
                details['selected'] = details['baseline']
    delta = {k: selected[k] - original[k] if selected[k] is not None and original[k] is not None else None
             for k in original} if original is not None and selected is not None else None
    result = {'baseline_test': original, 'selected_test': selected, 'test_delta': delta}
    if collect_details:
        result['classification_details'] = details
        result['cache_changes'] = changes(baseline, edited)
        result['weights_updated'] = False
    return result


def utility(task, metrics):
    return metrics['accuracy'] if task == 'classification' else -metrics['rmse']


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
