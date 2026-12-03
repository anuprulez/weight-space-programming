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


def setup(args):
    import numpy as np
    from sklearn.model_selection import train_test_split
    from tabicl import TabICLClassifier, TabICLRegressor
    x, y = load_data(args.task, args.csv, args.target)
    ids = np.arange(len(y))
    stratify = y if args.task == 'classification' else None
    train, test = train_test_split(ids, test_size=.2, random_state=args.seed, stratify=stratify)
    train, val = train_test_split(train, test_size=.25, random_state=args.seed, stratify=y[train] if stratify is not None else None)
    cls = TabICLClassifier if args.task == 'classification' else TabICLRegressor
    kwargs = dict(kv_cache=True, n_estimators=args.estimators, random_state=args.seed, device=args.device,
                  allow_auto_download=args.download)
    if args.checkpoint:
        if not Path(args.checkpoint).is_file():
            raise FileNotFoundError(f'Checkpoint not found: {args.checkpoint}')
        kwargs['model_path'] = args.checkpoint
    model = cls(**kwargs).fit(subset(x, train), y[train])
    return model, (subset(x, val), y[val]), (subset(x, test), y[test]), {'train': len(train), 'validation': len(val), 'test': len(test)}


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


def utility(task, metrics):
    return metrics['accuracy'] if task == 'classification' else -metrics['rmse']


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
