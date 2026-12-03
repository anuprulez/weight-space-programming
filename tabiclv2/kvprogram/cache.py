"""Conservative, reversible edits to TabICL's fitted KV cache."""
import copy
import math


def entries(caches):
    if not caches:
        raise ValueError('No KV cache found; fit with kv_cache=True')
    found = 0
    for name, cache in caches.items():
        if getattr(cache, 'row_repr', None) is not None:
            raise ValueError('Representation cache is not a KV cache')
        for component in ('col_cache', 'icl_cache'):
            sub = getattr(cache, component, None)
            if sub is None or not hasattr(sub, 'kv'):
                raise ValueError(f'Unsupported TabICL cache structure: {component}')
            for layer, entry in sub.kv.items():
                for kind in ('key', 'value'):
                    tensor = getattr(entry, kind, None)
                    if tensor is not None:
                        found += 1
                        yield str(name), component, layer, kind, entry, tensor
    if not found:
        raise ValueError('KV cache has no tensors')


def describe(caches):
    result = []
    for name, component, layer, kind, _, t in entries(caches):
        x = t.detach().float()
        result.append(dict(group=name, component=component, layer=layer, kind=kind,
                           shape=list(t.shape), mean=x.mean().item(), std=x.std(unbiased=False).item(),
                           rms=x.square().mean().sqrt().item()))
    return result


def edit(caches, spec):
    """Return a deep-copied cache, changing only selected K/V tensors.

    center_scale scales deviation from the sequence-axis mean; scale multiplies
    the entire tensor. Layer and group selectors may be omitted to select all.
    """
    import torch
    allowed = {'operation', 'factor', 'component', 'kind', 'layers', 'groups'}
    if set(spec) - allowed:
        raise ValueError('Unknown edit fields: ' + str(set(spec) - allowed))
    op = spec.get('operation')
    if op not in ('identity', 'scale', 'center_scale'):
        raise ValueError('Unknown operation')
    factor = spec.get('factor', 1.0)
    if isinstance(factor, bool) or not isinstance(factor, (float, int)) or not math.isfinite(factor) or not 0.5 <= factor <= 1.5:
        raise ValueError('factor must be finite and between 0.5 and 1.5')
    if spec.get('component', 'icl_cache') not in ('icl_cache', 'col_cache') or spec.get('kind', 'value') not in ('key', 'value'):
        raise ValueError('Invalid component or kind')
    for key in ('layers', 'groups'):
        if key in spec and (not isinstance(spec[key], list) or not spec[key]):
            raise ValueError(f'{key} must be a nonempty list')
    result = copy.deepcopy(caches)
    count = 0
    for name, component, layer, kind, entry, t in entries(result):
        if component != spec.get('component', 'icl_cache') or kind != spec.get('kind', 'value'):
            continue
        if 'layers' in spec and layer not in spec['layers'] or 'groups' in spec and name not in spec['groups']:
            continue
        if not torch.isfinite(t).all():
            raise ValueError('Non-finite cache tensor')
        if op == 'scale':
            new = t * factor
        elif op == 'center_scale':
            mean = t.mean(dim=-2, keepdim=True)
            new = mean + factor * (t - mean)
        else:
            new = t
        if not torch.isfinite(new).all():
            raise ValueError('Edit produced non-finite cache tensor')
        setattr(entry, kind, new)
        count += 1
    if not count:
        raise ValueError('Edit selected no cache tensors')
    return result


def changes(original, selected):
    """Measure actual tensor changes without saving the fitted cache itself."""
    before = {(n, c, l, k): t for n, c, l, k, _, t in entries(original)}
    rows = []
    for name, component, layer, kind, _, after in entries(selected):
        old = before[(name, component, layer, kind)].detach().float()
        new = after.detach().float()
        delta = new - old
        old_norm = old.norm().item()
        delta_norm = delta.norm().item()
        rows.append({'group': name, 'component': component, 'layer': layer, 'kind': kind,
                     'shape': list(old.shape), 'elements': old.numel(),
                     'changed_elements': int((delta != 0).sum().item()),
                     'delta_l2': delta_norm, 'original_l2': old_norm,
                     'relative_l2': delta_norm / old_norm if old_norm else (0.0 if not delta_norm else None),
                     'max_abs_change': delta.abs().max().item()})
    return rows
