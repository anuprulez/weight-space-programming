import unittest
from types import SimpleNamespace

try:
    import torch
except ImportError:
    torch = None
from kvprogram.cache import edit, describe, changes

@unittest.skipIf(torch is None, 'PyTorch is not installed')
class CacheTests(unittest.TestCase):
    def cache(self):
        e = SimpleNamespace(key=torch.ones(1, 1, 3, 2), value=torch.tensor([[[[1., 2.], [3., 4.], [5., 6.]]]]))
        sub = SimpleNamespace(kv={0: e})
        return {'none': SimpleNamespace(col_cache=SimpleNamespace(kv={}), icl_cache=sub, row_repr=None)}

    def test_edit_isolated_and_centered(self):
        original = self.cache()
        updated = edit(original, {'operation': 'center_scale', 'factor': .5})
        a, b = original['none'].icl_cache.kv[0].value, updated['none'].icl_cache.kv[0].value
        self.assertTrue(torch.equal(a, self.cache()['none'].icl_cache.kv[0].value))
        self.assertTrue(torch.allclose(a.mean(-2), b.mean(-2)))
        self.assertFalse(torch.equal(a, b))
        self.assertEqual(len(describe(updated)), 2)

    def test_changes_measure_modified_tensors(self):
        original = self.cache()
        updated = edit(original, {'operation': 'scale', 'factor': .8})
        rows = changes(original, updated)
        key = next(r for r in rows if r['kind'] == 'key')
        value = next(r for r in rows if r['kind'] == 'value')
        self.assertEqual(key['changed_elements'], 0)
        self.assertEqual(key['relative_l2'], 0)
        self.assertEqual(value['changed_elements'], value['elements'])
        self.assertAlmostEqual(value['relative_l2'], .2, places=6)
        self.assertAlmostEqual(value['max_abs_change'], 1.2, places=6)

    def test_key_scaling_and_center_scaling_are_attention_equivalent(self):
        # Shared key offsets cancel in softmax; these are not distinct mechanism controls.
        original = self.cache()
        original['none'].icl_cache.kv[0].key = torch.tensor([[[[1.,2.],[3.,1.],[2.,4.]]]])
        scaled = edit(original, {'operation':'scale', 'factor':.8, 'kind':'key'})
        centered = edit(original, {'operation':'center_scale', 'factor':.8, 'kind':'key'})
        q = torch.tensor([[[[.3,.7],[.9,-.2]]]])
        outputs = []
        for cache in (scaled, centered):
            entry = cache['none'].icl_cache.kv[0]
            outputs.append(torch.nn.functional.scaled_dot_product_attention(q, entry.key, entry.value))
        self.assertFalse(torch.equal(scaled['none'].icl_cache.kv[0].key, centered['none'].icl_cache.kv[0].key))
        self.assertTrue(torch.allclose(outputs[0], outputs[1], atol=1e-6))

    def test_invalid_or_unmatched(self):
        for spec in ({'operation': 'scale', 'factor': 9}, {'operation': 'scale', 'layers': [99]}, {'operation': 'scale', 'extra': 1}):
            with self.assertRaises(ValueError): edit(self.cache(), spec)

if __name__ == '__main__': unittest.main()
