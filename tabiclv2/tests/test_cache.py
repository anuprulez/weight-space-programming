import unittest
from types import SimpleNamespace

try:
    import torch
except ImportError:
    torch = None
from kvprogram.cache import edit, describe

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

    def test_invalid_or_unmatched(self):
        for spec in ({'operation': 'scale', 'factor': 9}, {'operation': 'scale', 'layers': [99]}, {'operation': 'scale', 'extra': 1}):
            with self.assertRaises(ValueError): edit(self.cache(), spec)

if __name__ == '__main__': unittest.main()
