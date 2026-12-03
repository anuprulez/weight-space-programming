import tempfile
import unittest
from pathlib import Path

import pandas as pd

from kvprogram.experiment import prepare_data
from run_experiment import parser


class DataTests(unittest.TestCase):
    def test_external_test_is_preserved_and_selection_uses_context_only(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pd.DataFrame({'gene': range(40), 'test_only': [0]*40,
                          'label': [0, 1]*20}).to_csv(root/'train.tabular', sep='\t', index=False)
            # Different order and extreme test variance must not influence selection.
            pd.DataFrame({'label': [1, 0], 'test_only': [-1e9, 1e9],
                          'gene': [100, 101]}).to_csv(root/'test.tabular', sep='\t', index=False)
            args = parser().parse_args(['--task', 'classification', '--data-dir', folder,
                                        '--max-features', '1'])
            context, val, test, info = prepare_data(args)
            self.assertEqual((len(context[1]), len(val[1]), len(test[1])), (30, 10, 2))
            self.assertEqual(info['selected_features'], ['gene'])
            self.assertEqual(test[0]['gene'].tolist(), [100, 101])
            self.assertEqual(test[1].tolist(), [1, 0])
            self.assertFalse(set(context[0].index) & set(val[0].index))
            args.csv = 'other.csv'
            with self.assertRaises(ValueError):
                prepare_data(args)

    def test_builtin_remains_available(self):
        args = parser().parse_args(['--task', 'classification', '--builtin'])
        context, val, test, info = prepare_data(args)
        self.assertEqual(sum(len(s[1]) for s in (context, val, test)), 569)
        self.assertEqual(info['used_features'], 30)


if __name__ == '__main__':
    unittest.main()
