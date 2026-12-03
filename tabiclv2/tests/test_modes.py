import unittest
from unittest.mock import patch

from kvprogram.experiment import evaluate_test_modes
from run_experiment import parser, run


class ModeTests(unittest.TestCase):
    def test_requested_test_paths_only(self):
        for mode, expected_calls in [('baseline', 1), ('kvcache', 1), ('both', 2)]:
            with self.subTest(mode=mode), patch('kvprogram.experiment.evaluate', side_effect=lambda m, s, t, c: {'accuracy': .7 if c == 'original' else .8}) as score, patch('kvprogram.cache.edit', return_value='edited') as edit:
                result = evaluate_test_modes(None, None, 'classification', 'original', {'factor': .9}, mode)
                self.assertEqual(score.call_count, expected_calls)
                self.assertEqual(edit.call_count, int(mode != 'baseline'))
                self.assertEqual(result['baseline_test'] is None, mode == 'kvcache')
                self.assertEqual(result['selected_test'] is None, mode == 'baseline')
                self.assertEqual(result['test_delta'] is None, mode != 'both')

    def test_no_improvement_falls_back_without_duplicate_test_scoring(self):
        for mode in ('kvcache', 'both'):
            with self.subTest(mode=mode), patch('kvprogram.experiment.evaluate', return_value={'accuracy': .7}) as score, patch('kvprogram.cache.edit') as edit:
                result = evaluate_test_modes(None, None, 'classification', 'original', None, mode)
                self.assertEqual(result['selected_test'], {'accuracy': .7})
                score.assert_called_once()
                edit.assert_not_called()

    def test_baseline_does_not_search_or_read_specs(self):
        args = parser().parse_args(['--task', 'classification', '--mode', 'baseline', '--specs', '/missing.json'])
        model = type('Model', (), {'model_kv_cache_': 'original', 'experiment_data_': {'source': 'fixture', 'target': 'label'}})()
        with patch('run_experiment.setup', return_value=(model, 'val', 'test', {})), patch('run_experiment.describe', return_value={}), patch('run_experiment.evaluate', return_value={'accuracy': .7}), patch('run_experiment.evaluate_test_modes', return_value={'baseline_test': {'accuracy': .7}, 'selected_test': None, 'test_delta': None}), patch('run_experiment.checkpoint_info', return_value={}), patch('run_experiment.version', return_value='2.2.0'), patch('run_experiment.write_json'), patch('builtins.print'):
            proposal = unittest.mock.Mock()
            report = run(args, proposal=proposal)
            proposal.assert_not_called()
            self.assertEqual(report['trials'], [])
            self.assertEqual(report['mode'], 'baseline')


if __name__ == '__main__':
    unittest.main()
