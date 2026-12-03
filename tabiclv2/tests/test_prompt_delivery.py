"""Verify instructions actually sent to the model match the saved experiment record."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import agent


class PromptDeliveryTests(unittest.TestCase):
    def test_sent_instructions_and_context_are_recorded(self):
        model = SimpleNamespace(model_kv_cache_='original', classes_=np.array([0,1]),
                                predict=lambda x: np.array([0,0]),
                                experiment_data_={'source':'fixture', 'target':'label',
                                                  'original_features':4, 'used_features':2,
                                                  'selection':'context_variance'})
        sizes = {'train':8, 'validation':2, 'test':2}
        with tempfile.TemporaryDirectory() as folder:
            output = str(Path(folder)/'report.json')
            args = ['agent.py','--task','classification','--model','fixture','--base-url','http://fixture/api',
                    '--rounds','1','--output',output]
            with patch('sys.argv', args), patch('agent.load_env'), patch('agent.setup', return_value=(model,(None,np.array([0,1])),None,sizes)), patch('agent.evaluate',return_value={'accuracy':.5}), patch('agent.describe',return_value=[]), patch('agent.checkpoint_info',return_value={}), patch('agent.version',return_value='2.2.0'), patch('agent.evaluate_test_modes',return_value={'baseline_test':{'accuracy':.5},'selected_test':{'accuracy':.5},'test_delta':{'accuracy':0}}), patch('agent.call_model',return_value='{"action":"submit","candidate_id":0,"reason":"One action available"}') as call, patch('builtins.print'):
                agent.main()
                messages = call.call_args.args[3]
            report = json.loads(Path(output).read_text())
            progress = json.loads(Path(output).with_suffix('.progress.json').read_text())
            self.assertEqual(messages[0]['content'], report['prompt']['system_prompt'])
            context = json.loads(messages[1]['content'])['experiment_context']
            self.assertEqual(context, report['prompt']['experiment_context'])
            self.assertEqual(context['sizes'], sizes)
            self.assertNotIn('baseline_test', context)
            self.assertEqual(progress['prompt'], report['prompt'])
            self.assertEqual(report['submission'], 'baseline')
            self.assertEqual([x['path'] for x in report['prompt']['files']],
                             ['prompts/agent_system.txt','prompts/rules_kv.md','prompts/classification.md'])


if __name__ == '__main__':
    unittest.main()
