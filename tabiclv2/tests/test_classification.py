import unittest
from unittest.mock import patch
import numpy as np

from kvprogram.classification import classification_result, validation_feedback
from kvprogram.session import Session


class ClassificationTests(unittest.TestCase):
    def test_class_order_metrics_and_cache_restore(self):
        class Model:
            classes_ = np.array(['b', 'a', 'c'])
            model_kv_cache_ = 'original'
            def predict_proba(self, x):
                assert self.model_kv_cache_ == 'edited'
                return np.array([[.8,.1,.1], [.1,.8,.1], [.1,.2,.7], [.7,.2,.1]])
        model = Model()
        metrics, details = classification_result(model, (None, np.array(['b','a','c','a'])), 'edited')
        self.assertEqual(model.model_kv_cache_, 'original')
        self.assertEqual(metrics['accuracy'], .75)
        self.assertEqual(details['y_pred'], ['b','a','c','b'])
        self.assertEqual(details['classes'], ['b','a','c'])
        self.assertAlmostEqual(metrics['precision_macro'], 5/6)
        self.assertAlmostEqual(metrics['recall_macro'], 5/6)
        self.assertAlmostEqual(metrics['roc_auc_ovr_macro'], 23/24)

    def test_missing_test_class_has_explicit_null_auc(self):
        class Model:
            classes_ = np.array([0,1,2])
            model_kv_cache_ = 'original'
            def predict_proba(self, x):
                return np.array([[.8,.1,.1],[.1,.8,.1]])
        metrics, details = classification_result(Model(), (None, np.array([0,1])), 'edited')
        self.assertIsNone(metrics['roc_auc_ovr_macro'])
        self.assertIsNone(details['per_class'][2]['roc_auc_ovr'])
        self.assertIsNone(details['per_class'][2]['average_precision'])

    def test_inference_failure_restores_cache(self):
        class Model:
            model_kv_cache_ = 'original'
            def predict_proba(self, x):
                raise RuntimeError('failed')
        model = Model()
        with self.assertRaises(RuntimeError):
            classification_result(model, (None, [0]), 'edited')
        self.assertEqual(model.model_kv_cache_, 'original')

    def test_validation_feedback_counts_fixes_and_harms(self):
        class Model:
            classes_ = np.array([0, 1])
            model_kv_cache_ = 'original'
            def predict(self, x):
                return np.array([0, 0, 0, 1])
        model = Model()
        metrics, feedback, predicted = validation_feedback(
            model, (None, np.array([0,0,1,1])), 'edited', np.array([1,0,1,1]))
        self.assertEqual(metrics['accuracy'], .75)
        self.assertEqual((feedback['fixed'], feedback['harmed'], feedback['remaining_errors']), (1,1,1))
        self.assertEqual(feedback['confusion_matrix'], [[2,0],[1,1]])
        self.assertEqual(model.model_kv_cache_, 'original')
        self.assertNotIn('y_true', feedback)
        self.assertNotIn('y_pred', feedback)

    def test_session_exposes_validation_errors_and_preserves_selection_rule(self):
        class Model:
            classes_ = np.array([0,1])
            model_kv_cache_ = 'original'
            def predict(self, x):
                return np.array([1,0,1,1]) if self.model_kv_cache_ == 'original' else np.array([0,0,1,1])
        model = Model()
        session = Session(model, (None, np.array([0,0,1,1])), 'classification', [], {'accuracy': .75}, error_feedback=True)
        self.assertEqual(session.action({'action':'inspect'})['baseline_errors']['misclassified'], 1)
        with patch('kvprogram.session.edit', return_value='edited'):
            result = session.action({'action':'check', 'hypothesis':'Correct class 0 confusion',
                                     'expected_effect':'One correction, no harm', 'spec':{'operation':'scale','factor':.8}})
        self.assertEqual(result['validation_errors']['fixed'], 1)
        self.assertEqual(result['validation_errors']['harmed'], 0)
        self.assertEqual(result['validation']['accuracy'], 1)
        session.action({'action':'submit', 'candidate_id':1, 'reason':'Improved validation'})
        self.assertIsNotNone(session.selected)
        self.assertEqual(model.model_kv_cache_, 'original')


if __name__ == '__main__':
    unittest.main()
