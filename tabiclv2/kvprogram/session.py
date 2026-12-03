"""Validation-only actions exposed to the research agent."""
from kvprogram.cache import edit
from kvprogram.experiment import evaluate, utility


class Session:
    def __init__(self, model, validation, task, summary, baseline_metrics, error_feedback=False):
        self.model, self.validation, self.task = model, validation, task
        self.original = model.model_kv_cache_
        self.summary, self.baseline_metrics = summary, baseline_metrics
        self.error_feedback = error_feedback
        self.baseline_errors = None
        self.baseline_predictions = None
        if error_feedback:
            if task != 'classification':
                raise ValueError('Error feedback is classification only')
            from kvprogram.classification import validation_feedback
            _, self.baseline_errors, self.baseline_predictions = validation_feedback(model, validation, self.original)
        self.checks = []
        self.submitted = False
        self.selected = None

    def action(self, request):
        if self.submitted:
            raise ValueError('Session is already closed')
        if not isinstance(request, dict):
            raise ValueError('Response must be a JSON object')
        name = request.get('action')
        fields = {'inspect': {'action'}, 'status': {'action'},
                  'check': {'action', 'hypothesis', 'expected_effect', 'spec'},
                  'submit': {'action', 'candidate_id', 'reason'}}
        if name not in fields or set(request) != fields[name]:
            raise ValueError('Action or fields invalid; follow the action schema')
        if name == 'inspect':
            return {'cache_summary': self.summary, 'baseline_validation': self.baseline_metrics,
                    **({'baseline_errors': self.baseline_errors} if self.error_feedback else {})}
        if name == 'status':
            return {'checks': self.checks, 'baseline_validation': self.baseline_metrics,
                    **({'baseline_errors': self.baseline_errors} if self.error_feedback else {})}
        if name == 'check':
            for k in ('hypothesis', 'expected_effect'):
                if not isinstance(request[k], str) or not request[k].strip():
                    raise ValueError(f'{k} must be a non-empty string')
            if not isinstance(request['spec'], dict):
                raise ValueError('spec must be an object')
            edited = edit(self.original, request['spec'])
            errors = None
            if self.error_feedback:
                from kvprogram.classification import validation_feedback
                metrics, errors, _ = validation_feedback(self.model, self.validation, edited, self.baseline_predictions)
            else:
                metrics = evaluate(self.model, self.validation, self.task, edited)
            result = {'candidate_id': len(self.checks) + 1, 'spec': request['spec'],
                      'hypothesis': request['hypothesis'], 'expected_effect': request['expected_effect'],
                      'validation': metrics,
                      'delta_from_baseline': {k: metrics[k] - self.baseline_metrics[k] for k in metrics}}
            if errors is not None:
                result['validation_errors'] = errors
            self.checks.append(result)
            return result
        candidate_id = request['candidate_id']
        if not isinstance(request['reason'], str) or not request['reason'].strip():
            raise ValueError('reason must be a non-empty string')
        if isinstance(candidate_id, bool) or not isinstance(candidate_id, int) or not 0 <= candidate_id <= len(self.checks):
            raise ValueError('candidate_id must be 0 (baseline) or a checked candidate ID')
        if candidate_id:
            candidate = self.checks[candidate_id - 1]
            if utility(self.task, candidate['validation']) <= utility(self.task, self.baseline_metrics):
                raise ValueError('Selected candidate must improve validation; submit 0 to retain baseline')
            self.selected = candidate['spec']
        self.submitted = True
        return {'submitted': candidate_id, 'reason': request['reason']}
