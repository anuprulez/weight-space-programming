import io
import urllib.error
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from agent import call_model
from kvprogram.config import load_env
from kvprogram.session import Session


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.model = type('Model', (), {'model_kv_cache_': 'original'})()
        self.session = Session(self.model, None, 'classification', [{'layer': 0}], {'accuracy': .7})

    def test_check_then_submit_and_close(self):
        spec = {'operation': 'scale', 'factor': .9}
        with patch('kvprogram.session.edit', return_value='edited') as edit, patch('kvprogram.session.evaluate', return_value={'accuracy': .8}):
            check = self.session.action({'action': 'check', 'hypothesis': 'h', 'expected_effect': 'e', 'spec': spec})
            self.assertEqual(check['candidate_id'], 1)
            edit.assert_called_once_with('original', spec)
        self.session.action({'action': 'submit', 'candidate_id': 1, 'reason': 'better validation'})
        self.assertEqual(self.session.selected, spec)
        with self.assertRaises(ValueError): self.session.action({'action': 'status'})

    def test_invalid_submit_and_baseline(self):
        with self.assertRaises(ValueError): self.session.action({'action': 'submit', 'candidate_id': 1, 'reason': 'untested'})
        with self.assertRaises(ValueError): self.session.action({'action': 'check', 'hypothesis': '', 'expected_effect': 'e', 'spec': {}})
        self.session.action({'action': 'submit', 'candidate_id': 0, 'reason': 'no improvement'})
        self.assertIsNone(self.session.selected)

    def test_env_precedence(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {'TEST_AGENT_KEY': 'process'}, clear=True):
            path = Path(d) / '.env'
            path.write_text('TEST_AGENT_KEY=file\nTEST_AGENT_MODEL="model name"\n')
            load_env(path)
            self.assertEqual(os.environ['TEST_AGENT_KEY'], 'process')
            self.assertEqual(os.environ['TEST_AGENT_MODEL'], 'model name')

    def test_http_error_shows_server_detail_and_model_hint(self):
        error = urllib.error.HTTPError('https://example/api/chat/completions', 400,
                                       'Bad Request', {}, io.BytesIO(b'{"detail":"Model not found"}'))
        with patch('agent.urllib.request.urlopen', side_effect=error):
            with self.assertRaisesRegex(RuntimeError, 'HTTP 400: Model not found.*exact ID'):
                call_model('https://example/api', 'secret', 'invalid', [])

    def test_http_error_redacts_api_key(self):
        error = urllib.error.HTTPError('https://example/api/chat/completions', 401,
                                       'Unauthorized', {}, io.BytesIO(b'{"error":{"message":"Invalid key secret-key"}}'))
        with patch('agent.urllib.request.urlopen', side_effect=error):
            with self.assertRaises(RuntimeError) as caught:
                call_model('https://example/api', 'secret-key', 'model', [])
        self.assertIn('[REDACTED]', str(caught.exception))
        self.assertNotIn('secret-key', str(caught.exception))

    def test_http_endpoint(self):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.server.received = (self.path, self.headers.get('Authorization'), json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                response = json.dumps({'choices': [{'message': {'content': '{"action":"inspect"}'}}]}).encode()
                self.send_response(200); self.send_header('Content-Length', str(len(response))); self.end_headers(); self.wfile.write(response)
            def log_message(self, *args): pass
        server = HTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.handle_request); thread.start()
        try:
            output = call_model(f'http://127.0.0.1:{server.server_port}/v1', 'secret', 'test-model', [{'role': 'user', 'content': 'hello'}])
            thread.join(timeout=3)
            self.assertEqual(json.loads(output)['action'], 'inspect')
            self.assertEqual(server.received[0:2], ('/v1/chat/completions', 'Bearer secret'))
            self.assertEqual(server.received[2]['model'], 'test-model')
        finally:
            server.server_close()

if __name__ == '__main__': unittest.main()
