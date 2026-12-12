import pathlib
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient

# llm loads server/.env on import; never read it in these integration tests.
_path_exists = pathlib.Path.exists
with mock.patch.object(pathlib.Path, 'exists', lambda path: False if path.name == '.env' else _path_exists(path)):
    import app as app_module


class GatewayIntegrationTest(unittest.TestCase):
    def setUp(self):
        app_module.DOCS.clear()
        self.client = TestClient(app_module.app)

    def test_gateway_error_does_not_leak_internal_details(self):
        with mock.patch.object(app_module.guard, 'enabled', return_value=True), \
             mock.patch.object(app_module.guard, 'screen_document', side_effect=app_module.guard.GuardUnavailable('secret internal URL')), \
             mock.patch.object(app_module, 'extract_text', return_value='word ' * 60):
            result = self.client.post('/upload', files={'file': ('test.txt', b'content', 'text/plain')})
        self.assertEqual(result.status_code, 503)
        self.assertNotIn('secret internal URL', result.text)
        self.assertEqual(app_module.DOCS, {})

    def test_verified_upload_and_redacted_question_reach_only_clean_data(self):
        clean = 'safe text ' * 30
        with mock.patch.object(app_module.guard, 'enabled', return_value=True), \
             mock.patch.object(app_module, 'extract_text', return_value='original text ' * 30), \
             mock.patch.object(app_module.guard, 'screen_document', return_value=(clean, {'scanned': 2, 'quarantined': 1})), \
             mock.patch.object(app_module.guard, 'screen_question', return_value={'blocked': False, 'clean_message': 'redacted'}), \
             mock.patch.object(app_module, 'DocIndex', return_value=object()) as index, \
             mock.patch.object(app_module, 'answer', return_value={'answer': 'ok'}) as answer, \
             mock.patch.object(app_module, 'summarize', return_value={'summary': 'ok'}) as summarize:
            upload = self.client.post('/upload', files={'file': ('doc.txt', b'x', 'text/plain')})
            self.assertEqual(upload.status_code, 200)
            doc_id = upload.json()['id']
            self.assertEqual(self.client.post(f'/docs/{doc_id}/summarize').status_code, 200)
            self.assertEqual(self.client.post(f'/docs/{doc_id}/index').status_code, 200)
            self.assertEqual(self.client.post(f'/docs/{doc_id}/ask', json={'question': 'private'}).status_code, 200)
            self.assertEqual(self.client.post(f'/docs/{doc_id}/summarize_prompt', params={'variant': next(iter(app_module.PROMPTS))}).status_code, 200)
            self.assertEqual(index.call_args.args[0], clean)
            self.assertEqual(answer.call_args.args[1], 'redacted')
            self.assertTrue(all(call.args[0] == clean for call in summarize.call_args_list))

    def test_blocked_question_never_reaches_index_or_answer(self):
        app_module.DOCS['verified'] = {'name': 'doc', 'text': 'x', 'summaries': {}, 'index': None, 'guard_verified': True}
        verdict = {'blocked': True, 'reason': 'blocked', 'layer': 'policy'}
        with mock.patch.object(app_module.guard, 'enabled', return_value=True), \
             mock.patch.object(app_module.guard, 'screen_question', return_value=verdict), \
             mock.patch.object(app_module, 'DocIndex') as index, \
             mock.patch.object(app_module, 'answer') as answer:
            result = self.client.post('/docs/verified/ask', json={'question': 'malicious'})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json(), {'answer': 'blocked', 'grounded': False, 'blocked': True, 'layer': 'policy', 'sources': []})
        index.assert_not_called()
        answer.assert_not_called()
        self.assertNotIn('chat', app_module.DOCS['verified'])

    def test_skipped_document_scan_fails_closed(self):
        with mock.patch.object(app_module.guard, 'enabled', return_value=True), \
             mock.patch.object(app_module, 'extract_text', return_value='word ' * 60), \
             mock.patch.object(app_module.guard, 'screen_document', return_value=('word ' * 60, {'skipped': 'unavailable'})):
            result = self.client.post('/upload', files={'file': ('doc.txt', b'x', 'text/plain')})
        self.assertEqual(result.status_code, 503)
        self.assertEqual(app_module.DOCS, {})

    def test_question_gateway_failure_does_not_call_index_or_answer(self):
        app_module.DOCS['verified'] = {'name': 'doc', 'text': 'x', 'summaries': {}, 'index': None, 'guard_verified': True}
        with mock.patch.object(app_module.guard, 'enabled', return_value=True), \
             mock.patch.object(app_module.guard, 'screen_question', side_effect=app_module.guard.GuardUnavailable('secret')), \
             mock.patch.object(app_module, 'DocIndex') as index, \
             mock.patch.object(app_module, 'answer') as answer:
            result = self.client.post('/docs/verified/ask', json={'question': 'hi'})
        self.assertEqual(result.status_code, 503)
        self.assertNotIn('secret', result.text)
        index.assert_not_called()
        answer.assert_not_called()

    def test_unguarded_upload_and_cached_summary_remain_usable(self):
        with mock.patch.object(app_module.guard, 'enabled', return_value=False), \
             mock.patch.object(app_module, 'extract_text', return_value='word ' * 60), \
             mock.patch.object(app_module.guard, 'screen_document') as screen, \
             mock.patch.object(app_module, 'summarize', return_value={'summary': 'ok'}) as summarize:
            result = self.client.post('/upload', files={'file': ('doc.txt', b'x', 'text/plain')})
            self.assertEqual(result.status_code, 200)
            doc_id = result.json()['id']
            self.assertEqual(self.client.post(f'/docs/{doc_id}/summarize').status_code, 200)
            self.assertEqual(self.client.post(f'/docs/{doc_id}/summarize').json()['summary'], 'ok')
            screen.assert_not_called()
            summarize.assert_called_once()
        with mock.patch.object(app_module.guard, 'enabled', return_value=True):
            self.assertEqual(self.client.post(f'/docs/{doc_id}/summarize').status_code, 403)

    def test_pre_gateway_document_is_rejected_even_with_cached_results(self):
        app_module.DOCS['old'] = {'name': 'old', 'text': 'word ' * 60,
                                  'summaries': {'short': {'summary': 'cached'}},
                                  'index': object()}
        with mock.patch.object(app_module.guard, 'enabled', return_value=True), \
             mock.patch.object(app_module, 'summarize') as summarize, \
             mock.patch.object(app_module, 'answer') as answer, \
             mock.patch.object(app_module.guard, 'screen_question') as screen:
            for path, kwargs in [('/summarize', {}), ('/index', {}),
                                 ('/ask', {'json': {'question': 'hello'}}),
                                 ('/summarize_prompt', {'params': {'variant': next(iter(app_module.PROMPTS))}})]:
                with self.subTest(path=path):
                    result = self.client.post('/docs/old' + path, **kwargs)
                    self.assertEqual(result.status_code, 403)
            summarize.assert_not_called()
            answer.assert_not_called()
            screen.assert_not_called()
