import json
import pathlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import sys
import unittest
from unittest import mock

import httpx

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import guard


class GuardTest(unittest.TestCase):
    def test_configured_gateway_requires_authentication_even_with_fail_open(self):
        with mock.patch.dict('os.environ', {'GATEWAY_URL': 'http://gateway', 'GATEWAY_API_KEY': '', 'GATEWAY_FAIL_OPEN': '1'}, clear=True), mock.patch.object(httpx, 'post') as post:
            with self.assertRaises(guard.GuardUnavailable):
                guard.screen_question('private')
            post.assert_not_called()

    def test_disabled_mode(self):
        with mock.patch.dict('os.environ', {}, clear=True):
            self.assertFalse(guard.enabled())
            self.assertEqual(guard.screen_question('hello')['clean_message'], 'hello')
            self.assertEqual(guard.screen_document('short')[0], 'short')

    def test_coverage_overlap_and_hard_cuts(self):
        text = 'tiny! x? ' + 'A' * 1700 + ' end. More. ' + '😀' * 500
        spans = guard.split_spans(text)
        covered = set()
        for a, b in spans:
            self.assertLessEqual(b - a, 400)
            covered.update(range(a, b))
        self.assertTrue(all(i in covered for i, c in enumerate(text) if not c.isspace()))
        self.assertTrue(all(spans[i][0] < spans[i-1][1] for i in range(1, len(spans))))

    def test_malformed_message_fails_closed(self):
        response = httpx.Response(200, json={}, request=httpx.Request('POST', 'http://gateway'))
        with mock.patch.dict('os.environ', {'GATEWAY_URL': 'http://gateway', 'GATEWAY_API_KEY': 'synthetic'}, clear=True), mock.patch.object(httpx, 'post', return_value=response):
            with self.assertRaises(guard.GuardUnavailable):
                guard.screen_question('secret')

    def test_quarantine_union(self):
        text = 'a' * 300 + 'UNIQUE' + 'b' * 794
        def post(url, json, **kwargs):
            self.assertEqual(kwargs['headers']['X-API-Key'], 'synthetic')
            passages = json['passages']
            bad = [i for i, p in enumerate(passages) if 'UNIQUE' in p]
            data = {'scanned': len(passages), 'flagged': len(bad), 'quarantined': bad,
                    'results': [{'index': i, 'score': .9 if i in bad else .1, 'flagged': i in bad} for i in range(len(passages))]}
            return httpx.Response(200, json=data, request=httpx.Request('POST', url))
        spans = guard.split_spans(text)
        bad = [(a, b) for a, b in spans if 'UNIQUE' in text[a:b]]
        expected = ''.join(c for i, c in enumerate(text) if not any(a <= i < b for a, b in bad))
        with mock.patch.dict('os.environ', {'GATEWAY_URL': 'http://gateway', 'GATEWAY_API_KEY': 'synthetic'}, clear=True), mock.patch.object(httpx, 'post', side_effect=post):
            clean, info = guard.screen_document(text)
        self.assertEqual(clean, expected)
        self.assertTrue(clean)
        self.assertNotIn('preview', str(info))

    def test_bad_passage_verdict_fails_closed(self):
        data = {'scanned': 1, 'flagged': 0, 'quarantined': [], 'results': [{'index': 0, 'score': float('inf'), 'flagged': False}]}
        response = httpx.Response(200, content=b'{"scanned":1,"flagged":0,"quarantined":[],"results":[{"index":0,"score":Infinity,"flagged":false}]}', request=httpx.Request('POST', 'http://gateway'))
        with mock.patch.dict('os.environ', {'GATEWAY_URL': 'http://gateway', 'GATEWAY_API_KEY': 'synthetic'}, clear=True), mock.patch.object(httpx, 'post', return_value=response):
            with self.assertRaises(guard.GuardUnavailable):
                guard.screen_document('abc')

    def test_malformed_passage_results(self):
        good = {'scanned': 1, 'flagged': 0, 'quarantined': [], 'results': [{'index': 0, 'score': .1, 'flagged': False}]}
        cases = [{}, {**good, 'scanned': True}, {**good, 'scanned': 2},
                 {**good, 'flagged': 1, 'quarantined': [1]},
                 {**good, 'flagged': 1, 'quarantined': [0]},
                 {**good, 'results': [{'index': 1, 'score': .1, 'flagged': False}]},
                 {**good, 'results': [{'index': 0, 'score': True, 'flagged': False}]},
                 {**good, 'results': []}]
        env = {'GATEWAY_URL': 'http://gateway', 'GATEWAY_API_KEY': 'synthetic'}
        for case in cases:
            with self.subTest(case=case), mock.patch.dict('os.environ', env, clear=True), mock.patch.object(httpx, 'post', return_value=httpx.Response(200, json=case, request=httpx.Request('POST', 'http://gateway'))):
                with self.assertRaises(guard.GuardUnavailable):
                    guard.screen_document('abc')

    def test_real_http_auth_and_sanitized_failure(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_POST(self):
                self.server.received = (self.path, self.headers.get('X-API-Key'), json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                if self.headers.get('X-API-Key') != 'synthetic-key':
                    self.send_response(401)
                    self.end_headers()
                    return
                body = json.dumps({'blocked': False, 'reason': None, 'layer': None, 'clean_message': 'clean', 'redactions': {}, 'score': 0.1}).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            env = {'GATEWAY_URL': f'http://127.0.0.1:{server.server_port}', 'GATEWAY_API_KEY': 'synthetic-key'}
            with mock.patch.dict('os.environ', env, clear=True):
                self.assertEqual(guard.screen_question('private')['clean_message'], 'clean')
                self.assertEqual(server.received, ('/screen/message', 'synthetic-key', {'message': 'private'}))
            with mock.patch.dict('os.environ', {**env, 'GATEWAY_API_KEY': 'wrong', 'GATEWAY_FAIL_OPEN': '1'}, clear=True):
                with self.assertRaises(guard.GuardUnavailable) as error:
                    guard.screen_question('private')
                self.assertNotIn('private', str(error.exception))
                self.assertNotIn('wrong', str(error.exception))
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_bounded_batches_and_late_failure(self):
        import importlib.util
        path = pathlib.Path(__file__).resolve().parents[3] / 'gateway' / 'gateway' / 'sentences.py'
        if not path.exists():
            self.skipTest('gateway source unavailable')
        spec = importlib.util.spec_from_file_location('gateway_sentences_test', path)
        sentences = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sentences)
        calls = []
        def post(url, json, **kwargs):
            passages = json['passages']
            self.assertLessEqual(len(passages), 100)
            self.assertLessEqual(len(__import__('json').dumps(json, ensure_ascii=True).encode()), 65536)
            windows = sum(max(0, 2 * len(sentences.split_spans(p)) - 1) + 1 for p in passages)
            self.assertLessEqual(windows, 256)
            calls.append(passages)
            data = {'scanned': len(passages), 'flagged': 0, 'quarantined': [], 'results': [{'index': i, 'flagged': False, 'score': .1} for i in range(len(passages))]}
            return httpx.Response(200, json=data, request=httpx.Request('POST', url))
        text = ('a. b? c! ' * 2000) + '😀' * 1000
        env = {'GATEWAY_URL': 'http://gateway', 'GATEWAY_API_KEY': 'synthetic'}
        with mock.patch.dict('os.environ', env, clear=True), mock.patch.object(httpx, 'post', side_effect=post):
            self.assertEqual(guard.screen_document(text)[0], text)
        self.assertGreater(len(calls), 1)
        calls.clear()
        def late(url, json, **kwargs):
            if calls:
                return httpx.Response(503, request=httpx.Request('POST', url))
            return post(url, json, **kwargs)
        with mock.patch.dict('os.environ', env, clear=True), mock.patch.object(httpx, 'post', side_effect=late):
            with self.assertRaises(guard.GuardUnavailable):
                guard.screen_document(text)

