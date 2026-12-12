import pathlib
import sys
import unittest
from unittest import mock
import httpx
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import app as app_module


class ManagementTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.saved = (app_module.guard._session, app_module.guard._disabled)
        app_module.guard._session, app_module.guard._disabled = None, False

    def tearDown(self):
        app_module.guard._session, app_module.guard._disabled = self.saved

    async def test_configuration_verification_and_disconnect(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_POST(self):
                self.server.calls.append((self.path, self.headers.get('X-API-Key')))
                self.rfile.read(int(self.headers['Content-Length']))
                if self.headers.get('X-API-Key') != 'synthetic':
                    self.send_response(401)
                    self.end_headers()
                    return
                body = json.dumps({'blocked': False, 'reason': None, 'layer': None,
                                   'clean_message': 'test', 'redactions': {}, 'score': 0.1}).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        server.calls = []
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f'http://127.0.0.1:{server.server_port}'
        try:
            transport = httpx.ASGITransport(app=app_module.app, client=('127.0.0.1', 1))
            with mock.patch.dict('os.environ', {'GATEWAY_URL': 'http://env:9000', 'GATEWAY_API_KEY': 'env-secret'}, clear=True):
                async with httpx.AsyncClient(transport=transport, base_url='http://localhost:8000') as client:
                    response = await client.put('/gateway', json={'url': url, 'api_key': 'synthetic'})
                    self.assertEqual(response.json(), {'enabled': True, 'url': url, 'source': 'session'})
                    self.assertEqual(server.calls, [('/screen/message', 'synthetic')])
                    failure = await client.put('/gateway', json={'url': url, 'api_key': 'wrong'})
                    self.assertEqual(failure.status_code, 503)
                    self.assertNotIn('wrong', failure.text)
                    self.assertEqual((await client.get('/gateway')).json(), response.json())
                    self.assertEqual((await client.delete('/gateway')).json(), {'enabled': False, 'url': None, 'source': 'none'})
                    self.assertEqual((await client.get('/gateway')).json()['source'], 'none')
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    async def test_rejects_unsafe_urls_and_secret_validation_errors(self):
        transport = httpx.ASGITransport(app=app_module.app, client=('127.0.0.1', 1))
        async with httpx.AsyncClient(transport=transport, base_url='http://localhost:8000') as client:
            for url in ('http://localhost', 'http://localhost:80/', 'http://localhost:80?x',
                        'http://user@localhost:80', 'http://127.0.0.2:80',
                        'https://localhost:80', 'http://localhost.evil:80'):
                with self.subTest(url=url):
                    result = await client.put('/gateway', json={'url': url, 'api_key': 'synthetic'})
                    self.assertEqual(result.status_code, 400)
            result = await client.put('/gateway', json={'url': 'http://localhost:80', 'api_key': {'secret': 'synthetic'}})
            self.assertEqual(result.status_code, 422)
            self.assertNotIn('synthetic', result.text)
            self.assertEqual((await client.get('/gateway', headers={'Host': 'evil.test', 'Origin': 'http://evil.test'})).status_code, 403)

    async def test_upload_retains_snapshot_when_disconnected_during_scan(self):
        calls = []
        def post(url, json, **kwargs):
            calls.append(kwargs['headers']['X-API-Key'])
            if len(calls) == 1:
                app_module.guard.disable()
            passages = json['passages']
            data = {'scanned': len(passages), 'flagged': 0, 'quarantined': [],
                    'results': [{'index': i, 'score': 0.1, 'flagged': False} for i in range(len(passages))]}
            return httpx.Response(200, json=data, request=httpx.Request('POST', url))
        transport = httpx.ASGITransport(app=app_module.app, client=('127.0.0.1', 1))
        env = {'GATEWAY_URL': 'http://gateway:8001', 'GATEWAY_API_KEY': 'synthetic'}
        with mock.patch.dict('os.environ', env, clear=True), mock.patch.object(httpx, 'post', side_effect=post), mock.patch.object(app_module, 'token_info', return_value={}):
            async with httpx.AsyncClient(transport=transport, base_url='http://localhost:8000') as client:
                result = await client.post('/upload', files={'file': ('doc.txt', 'a' * 20000, 'text/plain')})
        self.assertEqual(result.status_code, 200)
        self.assertGreater(len(calls), 1)
        self.assertTrue(all(key == 'synthetic' for key in calls))
        self.assertTrue(app_module.DOCS[result.json()['id']]['guard_verified'])
        self.assertFalse(app_module.guard.enabled())

    async def test_status_and_access_restrictions(self):
        transport = httpx.ASGITransport(app=app_module.app, client=('127.0.0.1', 1234))
        with mock.patch.dict('os.environ', {}, clear=True):
            async with httpx.AsyncClient(transport=transport, base_url='http://localhost:8000') as client:
                response = await client.get('/gateway')
                self.assertEqual(response.json(), {'enabled': False, 'url': None, 'source': 'none'})
                self.assertEqual((await client.get('/gateway', headers={'Origin': 'http://evil.test'})).status_code, 403)
        transport = httpx.ASGITransport(app=app_module.app, client=('192.0.2.1', 1234))
        async with httpx.AsyncClient(transport=transport, base_url='http://localhost:8000') as client:
            self.assertEqual((await client.get('/gateway')).status_code, 403)
