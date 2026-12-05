import json
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest import TestCase

from start import Handler, ThreadingHTTPServer, launch_url


class LaunchTest(TestCase):
    def test_remember_run_across_ports(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp) / 'checkpoints' / 'v4'

            class LocalHandler(Handler):
                v4_dir = directory

                def log_message(self, *args):
                    pass

            with ThreadingHTTPServer(('127.0.0.1', 0), LocalHandler) as server:
                thread = Thread(target=server.serve_forever)
                thread.start()
                self.addCleanup(thread.join)
                try:
                    origin = f'http://127.0.0.1:{server.server_port}'

                    def remember(run, source=origin):
                        client = HTTPConnection('127.0.0.1', server.server_port, timeout=5)
                        try:
                            client.request('POST', '/api/v4/last-run', json.dumps({'run': run}), {
                                'Content-Type': 'application/json', 'Origin': source, 'X-Reward-Lab': 'v4-last-run'
                            })
                            return client.getresponse().status
                        finally:
                            client.close()

                    port = 8001 if server.server_port != 8001 else 8002
                    base = f'http://127.0.0.1:{port}/'
                    self.assertEqual(launch_url(port, directory), base)
                    self.assertEqual(remember('my-run'), 200)
                    self.assertEqual(remember('../outside'), 400)
                    self.assertEqual(remember('wrong', 'https://example.org'), 403)
                    self.assertEqual(launch_url(port, directory), base + '?run=my-run#train')
                    self.assertEqual(remember('default'), 200)
                    self.assertEqual(launch_url(port, directory), base)
                    (directory / '.last-run').write_bytes(bytes([255]))
                    self.assertEqual(launch_url(port, directory), base)
                    self.assertFalse((directory / 'rl').exists())
                finally:
                    server.shutdown()
