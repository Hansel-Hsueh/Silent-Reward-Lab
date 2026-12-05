"""Local reward lab. No packages required."""
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from functools import lru_cache
import webbrowser
import json
from checkpoint_store import BEST_CHECK_BODY, atomic_write, read_json
from frame_budget import training_cache_mib
from v4_checkpoint_store import DEFAULT_RUN, MAX_V4_BODY, checked_run_name, check_v4_best, read_v4_latest, run_from_query, store_v4
from v4_defaults import MAX_DEFAULTS_BODY, read_defaults, update_defaults
from urllib.parse import urlsplit
ROOT = Path(__file__).resolve().parent
FILES = {'/': ('workbench/index.html', 'text/html; charset=utf-8')}
FILES['/v4/'] = FILES['/']
for schema in ('reward-schema', 'checkpoint-schema'):
    FILES[f'/v4/{schema}.json'] = (f'v4/{schema}.json', 'application/json; charset=utf-8')
FILES['/sts-public.wasm'] = ('sts-public.wasm', 'application/wasm')
MODULES = (
    'policy', 'engine', 'tensor-codec', 'autosave', 'batching', 'rollouts', 'episode-pool',
    'rollout-worker', 'recipe-stepper', 'model-binding', 'sim-public/events', 'sim-public/catalog',
)
WORKBENCH_MODULES = ('ui', 'worker', 'curve', 'reward-editor', 'replay', 'game-zh')
V4_MODULES = (
    'adapter', 'train', 'model', 'features', 'map', 'events', 'encoder', 'latent', 'shape',
    'progress', 'cache', 'kernel', 'batch', 'rewards', 'optimizer', 'public-event', 'frame-pool',
    'checkpoint-schema', 'observation-budget', 'frame-budget', 'linear-simd', 'linear-simd-bytes', 'replay-log', 'validation-replay',
)
for name in (*MODULES, *('workbench/' + module for module in WORKBENCH_MODULES), *('v4/' + module for module in V4_MODULES)):
    FILES[f'/{name}.mjs'] = (f'{name}.mjs', 'text/javascript; charset=utf-8')
V4_SAVES = {
    '/api/v4/latest': 'latest', '/api/v4/latest/manual': 'latest-manual',
    '/api/v4/best': 'best', '/api/v4/best/check': 'check',
}


def launch_url(port, directory):
    base = f'http://127.0.0.1:{port}/'
    try:
        with (directory / '.last-run').open('rb') as stream:
            run = checked_run_name(stream.read(49).decode('ascii'))
    except (OSError, ValueError):
        return base
    return base if run == DEFAULT_RUN else f'{base}?run={run}#train'


@lru_cache(maxsize=80)
def read_asset(path, mtime, size, inode):
    return path.read_bytes()


class Handler(BaseHTTPRequestHandler):
    # File destinations are chosen by the service, never by a request.
    v4_dir = ROOT / 'checkpoints' / 'v4'
    defaults_path = ROOT / 'v4-defaults.json'

    def local_host(self):
        host = self.headers.get('Host', '')
        return host if host in {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'} else None

    def json_reply(self, code, payload):
        self.json_bytes(code, json.dumps(payload, ensure_ascii=False).encode('utf-8'))

    def json_bytes(self, code, data, headers=()):
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(data)))
        for name, value in headers:
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        url = urlsplit(self.path)
        v4_kind = V4_SAVES.get(url.path)
        is_defaults = url.path == '/api/v4/defaults'
        is_last_run = url.path == '/api/v4/last-run'
        if not (v4_kind or is_defaults or is_last_run):
            return self.send_error(404)
        header = 'v4-last-run' if is_last_run else ('v4-defaults' if is_defaults else 'v4-checkpoint')
        host = self.local_host()
        if (host is None or self.headers.get('Origin') != 'http://' + host
                or self.headers.get('X-Reward-Lab') != header):
            return self.json_reply(403, {'error': '仅允许本地工作台保存'})
        kind = '实验名' if is_last_run else ('默认配置' if is_defaults else '检查点')
        if self.headers.get_content_type() != 'application/json':
            return self.json_reply(415, {'error': '应为 JSON ' + kind})
        try:
            n = int(self.headers.get('Content-Length', ''))
        except ValueError:
            return self.json_reply(411, {'error': '需要数据长度'})
        if is_last_run:
            limit = 128
        elif v4_kind == 'check':
            limit = BEST_CHECK_BODY
        else:
            limit = MAX_DEFAULTS_BODY if is_defaults else MAX_V4_BODY
        if not 0 < n <= limit:
            return self.json_reply(413, {'error': kind + '大小不正确'})
        try:
            run = run_from_query(url.query) if v4_kind else None
            self.connection.settimeout(25)
            body = self.rfile.read(n)
            if len(body) != n:
                raise ValueError(kind + '未传输完整')
            if is_last_run:
                run = checked_run_name(read_json(body, limit).get('run'))
                self.v4_dir.mkdir(parents=True, exist_ok=True)
                atomic_write(self.v4_dir, self.v4_dir / '.last-run', run.encode('ascii'))
                return self.json_reply(200, {'run': run})
            if is_defaults:
                return self.json_reply(200, update_defaults(self.defaults_path, body))
            if v4_kind == 'check':
                return self.json_reply(200, check_v4_best(self.v4_dir, body, run=run))
            receipt = store_v4(self.v4_dir, body, v4_kind, run=run)
        except ValueError as exc:
            return self.json_reply(400, {'error': str(exc)})
        except OSError:
            return self.json_reply(500, {'error': '写入失败，请检查磁盘空间、文件权限和本地服务'})
        self.json_reply(201, receipt)

    def do_GET(self):
        url = urlsplit(self.path)
        path = url.path
        if path == '/api/v4/frame-budget':
            if self.local_host() is None or self.headers.get('X-Reward-Lab') != 'v4-frame-budget':
                return self.json_reply(403, {'error': '仅允许本地工作台查询'})
            return self.json_reply(200, {'poolMiB': training_cache_mib()})
        if path == '/api/v4/latest':
            if self.local_host() is None or self.headers.get('X-Reward-Lab') != 'v4-checkpoint':
                return self.json_reply(403, {'error': '仅允许本地工作台读取 latest'})
            try:
                body, file = read_v4_latest(self.v4_dir, run=run_from_query(url.query))
            except ValueError as exc:
                return self.json_reply(400, {'error': str(exc)})
            except FileNotFoundError as exc:
                return self.json_reply(404, {'error': str(exc)})
            except OSError:
                return self.json_reply(500, {'error': '无法读取 v4 latest 检查点'})
            return self.json_bytes(200, body, headers=(('X-Checkpoint-File', file),))
        if path in ('/', '/v4/'):
            try:
                run_from_query(url.query)
            except ValueError as exc:
                return self.json_reply(400, {'error': str(exc)})
        if path == '/api/v4/defaults':
            if self.local_host() is None:
                return self.json_reply(403, {'error': '仅允许本地工作台读取默认配置'})
            try:
                data = read_defaults(self.defaults_path)
            except (OSError, ValueError) as exc:
                msg = str(exc) if isinstance(exc, ValueError) else '无法读取项目目录的 v4-defaults.json'
                return self.json_reply(500, {'error': msg})
            return self.json_reply(200, data)
        entry = FILES.get(path)
        if not entry: return self.send_error(404)
        file = ROOT / entry[0]
        stat = file.stat()
        key = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
        tag = 'W/"%x-%x-%x"' % key
        if tag in self.headers.get('If-None-Match', '').split(', '):
            self.send_response(304)
            data = None
        else:
            data = read_asset(file, *key)
            self.send_response(200)
            self.send_header('Content-Type', entry[1])
            self.send_header('Content-Length', str(len(data)))
        # Keep isolation headers on both fresh and revalidated responses.
        self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
        self.send_header('Cross-Origin-Embedder-Policy', 'require-corp')
        self.send_header('ETag', tag)
        self.send_header('Cache-Control', 'no-cache')
        self.end_headers()
        if data is not None:
            self.wfile.write(data)
if __name__ == '__main__':
    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
        url = launch_url(server.server_port, Handler.v4_dir)
        print('Reward Lab:', url, flush=True)
        webbrowser.open(url)
        server.serve_forever()
