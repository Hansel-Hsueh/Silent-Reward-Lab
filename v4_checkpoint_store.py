"""Rolling latest and fixed-validation best, scoped to one v4 RL experiment."""
from array import array
from pathlib import Path
import base64
import binascii
import hashlib
import json
import sys
import re
from urllib.parse import parse_qs

from checkpoint_store import BEST_CHECK_BODY, atomic_write, best_receipt, file_lock, read_json

DEFAULT_RUN = 'default'
DISPLAY_ROOT = 'checkpoints/v4'
RUN_NAME = re.compile(r'[a-z0-9][a-z0-9_-]{0,47}')
RESERVED_RUN_NAMES = {'con', 'prn', 'aux', 'nul'} | {
    f'{device}{i}' for device in ('com', 'lpt') for i in range(10)
}

_REWARDS = json.loads((Path(__file__).parent / 'v4' / 'reward-schema.json').read_text(encoding='utf-8'))
BASE_REWARDS = _REWARDS['baseCount']
REWARD_LENGTHS = (BASE_REWARDS, BASE_REWARDS + len(_REWARDS['extra']))
_SCHEMA = json.loads((Path(__file__).parent / 'v4' / 'checkpoint-schema.json').read_text(encoding='utf-8'))
_LEGACY, _LATENT, SAMPLES, _PROGRESS = (_SCHEMA[k] for k in ('legacy', 'latent', 'samples', 'progress'))
LATENT_MODEL = _LATENT['id']
DEFAULT_LATEST_EVERY, DEFAULT_VERIFY_COUNT, MAX_VERIFY_COUNT, MAX_INTERVAL = (
    _PROGRESS[k] for k in ('latestEvery', 'verifyCount', 'maxVerifyCount', 'maxInterval')
)
TRACE_BLOCK, TRACE_HORIZON = _PROGRESS['traceBlock'], _PROGRESS['traceHorizon']
MAX_PARAMS = _SCHEMA['maxParams']
MAX_V4_BODY = 16 * MAX_PARAMS + 512 * 1024  # three base64 float32 tensors + metadata


def checked_run_name(run):
    if not isinstance(run, str) or not RUN_NAME.fullmatch(run) or run in RESERVED_RUN_NAMES:
        raise ValueError('实验名须为 1–48 个小写英文字母、数字、下划线或短横线，以字母或数字开头，且不能是系统保留名')
    return run


def run_from_query(query):
    try:
        runs = parse_qs(query, keep_blank_values=True, max_num_fields=16).get('run', [DEFAULT_RUN])
    except ValueError as exc:
        raise ValueError('实验查询参数过多') from exc
    if len(runs) != 1:
        raise ValueError('只能指定一个实验名')
    return checked_run_name(runs[0])


def run_location(root, run):
    name = checked_run_name(run)
    directory = root / 'rl' / name
    if directory.resolve() != root.resolve() / 'rl' / name:
        raise ValueError('RL 实验目录不能链接到其他位置')
    return directory, f'{DISPLAY_ROOT}/rl/{name}'


def read_v4_latest(root, *, run=DEFAULT_RUN):
    directory, display_dir = run_location(root, run)
    locations = [(directory, display_dir)]
    if run == DEFAULT_RUN:
        # Read the pre-split default latest only if the new latest does not exist.
        locations.append((root, DISPLAY_ROOT))
    for folder, display in locations:
        try:
            with (folder / 'latest.json').open('rb') as stream:
                body = stream.read(MAX_V4_BODY + 1)
        except FileNotFoundError:
            continue
        if not 0 < len(body) <= MAX_V4_BODY:
            raise OSError('latest 文件大小不正确')
        return body, f'{display}/latest.json'
    raise FileNotFoundError('还没有此实验的 latest 检查点')


def integer(x, lo, hi):
    return type(x) is int and lo <= x <= hi


def number(x, lo, hi):
    return type(x) in (int, float) and lo <= x <= hi


def resolve(value, scope):
    return scope[value] if isinstance(value, str) else value


def layout_size(tree, dims):
    if isinstance(tree, list):
        n = 1
        for factor in tree:
            n *= resolve(factor, dims)
        return n
    if 'repeat' in tree:
        inputs = tree.get('input')
        return sum(layout_size(tree['layout'], dims if inputs is None else {
            **dims, 'input': resolve(inputs[i > 0], dims)
        }) for i in range(resolve(tree['repeat'], dims)))
    return sum(layout_size(child, dims) for child in tree.values())


def net_size(ck):
    """Evaluate the same tensor layout used for JS offsets, without starting a JS runtime."""
    model, shape, d = ck.get('model'), ck.get('shape'), ck.get('d')
    if model == _LEGACY['id'] and type(d) is int and d in _LEGACY['widths'] and shape is None:
        return layout_size(_LEGACY['layout'], dict(d=d, h=d//2, bins=_LEGACY['bins'], e=_LEGACY['e']))
    fields = _LATENT['fields']
    if (model != LATENT_MODEL or not isinstance(shape, dict) or shape.keys() != fields.keys()
            or not all(integer(shape[k], lo, hi) for k, (_, lo, hi) in fields.items())
            or type(d) is not int or shape['d'] != d):
        raise ValueError('无效的 v4 网络结构')
    if d % shape['heads'] or shape['h'] % shape['branchHeads']:
        raise ValueError('v4 注意力宽度与头数不匹配')
    n = layout_size(_LATENT['layout'], shape)
    if n > MAX_PARAMS:
        raise ValueError('v4 网络过大')
    return n


def valid_progress_row(kind, row, seq):
    if not isinstance(row, dict):
        return False
    scope = dict(seq=seq, n=row.get('n'), maxVerifyCount=MAX_VERIFY_COUNT, traceBlock=TRACE_BLOCK,
                 maxPending=TRACE_BLOCK-1)
    for key, (dtype, lo, hi) in _PROGRESS['rows'][kind].items():
        high = resolve(hi, scope)
        if type(high) not in (int, float) or not (integer if dtype == 'int' else number)(
            row.get(key), resolve(lo, scope), high
        ):
            return False
    return True


def checked_header(ck):
    v = _SCHEMA['version']
    if not integer(ck.get('v'), v, v) or not integer(ck.get('seq'), 0, 10**9):
        raise ValueError('无效的 v4 检查点版本或局数')
    seq = ck['seq']
    updates, settings = ck.get('updates', seq), ck.get('settings')
    if (not isinstance(settings, dict) or not integer(settings.get('ascension'), 0, 20)
            or not integer(settings.get('cap'), 1, 10_000)
            or not number(settings.get('gamma'), 0, 1) or not number(settings.get('lr'), 1e-8, 1)
            or not integer(settings.get('samples', SAMPLES['legacy']), SAMPLES['min'], SAMPLES['max'])
            or not integer(settings.get('minibatch', 1), 1, 64)
            or not isinstance(settings.get('cfg'), list) or len(settings['cfg']) not in REWARD_LENGTHS
            or not all(number(x, _REWARDS['min'], _REWARDS['max']) for x in settings['cfg'])
            or not integer(updates, int(seq > 0), seq)):
        raise ValueError('无效的 v4 训练设置或更新计数')
    return 4 * net_size(ck)


def checked_body(body, kind):
    ck = read_json(body, MAX_V4_BODY)
    size = checked_header(ck)
    seq, adam = ck['seq'], ck.get('adam')
    p = ck.get('progress')
    if not isinstance(p, dict) or not integer(p.get('verifyEvery'), 0, MAX_INTERVAL):
        raise ValueError('无效的验证间隔或近期轨迹')
    latest_every = p.get('latestEvery', DEFAULT_LATEST_EVERY)
    verify_count = p.get('verifyCount', DEFAULT_VERIFY_COUNT)
    if not integer(latest_every, 0, MAX_INTERVAL) or not integer(verify_count, 1, MAX_VERIFY_COUNT):
        raise ValueError('无效的 latest 刷新间隔或验证种子数')
    if kind == 'latest' and (latest_every == 0 or seq == 0 or seq % latest_every):
        raise ValueError('latest 未到自动刷新点；可手动刷新')
    updates = ck.get('updates', seq)
    if not isinstance(adam, dict) or not integer(adam.get('t'), updates, updates):
        raise ValueError('无效的 v4 Adam 计数')
    tensors = (ck.get('weights'), adam.get('m'), adam.get('v'))
    for index, blob in enumerate(tensors):
        if not isinstance(blob, str) or len(blob) != ((size + 2)//3)*4:
            raise ValueError('v4 权重或优化器数据不完整')
        try:
            raw = base64.b64decode(blob, validate=True)
        except binascii.Error as exc:
            raise ValueError('v4 参数数据损坏') from exc
        if len(raw) != size:
            raise ValueError('v4 参数数量不正确')
        values = array('f')
        values.frombytes(raw)
        if sys.byteorder != 'little':
            values.byteswap()
        lower = 0 if index == 2 else -1e8
        if any(not lower <= value <= 1e8 for value in values):
            raise ValueError('无效浮点参数')
    for key in ('train', 'validation'):
        rows = p.get(key)
        if not isinstance(rows, list) or len(rows) > _PROGRESS['historyLimit']:
            raise ValueError('v4 近期轨迹长度无效')
        last = -1
        for row in rows:
            if not valid_progress_row(key, row, seq) or row['seq'] <= last:
                raise ValueError('v4 近期轨迹记录无效')
            last = row['seq']
    if 'trainTrace' in p:
        trace = p['trainTrace']
        if (not isinstance(trace, dict) or not isinstance(trace.get('points'), list)
                or len(trace['points']) > TRACE_HORIZON//TRACE_BLOCK or 'pending' not in trace):
            raise ValueError('v4 百局训练轨迹无效')
        prev_end = 0
        for bucket in trace['points']:
            if (not valid_progress_row('tracePoint', bucket, seq) or bucket['start'] <= prev_end
                    or bucket['start'] <= seq - TRACE_HORIZON or bucket['end'] != bucket['start'] + TRACE_BLOCK - 1):
                raise ValueError('v4 百局训练轨迹记录无效')
            prev_end = bucket['end']
        pending = trace['pending']
        if pending is not None and (
            not valid_progress_row('tracePending', pending, seq) or pending['start'] <= prev_end
            or pending['start'] + pending['n'] - 1 > seq
        ):
            raise ValueError('v4 百局训练轨迹待完成组无效')
    if kind == 'best':
        point = p['validation'][-1] if p['validation'] else None
        if not point or point['seq'] != seq or point['n'] != verify_count:
            raise ValueError('best 须对应本局数且符合当前种子数的完整固定验证')
    return ck


def store_v4(root, body, kind, *, run=DEFAULT_RUN):
    if kind not in ('latest', 'latest-manual', 'best'):
        raise ValueError('无效的 v4 保存类型')
    directory, display_dir = run_location(root, run)
    ck = checked_body(body, kind)
    seq = ck['seq']
    if kind in ('latest', 'latest-manual'):
        directory.mkdir(parents=True, exist_ok=True)
        final = directory / 'latest.json'
        with file_lock(final.with_suffix('.lock')):
            atomic_write(directory, final, body)
        return {'seq': seq, 'file': f'{display_dir}/latest.json'}

    return best_v4(directory, display_dir, ck, ck['progress']['validation'][-1], body)


def best_v4(directory, display_dir, ck, point, body=None):
    seq = ck['seq']
    if (not isinstance(point, dict) or not integer(point.get('seq'), seq, seq)
            or not integer(point.get('n'), 1, MAX_VERIFY_COUNT)
            or not number(point.get('reward'), -1e15, 1e15)):
        raise ValueError('best 须对应本局数的完整固定验证')
    s = ck['settings']
    # Zero extension is the same reward function as the original 11-slot recipe.
    cfg = s['cfg'] if any(s['cfg'][BASE_REWARDS:]) else s['cfg'][:BASE_REWARDS]
    scope = [
        ck['model'], ck['d'], ck.get('shape'), cfg, s['cap'], s['gamma'], s['ascension'],
        [_PROGRESS['fixedSeed'], _PROGRESS['seedStride'], point['n']],
    ]
    group = hashlib.sha256(json.dumps(scope, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:20]
    return best_receipt(directory, f'best-{group}.json', display_dir, seq, point['reward'],
                        lambda saved: saved['progress']['validation'][-1]['reward'], body)


def check_v4_best(root, body, *, run=DEFAULT_RUN):
    directory, display_dir = run_location(root, run)
    ck = read_json(body, BEST_CHECK_BODY)
    checked_header(ck)
    return best_v4(directory, display_dir, ck, ck.get('validation'))
