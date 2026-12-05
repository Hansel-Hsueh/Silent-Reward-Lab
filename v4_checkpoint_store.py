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
DEFAULT_LATEST_EVERY = 500
DEFAULT_VERIFY_COUNT = 8
MAX_VERIFY_COUNT = 256
MAX_INTERVAL = 1_000_000
MAX_PARAMS = 1_500_000
MAX_V4_BODY = 16 * MAX_PARAMS + 512 * 1024  # three base64 float32 tensors + metadata
LATENT_FIELDS = {
    'bins': (1024, 8192), 'e': (8, 64), 'd': (16, 192), 'slots': (1, 8),
    'depth': (1, 3), 'heads': (1, 8), 'ff': (16, 384), 'h': (8, 128),
    'branchDepth': (1, 3), 'branchHeads': (1, 8),
}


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


def net_size(ck):
    """Mirror v4/model.mjs and v4/shape.mjs, without starting a JS runtime."""
    model, shape, d = ck.get('model'), ck.get('shape'), ck.get('d')
    if model == 'silent-v4/object-ac.1' and type(d) is int and d in (32, 64) and shape is None:
        h = d // 2
        return 2048*16 + 3*16*d + 5*d + 1 + 2*(2*h*d + h + d)
    if (model != 'silent-v4/latent-ac.2' or not isinstance(shape, dict) or shape.keys() != LATENT_FIELDS.keys()
            or not all(integer(shape[k], *limits) for k, limits in LATENT_FIELDS.items()) or shape['d'] != d
            or type(d) is not int):
        raise ValueError('无效的 v4 网络结构')
    h, e = shape['h'], shape['e']
    if d % shape['heads'] or h % shape['branchHeads']:
        raise ValueError('v4 注意力宽度与头数不匹配')
    n = (shape['bins']*e + 3*d*e + (shape['slots'] + 3)*d + 1
         + shape['depth']*(8*d*d + 2*d*shape['ff'])
         + 2*(d + h + 2*h*d + (shape['branchDepth']-1)*(h*h + h*d)))
    if n > MAX_PARAMS:
        raise ValueError('v4 网络过大')
    return n


def checked_header(ck):
    if not integer(ck.get('v'), 4, 4) or not integer(ck.get('seq'), 0, 10**9):
        raise ValueError('无效的 v4 检查点版本或局数')
    seq = ck['seq']
    updates, settings = ck.get('updates', seq), ck.get('settings')
    if (not isinstance(settings, dict) or not integer(settings.get('ascension'), 0, 20)
            or not integer(settings.get('cap'), 1, 10_000)
            or not number(settings.get('gamma'), 0, 1) or not number(settings.get('lr'), 1e-8, 1)
            or not integer(settings.get('samples', 32), 0, 128)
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
        train = key == 'train'
        if not isinstance(rows, list) or len(rows) > 200:
            raise ValueError('v4 近期轨迹长度无效')
        last = 0 if train else -1
        for row in rows:
            if (not isinstance(row, dict) or not integer(row.get('seq'), last + 1, seq)
                    or not number(row.get('reward'), -1e15, 1e15) or not number(row.get('floor'), 0, 10_000)):
                raise ValueError('v4 近期轨迹记录无效')
            n = row.get('n')
            valid = integer(row.get('win'), 0, 1) if train else (
                integer(n, 1, MAX_VERIFY_COUNT) and integer(row.get('wins'), 0, n)
            )
            if not valid:
                raise ValueError('v4 近期轨迹记录无效')
            last = row['seq']
    if 'trainTrace' in p:
        trace = p['trainTrace']
        if not isinstance(trace, dict) or not isinstance(trace.get('points'), list) or len(trace['points']) > 50:
            raise ValueError('v4 百局训练轨迹无效')
        prev_end = 0
        for bucket in trace['points']:
            if (not isinstance(bucket, dict) or not integer(bucket.get('start'), prev_end + 1, seq)
                    or bucket.get('start') <= seq - 5000
                    or bucket.get('end') != bucket['start'] + 99 or bucket['end'] > seq
                    or not number(bucket.get('reward'), -1e15, 1e15)
                    or not number(bucket.get('floor'), 0, 10_000)
                    or not integer(bucket.get('wins'), 0, 100)):
                raise ValueError('v4 百局训练轨迹记录无效')
            prev_end = bucket['end']
        pending = trace.get('pending')
        if pending is not None:
            if (not isinstance(pending, dict) or not integer(pending.get('start'), prev_end + 1, seq)
                    or not integer(pending.get('n'), 1, 99)
                    or pending['start'] + pending['n'] - 1 > seq
                    or not number(pending.get('reward'), -1e17, 1e17)
                    or not number(pending.get('floor'), 0, 1_000_000)
                    or not integer(pending.get('wins'), 0, pending['n'])):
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
        [800000, 2, point['n']],
    ]
    group = hashlib.sha256(json.dumps(scope, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:20]
    return best_receipt(directory, f'best-{group}.json', display_dir, seq, point['reward'],
                        lambda saved: saved['progress']['validation'][-1]['reward'], body)


def check_v4_best(root, body, *, run=DEFAULT_RUN):
    directory, display_dir = run_location(root, run)
    ck = read_json(body, BEST_CHECK_BODY)
    checked_header(ck)
    return best_v4(directory, display_dir, ck, ck.get('validation'))
