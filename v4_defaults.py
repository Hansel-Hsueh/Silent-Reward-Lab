"""Last explicitly applied workbench settings, independent of experiment/checkpoint state."""
import json
import re
from checkpoint_store import atomic_write, file_lock, read_json
from v4_checkpoint_store import (
    net_size, integer, number, LATENT_MODEL, SAMPLES, MAX_INTERVAL, MAX_VERIFY_COUNT, REWARD_LENGTHS, _REWARDS,
)

MAX_DEFAULTS_BODY = 8192
DECIMAL = re.compile(r'-?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?')
GROUPS = {'reward', 'network', 'training', 'performance', 'latest', 'validation'}


def validate(data):
    if not isinstance(data, dict) or data.keys() - GROUPS:
        raise ValueError('未知的默认设置')
    for group, value in data.items():
        if not isinstance(value, dict):
            raise ValueError('无效的默认设置')
        if group == 'reward':
            cfg, display = value.get('cfg'), value.get('display')
            if (value.keys() != {'cfg', 'display'} or not isinstance(cfg, list) or not isinstance(display, list)
                    or len(cfg) != REWARD_LENGTHS[-1] or len(display) != len(cfg)):
                raise ValueError('无效的默认配方')
            for weight, raw in zip(cfg, display):
                if (not number(weight, _REWARDS['min'], _REWARDS['max']) or not isinstance(raw, str)
                        or not 1 <= len(raw) <= 128 or not DECIMAL.fullmatch(raw) or float(raw) != weight):
                    raise ValueError('奖励数值或显示精度无效')
        elif group == 'network':
            if value.keys() != {'shape'} or not isinstance(value['shape'], dict):
                raise ValueError('无效的新模型默认配置')
            shape = value['shape']
            net_size({'model': LATENT_MODEL, 'd': shape.get('d'), 'shape': shape})
        elif group == 'training':
            if (not {'ascension', 'cap'} <= value.keys() <= {'ascension', 'cap', 'lr', 'gamma', 'samples'}
                    or not integer(value['ascension'], 0, 20)
                    or not integer(value['cap'], 1, 10000)
                    or ('samples' in value and not integer(value['samples'], SAMPLES['min'], SAMPLES['max']))
                    or ('lr' in value and not number(value['lr'], 1e-8, 1))
                    or ('gamma' in value and not number(value['gamma'], 0, 1))):
                raise ValueError('无效的默认训练设置')
        elif group == 'performance':
            if (value.keys() != {'workers', 'minibatch'} or not integer(value['workers'], 1, 16)
                    or not integer(value['minibatch'], 1, 64)):
                raise ValueError('无效的并行设置')
        elif group == 'latest':
            if value.keys() != {'every'} or not integer(value['every'], 0, MAX_INTERVAL):
                raise ValueError('无效的 latest 间隔')
        elif group == 'validation':
            if (value.keys() != {'every', 'count'} or not integer(value['every'], 0, MAX_INTERVAL)
                    or not integer(value['count'], 1, MAX_VERIFY_COUNT)):
                raise ValueError('无效的验证设置')
    return data


def read_defaults(path):
    try:
        with path.open('rb') as stream:
            return validate(read_json(stream.read(MAX_DEFAULTS_BODY + 1), MAX_DEFAULTS_BODY))
    except FileNotFoundError:
        return {}


def update_defaults(path, body):
    patch = validate(read_json(body, MAX_DEFAULTS_BODY))
    if not patch:
        raise ValueError('没有要保存的配置')
    with file_lock(path.with_suffix('.lock')):
        merged = read_defaults(path)
        merged.update(patch)
        atomic_write(path.parent, path, (json.dumps(merged, indent=2) + '\n').encode('utf-8'))
    return merged
