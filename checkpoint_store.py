"""Write complete checkpoints to a server-chosen directory. No dependencies."""
from contextlib import contextmanager
import hashlib
import base64
import binascii
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
import tempfile
from uuid import uuid4




@contextmanager
def file_lock(path):
    # Also serialize two launchers sharing the same project directory.
    with open(path, 'a+b') as f:
        if os.name == 'nt':
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX)
        yield  # closing releases the OS lock even after an exception


def read_json(body, limit):
    if not 0 < len(body) <= limit:
        raise ValueError('检查点大小不正确')
    try:
        result = json.loads(body)
    except (ValueError, RecursionError) as exc:
        raise ValueError('不是有效的检查点 JSON') from exc
    if not isinstance(result, dict):
        raise ValueError('缺少检查点对象')
    return result


BEST_CHECK_BODY = 8192


def stamp(stat):
    return [stat.st_size, stat.st_mtime_ns, stat.st_ino]


def note_best(final, seq, score, current):
    meta = {'stamp': current, 'seq': seq, 'score': score}
    atomic_write(final.parent, final.with_suffix('.meta'), json.dumps(meta).encode())


def read_best(final, score_of):
    """Called under the same lock as replacement. Rebuild old/mismatched metadata once."""
    try:
        current = stamp(final.stat())
    except FileNotFoundError:
        return None, None
    try:
        with final.with_suffix('.meta').open('rb') as stream:
            meta = json.loads(stream.read(1024))
        if (meta['stamp'] == current and type(meta['seq']) is int and meta['seq'] >= 0
                and type(meta['score']) in (float, int) and abs(meta['score']) <= 1e15):
            return meta['seq'], meta['score']
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        pass
    try:
        old = json.loads(final.read_bytes())
        seq, score = old['seq'], score_of(old)
        if type(seq) is not int or seq < 0 or type(score) not in (float, int) or not abs(score) <= 1e15:
            raise ValueError('无效的 best 元数据')
    except (ValueError, KeyError, IndexError, TypeError, RecursionError) as exc:
        raise OSError('无法读取已有 best') from exc
    note_best(final, seq, score, current)
    return seq, score


def best_receipt(directory, name, display_dir, seq, score, score_of, body=None):
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / name
    with file_lock(final.with_suffix('.lock')):
        old_seq, old_score = read_best(final, score_of)
        eligible = old_score is None or score > old_score
        updated = body is not None and eligible
        if updated:
            atomic_write(directory, final, body)
            note_best(final, seq, score, stamp(final.stat()))
        return {'file': display_dir + '/' + name, 'seq': seq, 'updated': updated, 'eligible': eligible,
                'bestSeq': seq if updated else old_seq, 'score': score if updated else old_score}





def atomic_write(directory, final, body):
    fd, tmp = tempfile.mkstemp(prefix='.saving-', suffix='.part', dir=directory)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, final)  # Same directory/volume: readers never see a partial JSON file.
    finally:
        Path(tmp).unlink(missing_ok=True)
