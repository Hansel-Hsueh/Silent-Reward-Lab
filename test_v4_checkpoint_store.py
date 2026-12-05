import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from v4_checkpoint_store import check_v4_best, net_size, read_v4_latest, run_from_query, store_v4
from v4_defaults import read_defaults, update_defaults


class V4CheckpointStoreTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.tensor = base64.b64encode(bytes(4 * 36609)).decode('ascii')

    def body(self, seq, score=1.0, ascension=20, **extra):
        return json.dumps({
            'v': 4, 'model': 'silent-v4/object-ac.1', 'd': 32, 'seq': seq,
            'weights': self.tensor, 'adam': {'m': self.tensor, 'v': self.tensor, 't': seq},
            'settings': {'ascension': ascension, 'cap': 2200, 'gamma': .997, 'lr': .001,
                         'samples': 32, 'cfg': [0]*11},
            'progress': {'verifyEvery': 100, 'train': [], 'validation': [
                {'seq': seq, 'n': 8, 'reward': score, 'floor': 1, 'wins': 0}]},
            **extra,
        }).encode('ascii')

    def test_backprop_coverage(self):
        defaults = self.directory / 'defaults.json'
        ck = json.loads(self.body(500))
        for limit in (0, 1, 32, 128, -1, 1.5, 129, None):
            ck['settings']['samples'] = limit
            body = json.dumps(ck).encode()
            patch = json.dumps({'training': {'ascension': 0, 'cap': 64, 'samples': limit}}).encode()
            with self.subTest(samples=limit):
                if limit in (0, 1, 32, 128):
                    store_v4(self.directory, body, 'latest')
                    update_defaults(defaults, patch)
                    self.assertEqual(read_defaults(defaults)['training']['samples'], limit)
                else:
                    with self.assertRaises(ValueError):
                        store_v4(self.directory, body, 'latest')
                    with self.assertRaises(ValueError):
                        update_defaults(defaults, patch)

    def test_latest_keeps_one_boundary_snapshot(self):
        with self.assertRaises(ValueError):
            store_v4(self.directory, self.body(499), 'latest')
        path = self.directory / 'rl' / 'default' / 'latest.json'
        self.assertFalse(path.exists())
        for seq in (500, 1000):
            data = self.body(seq)
            receipt = store_v4(self.directory, data, 'latest')
            self.assertEqual(receipt, {'seq': seq, 'file': 'checkpoints/v4/rl/default/latest.json'})
            self.assertEqual(path.read_bytes(), data)
        with self.assertRaises(ValueError):
            store_v4(self.directory, self.body(1500, weights='bad'), 'latest')
        self.assertEqual(path.read_bytes(), data)
        self.assertEqual(list(path.parent.glob('*.json')), [path])

    def test_latest_isolated_and_old_default_is_read_only(self):
        legacy = self.body(500)
        legacy_path = self.directory / 'latest.json'
        legacy_path.write_bytes(legacy)
        self.assertEqual(read_v4_latest(self.directory), (legacy, 'checkpoints/v4/latest.json'))
        with self.assertRaises(FileNotFoundError):
            read_v4_latest(self.directory, run='warm')

        warm = self.body(1000)
        store_v4(self.directory, warm, 'latest', run='warm')
        self.assertEqual(read_v4_latest(self.directory)[0], legacy)
        cold = self.body(1500)
        store_v4(self.directory, cold, 'latest')
        self.assertEqual(read_v4_latest(self.directory), (cold, 'checkpoints/v4/rl/default/latest.json'))
        self.assertEqual(read_v4_latest(self.directory, run='warm'), (warm, 'checkpoints/v4/rl/warm/latest.json'))
        self.assertEqual(legacy_path.read_bytes(), legacy)

    def test_best_is_strict_and_scoped(self):
        initial = self.body(100, 2)
        receipt = store_v4(self.directory, initial, 'best')
        path = self.directory / 'rl' / 'default' / Path(receipt['file']).name
        self.assertIs(receipt['updated'], True)
        for score in (1, 2):
            result = store_v4(self.directory, self.body(200, score), 'best')
            self.assertEqual((result['updated'], result['bestSeq'], result['score']), (False, 100, 2))
            self.assertEqual(path.read_bytes(), initial)
        improved = self.body(300, 3)
        self.assertIs(store_v4(self.directory, improved, 'best')['updated'], True)
        self.assertEqual(path.read_bytes(), improved)
        other = store_v4(self.directory, self.body(400, 1, ascension=19), 'best')
        self.assertNotEqual(other['file'], receipt['file'])
        self.assertIs(other['updated'], True)

    def test_best_precheck_and_write_share_one_run_scope(self):
        cold = self.body(100, 2)
        cold_receipt = store_v4(self.directory, cold, 'best', run='cold')
        warm = self.body(100, 1)
        header = json.loads(warm)
        header['validation'] = header['progress']['validation'][-1]
        for field in ('weights', 'adam', 'progress'):
            del header[field]
        data = json.dumps(header).encode('ascii')
        self.assertFalse(check_v4_best(self.directory, data, run='cold')['eligible'])
        prior = check_v4_best(self.directory, data, run='warm')
        self.assertTrue(prior['eligible'])

        written = store_v4(self.directory, warm, 'best', run='warm')
        self.assertTrue(written['updated'])
        self.assertEqual(written['file'], prior['file'])
        self.assertNotEqual(written['file'], cold_receipt['file'])
        filename = Path(written['file']).name
        self.assertEqual((self.directory / 'rl' / 'warm' / filename).read_bytes(), warm)
        self.assertEqual((self.directory / 'rl' / 'cold' / filename).read_bytes(), cold)
        with patch.object(Path, 'read_bytes', side_effect=AssertionError('best precheck read the full checkpoint')):
            self.assertFalse(check_v4_best(self.directory, data, run='warm')['eligible'])

    def test_configurable_latest_and_explicit_manual_refresh(self):
        first = json.loads(self.body(6))
        first['progress'].update(latestEvery=3, verifyCount=3)
        store_v4(self.directory, json.dumps(first).encode(), 'latest')

        checkpoint = json.loads(self.body(7))
        checkpoint['progress'].update(latestEvery=3, verifyCount=3)
        with self.assertRaises(ValueError):
            store_v4(self.directory, json.dumps(checkpoint).encode(), 'latest')

        checkpoint['progress'].update(latestEvery=0, verifyEvery=0)
        data = json.dumps(checkpoint).encode()
        with self.assertRaises(ValueError):
            store_v4(self.directory, data, 'latest')
        result = store_v4(self.directory, data, 'latest-manual')
        self.assertEqual(read_v4_latest(self.directory), (data, result['file']))

        for changes in ({'latestEvery': -1}, {'latestEvery': 1.5}, {'verifyCount': 0}, {'verifyCount': 257}):
            invalid = {**checkpoint, 'progress': {**checkpoint['progress'], **changes}}
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                store_v4(self.directory, json.dumps(invalid).encode(), 'latest-manual')

    def test_best_scope_includes_actual_validation_seed_count(self):
        original = self.body(100, 2)
        prior = store_v4(self.directory, original, 'best')
        ck = json.loads(self.body(200, 1))
        ck['progress']['verifyCount'] = 3
        with self.assertRaises(ValueError):
            store_v4(self.directory, json.dumps(ck).encode(), 'best')
        point = ck['progress']['validation'][-1]
        point['n'] = 3
        header = {k: v for k, v in ck.items() if k not in ('weights', 'adam', 'progress')}
        header['validation'] = point
        check = json.dumps(header).encode()
        candidate = check_v4_best(self.directory, check)
        self.assertTrue(candidate['eligible'])
        self.assertNotEqual(candidate['file'], prior['file'])
        receipt = store_v4(self.directory, json.dumps(ck).encode(), 'best')
        self.assertEqual(receipt['file'], candidate['file'])
        self.assertFalse(check_v4_best(self.directory, check)['eligible'])
        prior_path = self.directory / 'rl' / 'default' / Path(prior['file']).name
        self.assertEqual(prior_path.read_bytes(), original)

    def test_reward_recipe_validation_and_legacy_best_scope(self):
        checkpoint = json.loads(self.body(500))
        def put():
            return store_v4(self.directory, json.dumps(checkpoint).encode(), 'best')
        original = put()
        weights = checkpoint['settings']['cfg']
        weights.extend([0] * 8)
        self.assertEqual(put()['file'], original['file'])
        weights[14] = .05
        new = put()
        self.assertTrue(new['updated'])
        self.assertNotEqual(new['file'], original['file'])
        for bad in ([0] * 18, [0] * 20, [0] * 18 + [101], [0] * 18 + [None]):
            checkpoint['settings']['cfg'] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                put()

    def test_run_validation_does_not_create_directories(self):
        self.assertEqual(run_from_query(''), 'default')
        self.assertEqual(run_from_query('run=a20-rules_1'), 'a20-rules_1')
        for query in ('run=', 'run=a&run=b', 'run=%2e%2e', 'run=pretrain%2Ftrial', 'run=POR', 'run=nul'):
            with self.subTest(query=query), self.assertRaises(ValueError):
                run_from_query(query)
        with self.assertRaises(ValueError):
            store_v4(self.directory, self.body(500), 'latest', run='x' * 49)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_batched_updates_are_checked(self):
        ck = json.loads(self.body(500))
        ck['settings']['minibatch'], ck['updates'], ck['adam']['t'] = 8, 70, 70
        body = json.dumps(ck).encode()
        self.assertEqual(store_v4(self.directory, body, 'latest')['seq'], 500)
        ck['updates'] = None
        with self.assertRaises(ValueError):
            store_v4(self.directory, json.dumps(ck).encode(), 'latest')

    def test_layout_matches_current_presets(self):
        model = 'silent-v4/latent-ac.2'
        shape = dict(bins=2048, e=32, d=96, slots=4, depth=1, heads=4, ff=160, h=64, branchDepth=1, branchHeads=2)
        self.assertEqual(net_size(dict(model=model, shape=shape, d=96)), 204769)
        self.assertEqual(net_size(dict(model=model, shape=dict(shape, bins=4096), d=96)), 270305)

    def test_defaults_store_network_and_training_settings(self):
        path = self.directory / 'v4-defaults.json'
        shape = dict(bins=2048, e=32, d=96, slots=4, depth=1, heads=4, ff=160, h=64, branchDepth=1, branchHeads=2)
        saved = update_defaults(path, json.dumps({'network': {'shape': shape}}).encode())
        self.assertEqual(saved, {'network': {'shape': shape}})
        saved = update_defaults(
            path,
            json.dumps({'training': {'ascension': 15, 'cap': 1500, 'lr': 0.0005, 'gamma': 0.99}}).encode(),
        )
        self.assertEqual(read_defaults(path), saved)
        for bad in (
            {'training': {'ascension': 20, 'cap': 2200, 'lr': 0}},
            {'training': {'ascension': 20, 'cap': 2200, 'lr': 2}},
            {'training': {'ascension': 20, 'cap': 2200, 'gamma': -0.1}},
            {'training': {'ascension': 20, 'cap': 2200, 'gamma': 1.1}},
            {'network': {'shape': shape, 'cap': 100}},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                update_defaults(path, json.dumps(bad).encode())

    def test_train_trace_validation(self):
        ck = json.loads(self.body(500))
        ck['progress']['trainTrace'] = {
            'points': [
                {'start': 1, 'end': 100, 'reward': 1.5, 'floor': 12.3, 'wins': 0},
                {'start': 101, 'end': 200, 'reward': 2.5, 'floor': 18.0, 'wins': 1},
            ],
            'pending': {'start': 201, 'n': 5, 'reward': 10.0, 'floor': 80.0, 'wins': 0},
        }
        self.assertEqual(store_v4(self.directory, json.dumps(ck).encode(), 'latest')['seq'], 500)
        for bad_trace in (
            {'points': [{'start': 1, 'end': 99, 'reward': 0, 'floor': 1, 'wins': 0}], 'pending': None},
            {'points': [], 'pending': {'start': 1, 'n': 100, 'reward': 0, 'floor': 1, 'wins': 0}},
            {'points': [], 'pending': {'start': 1, 'n': 2, 'reward': 0, 'floor': 1, 'wins': 3}},
        ):
            ck['progress']['trainTrace'] = bad_trace
            with self.subTest(bad_trace=bad_trace), self.assertRaises(ValueError):
                store_v4(self.directory, json.dumps(ck).encode(), 'latest')
