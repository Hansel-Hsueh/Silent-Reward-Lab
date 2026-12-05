from unittest import TestCase

from frame_budget import cache_mib, MIB, training_cache_mib


class FrameBudgetTest(TestCase):
    def test_space_for_other_processes(self):
        for total, free, budget in [(32*1024, 7*1024, 768), (32*1024, 4*1024, 384),
                                    (32*1024, 1536, 192), (8*1024, 6*1024, 192),
                                    (32*1024, 800, 96), (32*1024, 500, 48),
                                    (32*1024, 100, 0), (32*1024, 0, 0)]:
            with self.subTest(total=total, free=free):
                self.assertEqual(cache_mib(total*MIB, free*MIB), budget)
        self.assertEqual(cache_mib(0, 0), 192)
        self.assertIn(training_cache_mib(), (0, 48, 96, 192, 384, 768))
