"""Semantic tests on synthetic inputs plus regression checks on the pinned public rows."""
from copy import deepcopy
import unittest

from dialogue_check import D, METHODS
from focus_data import lines
from search_replay import (action_counts, attach_search, panel, predictions, rank,
                           reachable, retrieve)


class Search(unittest.TestCase):
    def test_missed_or_missing(self):
        self.assertFalse(reachable('00', [1, 1], 5))
        self.assertFalse(reachable('11', [1, 0], 5))
        self.assertFalse(reachable('11', [1, 4], 1))
        self.assertTrue(reachable('11', [1, 5], 5))
        self.assertRaises(ValueError, reachable, '10', [None, 1], 5)

    def test_overselect(self):
        choices = dict.fromkeys(METHODS, '11')
        choices['rule'] = '01'
        choices['native'] = '10'
        x = [dict(choices=choices, gold='10', repo='a/b', ranks=[1, 1])]
        s = retrieve(x, 'gold', 5)
        self.assertEqual(s['ceiling'], 1)
        self.assertEqual(s['exact']['native'], 1)
        self.assertEqual(s['exact']['tuned'], 0)
        self.assertEqual(s['exact']['rule'], 0)
        self.assertEqual(action_counts(x, 'tuned')['wrong_queries'], 1)

    def test_invalid_snapshot(self):
        hit = dict(version='1.2', total=12, top=[9, 8, 34, 11, 12])
        self.assertEqual(rank(hit, '1.2', 34), 3)
        self.assertEqual(rank(hit, '1.2', 7), 0)
        self.assertRaises(ValueError, rank, hit, '1.1', 9)
        self.assertRaises(ValueError, rank, dict(hit, top=[7,7]), '1.2', 7)

    def test_invalid_prediction(self):
        v = lines(D/'external.jsonl')[0]
        self.assertRaises(ValueError, predictions, v, 'other')
        for key in ('native', 'tuned'):
            self.assertRaises(ValueError, predictions, {**v, key:[1,float('inf')]}, v['id'])
        self.assertRaises(ValueError, predictions, dict(v,native=[1e5,1e5]), v['id'])

    def test_published_rows(self):
        rows, meta = panel(D/'external.jsonl')
        self.assertEqual(sum(meta['queries'].values()), len(rows)*2)
        self.assertEqual(meta['comments'], 442)
        self.assertEqual(sum(r['gold'] == r['choices']['tuned'] for r in rows), 174)
        self.assertEqual(retrieve(rows,'gold',5)['exact']['tuned'], 69)
        self.assertEqual(retrieve(rows,'blind',5)['exact']['tuned'], 71)
        changed = deepcopy(rows)
        changed[0]['versions'][0] = '999.999'
        self.assertRaises(ValueError, attach_search, changed)


if __name__ == '__main__':
    unittest.main()
