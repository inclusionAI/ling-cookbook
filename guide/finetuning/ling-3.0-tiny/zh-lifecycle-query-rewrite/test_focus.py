import unittest
from focus_check import scores, rebuild, summarize
from focus_data import mask, train, versions
from focus_query import replay, suggestion
from focus_rules import newer


class FocusTests(unittest.TestCase):
    def test_names_and_shapes(self):
        for t in ('1.2', '1.2和2.3和2.4', '1.2，1.2'):
            with self.assertRaises(ValueError):
                versions(t)
        for values in ([float('nan'), 1.0], [0.]):
            with self.assertRaises(ValueError):
                scores(values)
        self.assertEqual(newer('0.9与0.10'), 1)
        self.assertEqual(mask('3.0好，1.5坏，还是3.0好', True), '【B】好，【A】坏，还是【B】好')

    def test_training(self):
        cases = list(train())
        self.assertEqual(len({mask(r['text']) for r in cases}), 130)
        self.assertEqual(sum(versions(r['text'])[0] == r['target'] for r in cases), 65)

    def test_query(self):
        out = suggestion('org/repo', '3.4.1报错，3.4.2恢复', [1, 3], [3, 1])
        self.assertEqual(out['candidate'], '3.4.1')
        self.assertEqual(out['query'], 'repo:org/repo is:issue "3.4.1"')
        self.assertNotIn('报错', out['url'])
        with self.assertRaises(ValueError):
            suggestion('user/repo is:pr', '1.2，1.3', [1, 2], [1, 2])

    def test_consistency(self):
        cases = rebuild()
        self.assertEqual(len(cases), 195)
        self.assertEqual(summarize(cases)['newer']['balanced'], 0.5)
        for row in cases[::11]:
            self.assertEqual(row['selected'], replay(row['id'])['candidate'])

    def test_repository_separation(self):
        from ticket_check import read_panel, train_set, repo
        from ticket_query import suggest
        train = train_set()
        test = read_panel(False)
        self.assertFalse({repo(r).lower() for r in train} & {repo(r).lower() for r in test})
        for row in test:
            trial = suggest(row['repo'], row['text'], row['choices'])
            self.assertEqual(row['url'], trial['url'])
            self.assertIn(trial['candidate'], versions(row['text']))


if __name__ == '__main__':
    unittest.main()
