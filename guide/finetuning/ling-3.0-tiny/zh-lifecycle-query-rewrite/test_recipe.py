"""Small deterministic checks for evidence gates, chronology and replay integrity."""

import unittest

from confirmation import prompted

from evaluate import read_jsonl
from field_check import DATA, dataset, indexed, releases
from lifecycle_answer import Lifecycle
from release_lookup import lookup
from release_window import lookup_line
from verify_recipe import verify


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = read_jsonl(DATA / 'corpus.jsonl')
        cls.cases = indexed(DATA / 'cases.jsonl')
        cls.dialogues = indexed(DATA / 'inputs.jsonl')
        cls.search = Lifecycle()

    def test_timestamp(self):
        case, query = self.cases['t06'], self.dialogues['t06']
        self.assertIsNone(lookup(self.corpus, case, query, as_of=case['asked'])['record'])
        final = lookup(self.corpus, case, query)
        self.assertTrue(final['confirmed'])
        self.assertEqual(final['record']['published'][:10], '2025-06-18')
        with self.assertRaises(ValueError):
            lookup(self.corpus, case, query, as_of='2030-01-01T00:00:00Z')

    def test_unsupported_or_multiple_versions(self):
        first = self.dialogues['t01']
        result = lookup(self.corpus, self.cases['t01'], first, 'invented 1.9.0')
        self.assertEqual(result['mode'], 'calendar')
        self.assertFalse(result['confirmed'])
        second = dict(first, follow_up='1.9.0 和 1.10.0 何时发布？')
        self.assertEqual(lookup(self.corpus, self.cases['t01'], second)['reason'], 'ambiguous_versions')

    def test_unavailable_or_ambiguous_evidence(self):
        row = {'history': [{'role': 'user', 'content': 'Angular 19'}], 'follow_up': '哪天首发？'}
        self.assertIn('record', self.search.answer(row, 'Angular 19 首次正式发布'))
        for query in ('Angular 17 首次正式发布', 'Angular 19 Angular 17', 'Angular 19 停止维护', ''):
            self.assertNotIn('record', self.search.answer(row, query))
        row['history'][0]['role'] = 'assistant'
        self.assertNotIn('record', self.search.answer(row, 'Angular 19 首次正式发布'))

    def test_no_future_answers(self):
        rows = list(releases())
        self.assertEqual(len(rows), 20)
        self.assertEqual(sum(row['methods']['lookup']['at_question'] == 'correct' for row in rows), 1)
        self.assertEqual(len(list(dataset(DATA))), 20)

    def test_user_confirmation(self):
        dialogue = {'history': [{'role': 'user', 'content': 'NumPy 1.23，锁文件里写 1.25。'}],
                    'follow_up': '哪天发布？'}
        result = self.search.resolve(dialogue, 'NumPy 1.23 首次发布')
        self.assertNotIn('record', result)
        self.assertEqual(result['choices'], ['NumPy 1.23', 'NumPy 1.25'])
        with self.assertRaises(ValueError):
            self.search.resolve(dialogue, '', 'NumPy 1.24', 'release')
        answer = self.search.resolve(dialogue, '', 'NumPy 1.25', 'release')
        self.assertEqual(answer['record']['doc_id'], 'numpy-1.25-release')

    def test_assistant_version_requires_confirmation(self):
        dialogue = {'history': [{'role': 'user', 'content': '查一下 Next.js。'},
                                {'role': 'assistant', 'content': '官网用 11，后台用 13。'}],
                    'follow_up': '后台的哪天停维？'}
        result = self.search.resolve(dialogue, 'Next.js 13 停止维护')
        self.assertNotIn('record', result)
        self.assertEqual(result['choices'], [])
        self.assertEqual(result['unverified_context_choices'], ['Next.js 11', 'Next.js 13'])
        answer = self.search.resolve(dialogue, '', 'Next.js 13', 'eol')
        self.assertEqual(answer['record']['version'], '13')

    def test_aggregate_mismatch_fails(self):
        with self.assertRaises(ValueError):
            verify({'a': [0.452]}, {'a': [0.453]})

    def test_agreement_and_conflict(self):
        dialogue = {'history': [{'role': 'user', 'content': '灰度平台部署的是 Angular 17。主控中心部署的是 Angular 19。'}],
                    'follow_up': '灰度平台那一版哪天首次正式发布？'}
        self.assertEqual(prompted(self.search, dialogue, 'Angular 17 首次发布')['record']['version'], '17')
        for rewrite in ('Angular 19 首次发布', 'Angular 17 停止维护', ''):
            self.assertNotIn('record', prompted(self.search, dialogue, rewrite))
        dialogue['history'][0]['role'] = 'assistant'
        self.assertNotIn('record', prompted(self.search, dialogue, 'Angular 17 首次发布'))

    def test_upgrade_direction(self):
        dialogue = {'history': [{'role': 'user', 'content': '我们从 Electron 34 跳到了 38。'}],
                    'follow_up': '升级前的版本哪天首次发布？'}
        result = prompted(self.search, dialogue, 'Electron 34 首次发布')
        self.assertEqual(result['record']['version'], '34')
        dialogue['follow_up'] = '升级后的版本哪天首次发布？'
        self.assertNotIn('record', prompted(self.search, dialogue, 'Electron 34 首次发布'))

    def test_final_line_and_timestamp(self):
        case = {'project': 'example/repo', 'asked': '2025-01-01T00:00:00Z'}
        doc = dict(project=case['project'], published='2025-02-01T00:00:00Z', prerelease=False, tag='v2.3.0')
        row = {'history': [], 'follow_up': '请问 2.3 正式版什么时候发布？'}
        self.assertTrue(lookup_line([doc], case, row)['confirmed'])
        for candidate in (dict(doc, tag='v2.3.0-rc.1'), dict(doc, prerelease=True), dict(doc, tag='v2.3.1'),
                          dict(doc, project='unrelated/repo')):
            self.assertFalse(lookup_line([candidate], case, row)['confirmed'])
        self.assertFalse(lookup_line([doc], case, row, as_of=case['asked'])['confirmed'])
        self.assertFalse(lookup_line([doc, dict(doc, tag='v2.3')], case, row)['confirmed'])

    def test_rewrite_never_authorizes_date(self):
        case = {'project': 'example/repo', 'asked': '2025-01-01T00:00:00Z'}
        doc = dict(project=case['project'], published='2025-02-01T00:00:00Z', prerelease=False, tag='v2.3.0')
        row = {'history': [{'role': 'assistant', 'content': '2.3 还在测试。'}], 'follow_up': '什么时候发布？'}
        result = lookup_line([doc], case, row, '2.3 首次发布')
        self.assertFalse(result['confirmed'])
        self.assertNotIn('record', result)
        self.assertEqual(result['suggested_tags'], ['v2.3.0'])


if __name__ == '__main__':
    unittest.main()
