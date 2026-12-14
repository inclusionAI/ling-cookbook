"""CPU checks for extraction, selection, provenance and identity of methods."""
import math
import unittest

from dialogue_check import D, decide, forced, majority, validate
from dialogue_query import suggest
from dialogue_rules import rule
from fit_dialogue import pair
from focus_data import lines


class TestDialogues(unittest.TestCase):
    def setUp(self):
        self.turns = ['更新到2.4.1后解决了', '2.4.2还会闪退']

    def test_four_actions(self):
        for v, expected in (([0,0],[]),([1,0],[1]),([-1,2],[2]),([1,3],[1,2])):
            result = suggest('org/pkg',self.turns,v)
            self.assertEqual([q['comment'] for q in result['searches']], expected)
            for q in result['searches']:
                self.assertIn(q['version'], self.turns[q['comment']-1])
                self.assertEqual(q['query'], 'repo:org/pkg is:issue "'+q['version']+'"')
                self.assertTrue(q['url'].startswith('https://github.com/search?type=issues&q=repo%3Aorg%2Fpkg'))

    def test_invalid_scope(self):
        for bad in (['x','y'], ['1.0','1.0'], ['1.0 和 2.0','3.0'], ['1.0']):
            self.assertRaises(ValueError,pair,bad)
        for project in ('a/b is:pr','../x','https://example.net'):
            self.assertRaises(ValueError,suggest,project,self.turns,[1,0])

    def test_distinct_estimands(self):
        self.assertEqual(decide([0,0]), '00')
        self.assertEqual(forced([0,0]), '10')
        self.assertEqual(majority(['11','00','01']),'01')
        self.assertRaises(ValueError,decide,[1,math.nan])
        self.assertRaises(ValueError,majority,['11','0','01'])

    def test_rules(self):
        self.assertGreater(rule('我也遇到了相同的问题，版本1.0'),0)
        self.assertLess(rule('1.0 没有遇到这个问题'),0)
        self.assertLess(rule('尝试升级到1.0看看是否解决了问题'),0)

    def test_provenance(self):
        x, y = [lines(D/(n+'.jsonl'))[0] for n in ('inputs','labels')]
        validate(x,y,True)
        self.assertRaises(ValueError,validate,x,{**y,'created':y['created'][::-1]},True)
        self.assertRaises(ValueError,validate,{**x,'label':y['status']},y,True)
        self.assertRaises(ValueError,validate,x,{**y,'urls':y['urls'][:1]*2},True)


if __name__ == '__main__':
    unittest.main()
