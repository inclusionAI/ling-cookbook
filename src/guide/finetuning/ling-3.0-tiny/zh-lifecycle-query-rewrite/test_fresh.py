"""Offline tests for repository separation, action costs and retained alternatives."""
from copy import deepcopy
import math
import unittest

from focus_data import lines
from fresh_check import F, decisions, evaluate, paired, validate_issue, verify
from refit import development, threshold
from dialogue_rules import fit
from dialogue_check import turns


class NewIssues(unittest.TestCase):
    def test_boundary(self):
        labels = [dict(status='ff')]*5
        values = [-4.,-2.,-2.,-1.,0.,1.,2.,3.,4.,5.]
        policy = threshold(values,labels)
        self.assertLess(policy['cutoff'],-2.)
        self.assertEqual(policy['caught'],9)
        self.assertEqual(threshold([1.]*10,labels)['cutoff'],0)
        self.assertRaises(ValueError,threshold,[math.nan]*10,labels)

    def test_chronology(self):
        x=lines(F/'inputs.jsonl')[0]
        y=lines(F/'labels.jsonl')[0]
        validate_issue(x,y)
        self.assertRaises(ValueError,validate_issue,{**x,'status':'ff'},y)
        self.assertRaises(ValueError,validate_issue,x,dict(y,offset=[2,1]))
        bad=deepcopy(y)
        bad['receipts'][0]['sha256']='changed'
        self.assertRaises(ValueError,validate_issue,x,bad)

    def test_paired_actions(self):
        rows=[dict(gold='10',repo='a/b',choices=dict(left='11',right='10')),
              dict(gold='11',repo='a/c',choices=dict(left='11',right='00'))]
        counts=turns(rows,'left')
        self.assertEqual((counts['wrong_queries'],counts['missed']),(1,0))
        self.assertEqual(turns(rows,'right')['missed'],2)
        self.assertEqual(paired(rows,'left','right')['pp'],0)
        self.assertRaises(ValueError,paired,[rows[0]]*2,'left','right')

    def test_bad_scores(self):
        x=lines(F/'inputs.jsonl')[0]
        p=lines(F/'scores.jsonl')[0]
        head,=lines(F/'head.json')
        self.assertRaises(ValueError,decisions,x,dict(p,id='bad'),{},head)
        self.assertRaises(ValueError,decisions,x,dict(p,tuned=[math.inf,0.]),{},head)
        self.assertRaises(ValueError,decisions,x,dict(p,native=[10.,10.]),{},head)

    def test_disjoint_repositories(self):
        verify()
        rows=evaluate(F/'scores.jsonl',F/'head.json')
        self.assertEqual(len(development()[0]),451)
        self.assertEqual(len(rows),202)
        self.assertEqual(len({r['repo'] for r in rows}),len(rows))
        self.assertEqual(sum(r['unanimous'] for r in rows),195)
        for k in ('hybrid','tuned'):
            raw,high=turns(rows,k),turns(rows,k+'90')
            self.assertGreaterEqual(high['wrong_queries'],raw['wrong_queries'])
            self.assertLessEqual(high['missed'],raw['missed'])


if __name__=='__main__':
    unittest.main()
