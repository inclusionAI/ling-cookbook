"""Small hand-verifiable counterexamples for the paired policies."""
import unittest
from itertools import permutations
from budget_check import budget_curve,decisions
from pair_policy import useful,discount,coverage,can_recover,bits
from pair_replay import compact,restore,strict_area


class PairedTest(unittest.TestCase):
    def test_compact_user_jsonl(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from pair_policy import read_states, digest, dump, lines, raw_digest, HERE, INDEX
        with TemporaryDirectory() as tmp:
            data=Path(tmp)
            folder=data/'cache/test'
            folder.mkdir(parents=True)
            source=data/'test-inputs.jsonl'
            source.write_bytes(b'{"turns":["1.0.2","1.0.3"],"id":"d1"}')
            rows=lines(source)
            state=folder/'states.bin'
            state.write_bytes(bytes(2*(3072*4+16)))
            dump(folder/'run.json',[dict(issues=1,dim=3072,index=INDEX,inputs=digest(source),
                 states=raw_digest(state),encoder=digest(HERE/'fit_dialogue.py'),exporter=digest(HERE/'cache_ling.py'))])
            self.assertEqual(read_states(folder,rows)[2],2)
            with self.assertRaises(ValueError):
                read_states(folder,[dict(id='d2',turns=rows[0]['turns'])])
            source.write_bytes(source.read_bytes().replace(b'1.0.2',b'1.0.4'))
            with self.assertRaises(ValueError):
                read_states(folder,lines(source))

    def test_review_short_numbers(self):
        from version_review import eligible
        self.assertFalse(eligible(dict(turns=['mAP=0.11','mAP 0.2'])))
        self.assertFalse(eligible(dict(turns=['FPS 0.6','fps 2.3'])))
        self.assertFalse(eligible(dict(turns=['v2.1','v2.1.3'])))
        self.assertTrue(eligible(dict(turns=['v2.1.3','v2.1.4'])))

    def test_select(self):
        self.assertEqual(bits([-.15,-.25],-.2),'10')
        self.assertEqual(bits([-.2,0],-.2),'01')

    def test_duplicate_cost(self):
        self.assertGreater(discount([3,2],0)[1],discount([1,-2],0)[0])
        self.assertLess(discount([3,2],.75)[1],discount([1,-2],.75)[0])
        self.assertEqual(discount([3,2],0)[0],discount([3,2],.75)[0])

    def test_strict_and_coverage(self):
        rows=[dict(gold='10',ranks=[5,4],choices={'m':'11'}),
              dict(gold='11',ranks=[1,0],choices={'m':'11'}),
              dict(gold='00',ranks=[1,1],choices={'m':'00'})]
        self.assertEqual([can_recover(x) for x in rows],[True,False,False])
        r=decisions(rows,'m')[0]
        self.assertEqual((r['exact'],r['strict'],r['extra'],r['missed']),(2,0,1,0))
        good=useful(rows)
        for order in permutations(range(6)):
            val=budget_curve(order,rows,good,'m')
            for i in range(7):
                p=set(order[:i])
                self.assertEqual(val['issues'][i],len({0,2}&p))
                self.assertEqual(val['strict'][i],int(0 in p and 1 not in p))

    def test_replication(self):
        good=[True,True,False,True]
        for order in permutations(range(4)):
            for weights in ([0,2],[2,0],[1,1],[3,1]):
                copies=[(i,j) for i in order for j in range(weights[i//2])]
                expected=sum(len({(slot//2,index) for slot,index in copies[:k] if good[slot]})
                             for k in range(1,len(copies)+1))/len(copies)
                self.assertEqual(coverage(order,good,weights),expected)

    def test_snapshot_rejects_tampering(self):
        p=dict(issues=[['p1','https://github.com/test/dummy/issues/1#issuecomment-1',1,[1,1],['10']*3]],
               orders={'m':[0,1]},choices={'m':'10'})
        self.assertEqual(restore(p)[0]['gold'],'10')
        p['orders']['m']=[0,0]
        with self.assertRaises(ValueError):restore(p)

    def test_strict_prefix_replication(self):
        for order in permutations(range(4)):
            for weights in ([0,2],[2,0],[1,1],[3,1]):
                copies=[(i,j) for i in order for j in range(weights[i//2])]
                for targets in ([2,3],[1,-1],[-1,2]):
                    masks={(i,j):0 for i in range(2) for j in range(weights[i])}
                    area=0
                    for slot,index in copies:
                        masks[slot//2,index]|=2>>(slot%2)
                        area+=sum(v==targets[i] for (i,_),v in masks.items())
                    self.assertEqual(strict_area(order,targets,weights),area/len(copies))


if __name__=='__main__':
    unittest.main()
