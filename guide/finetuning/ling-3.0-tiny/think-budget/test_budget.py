import unittest
from decimal import Decimal
import tempfile
from pathlib import Path
from budget import evaluate, extract, label, metrics, write, quota, batch_routes


def sample():
    return [dict(id='sample', split='train', question='2+2',gold='4',arm=i,
                 prompt_tokens=100, tokens=n,text=s,correct=ok)
            for i,(s,n,ok) in enumerate([('5',2,False),('2+2\n#### 4',10,True),('#### 4',8,True)])]


class Tests(unittest.TestCase):
    def test_fixed_quota(self):
        route = quota(list(reversed(range(10))))
        self.assertEqual(route,[2]*3+[1]*5+[0]*2)

    def test_assignment(self):
        import itertools
        import random
        rng = random.Random(13)
        for _ in range(12):
            scores = [[rng.random() for _ in range(3)] for _ in range(5)]
            def total(arms):
                return sum(score[a] for score,a in zip(scores,arms))
            arms = batch_routes(scores)
            self.assertEqual(sorted(arms),[0,1,1,1,2])
            self.assertAlmostEqual(total(arms),max(total(x) for x in itertools.permutations(arms)))

    def test_parser(self):
        self.assertEqual(extract('−1,200.5',0),Decimal('-1200.5'))
        self.assertEqual(extract('42\n#### **$1,200**',1),1200)
        for s in ['3+4=7','#### 12 and 5','####','#### 1/2','#### 4,0']:
            self.assertIsNone(extract(s,1))

    def test_target(self):
        records = sample()
        self.assertEqual(label(records)['label'],2)
        records[1]['tokens']=8
        self.assertEqual(label(records)['label'],1)
        for item in records:
            item.update(text='8',correct=False)
        row = label(records)
        self.assertIsNone(row['label'])
        self.assertEqual(metrics([row],[1])['accuracy'],0)

    def test_reject_mismatch(self):
        records=sample()
        records[1]['question']='different question'
        with self.assertRaises(ValueError):
            label(records)

    def test_replay(self):
        from contextlib import redirect_stdout
        import io
        rows=[label(sample())]
        with tempfile.TemporaryDirectory() as folder,redirect_stdout(io.StringIO()):
            root=Path(folder)
            write(root/'val.jsonl',rows)
            write(root/'test.jsonl',rows)
            write(root/'predictions.jsonl',[dict(id='sample',router_tokens=6,
                                 base_scores=[2,0,1],lora_scores=[0,1,2],
                                 base_raw=0,lora_raw=2,base=1,lora=2)])
            scores=evaluate(root)['scores']
            self.assertEqual(scores['base_raw']['hits'],0)
            self.assertEqual(scores['lora']['decode'],8)
            self.assertEqual(scores['oracle']['hits'],1)


if __name__=='__main__':
    unittest.main()
