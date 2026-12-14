"""Input validation, decisions and paired repository bootstrap."""
from collections import Counter
import math
from pathlib import Path
import re

from fit_dialogue import pair
from focus_data import lines


HERE = Path(__file__).resolve().parent


D = HERE/'dialogue'


METHODS = ('neither', 'both', 'first', 'last', 'rule', 'svm', 'hybrid', 'direct', 'inverse',
           'native', 'calibrated', 'tuned')


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def repo(url):
    m = re.fullmatch(r'https://github\.com/([\w.-]+/[\w.-]+)/issues/\d+#issuecomment-\d+', url, re.ASCII)
    if not m:
        raise ValueError('Malformed issue comment URL')
    return m[1].lower()


def majority(votes):
    check(len(votes) == 3 and all(re.fullmatch('[01]{2}', v) for v in votes), 'Invalid blind review')
    return ''.join('1' if col.count('1') >= 2 else '0' for col in zip(*votes))


def statuses(labels):
    return ''.join('1' if s == 'f' else '0' for s in labels)


def decide(scores):
    check(len(scores) == 2 and all(math.isfinite(v) for v in scores), 'Expected two finite logits')
    return ''.join('1' if v > 0 else '0' for v in scores)


def forced(scores):
    return '10' if scores[0] >= scores[1] else '01'


def validate(row, label, test):
    check(row['id'] == label['id'] and set(row) == {'id', 'turns'}, 'Alignment or leaked fields')
    pair(row['turns'])
    check(re.fullmatch('[fuw]{2}', label['status']), 'Unknown annotation')
    a, b = label['urls']
    check(repo(a) == repo(b) and a != b and a.split('#')[0] == b.split('#')[0], 'Thread mismatch')
    if test:
        first, second = label['offset']
        check(0 <= first < second < 100 and second-first <= 22 and
              label['created'][0] < label['created'][1], 'Not chronological')
    return repo(a)


def rates(rows, target='gold', key='choices'):
    methods = tuple(rows[0][key]) if rows else ()
    return dict(n=len(rows), repositories=len(set(x['repo'] for x in rows)),
                exact={k:sum(r[key][k] == r[target] for r in rows) for k in methods})


def turns(rows, k):
    c = Counter((a,b) for r in rows for a,b in zip(r['gold'], r['choices'][k]))
    tp, fp, fn = c['1','1'], c['0','1'], c['1','0']
    return dict(correct_queries=tp, wrong_queries=fp, missed=fn,
                precision=round(tp/max(1,tp+fp), 4), recall=round(tp/max(1,tp+fn), 4),
                clarify=sum(r['choices'][k] == '00' for r in rows),
                false_clarify=sum(r['choices'][k] == '00' and r['gold'] != '00' for r in rows))
