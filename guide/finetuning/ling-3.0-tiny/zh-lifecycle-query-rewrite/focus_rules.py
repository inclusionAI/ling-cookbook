"""No-Ling controls for version binding. Standard library only."""
from collections import Counter
from math import exp, sqrt
import re

from focus_data import VERSION, mask, versions

# A single pass over disjoint cue spans avoids counting 正常 inside 不正常.
GOOD = (r'不再出现|没有.{0,4}(?:报错|问题|现象|出现)|无此问题|无问题|没(?:有)?问题|没事|'
        r'没毛病|不会了|没有了|已修复|已经修复|修复了|恢复|可用|能用|好使|好了|解决|正常|可以|通过|ok|消失')
BAD = (r'不正常|不支持|无法正常|不能正常|不能用|不了|不行|不可以|不可用|不稳定|依旧|还是一样|'
       r'仍然|有.{0,3}问题|存在.{0,4}问题|闪退|白屏|黑屏|报错|错误|失败|异常|无法|不能|崩溃|'
       r'复现|失效|故障|卡住|出错|出现|bug')
CUES = re.compile(f'(?P<bad>{BAD})|(?P<good>{GOOD})', re.I)


def newer(text):
    a, b = versions(text)
    return int(tuple(map(int, a.split('.'))) < tuple(map(int, b.split('.'))))


def cue_choice(text):
    versions_in_text = list(VERSION.finditer(text))
    score = Counter()
    for cue in CUES.finditer(text):
        def distance(v):
            return (cue.start()-v.end() if v.end() <= cue.start() else 4+v.start()-cue.end())
        v = min(versions_in_text, key=distance)
        if 0 <= distance(v) <= 22:
            score[v[0]] += (1 if cue.lastgroup == 'bad' else -1)/(4+distance(v))
    a, b = versions(text)
    if score[a] == score[b]:
        return newer(text)
    return int(score[b] > score[a])


def features(text):
    # A/B-symmetric character 2..6-grams, sensitive to nearby negation and order.
    f = Counter()
    for reverse, sign in ((False, 1), (True, -1)):
        s = '^' + re.sub(r'\s+', '', mask(text, reverse).lower()) + '$'
        for length in range(2, 7):
            for i in range(len(s)-length+1):
                f[s[i:i+length]] += sign
    norm = sqrt(sum(v*v for v in f.values())) or 1
    return {key: count/norm for key, count in f.items() if count}


def dot(feats, weights):
    return sum(value*weights.get(key, 0.) for key, value in feats.items())


def classifier(train):
    """Fit L2 logistic regression on the same synthetic rows, with no pretrained features."""
    samples = [(features(row['text']), 1 if versions(row['text'])[0] == row['target'] else -1)
               for row in train]
    weights = Counter()
    for _ in range(140):
        grad = Counter()
        for x, y in samples:
            multiplier = y/(1+exp(y*dot(x, weights)))
            for k, v in x.items():
                grad[k] += multiplier*v
        for k in grad:
            weights[k] += 0.32 * (grad[k] - 0.05*weights[k])
    return weights


def controls(text, weights):
    prior = newer(text)
    score = dot(features(text), weights)
    return dict(first=0, last=1, newer=prior, older=1-prior, cues=cue_choice(text),
                ngram=int(score < 0) if score else prior,
                ngram_prior=int(score + (1-2*prior)*1.38629436112 < 0))
