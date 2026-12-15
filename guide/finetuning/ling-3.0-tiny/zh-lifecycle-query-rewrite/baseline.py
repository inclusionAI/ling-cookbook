"""Frozen per-comment rules and a supervised character SVM. Python standard library only."""
from collections import Counter, defaultdict
import math
import re

from triage import VERSION, digest, selected
from train_triage import repository, select_cutoff

# Consume negated spans before matching a positive cue. Keep secondary failures after a fix.
OK = re.compile(r'没(?:有)?(?:再|遇到|发现|碰到|出现|复现|什么|了|这个|这个现象|这样|同样|该|过|此|任何|类似|的|大){0,5}'
                r'(?:问题|复现|现象|异常|报错|发生|bug|错误|出现)|无(?:此|任何|什么)?(?:异常|问题|错误)|'
                r'不(?:再|会)(?:出现|报错|复现|发生)|问题(?:已经|已)?(?:消失|没了|解决|修复)|'
                r'(?:已经|已|解决了|修复了|修好了|解决|修复)(?:经|修复|解决|好|掉|这个|此|了|的|该){0,4}(?:问题|bug|错误)|'
                r'不影响|能正常|可以正常|恢复正常|修复了|已解决|已修复|能用|没事|正常(?:使用|工作)|稳定运行', re.I)
BAD = re.compile(r'遇到|碰到|同样(?:的)?(?:问题|错误|现象|情况)|相同(?:的)?(?:问题|错误)|一样的(?:问题|错误)|'
                 r'我也(?:是|有)|我也一样|同上|也[有会报]|也这样|(?:还有|仍有|存在|有)(?:这个|同样的|此|这个|类似|该|些)?(?:问题|[bB][uU][gG])|'
                 r'仍然|依旧|依然|还在|还[是没]|仍[有不存]|没解决|未解决|没修|不支持|不了|不到|'
                 r'不(?:能|行|正常|起来|开|显示|生效|成功|兼容|工作|稳定|进去|下降|可用|可以|见了|动|出来)|'
                 r'没(?:有)?(?:用|反应|效果|显示|法|成功|生效|数据|变化)|'
                 r'无(?:法|效|反应|响应)|报(?:错|这个|相同|同样)|崩|白屏|黑屏|卡(?:住|死|顿)|闪退|空白|失效|'
                 r'失败|出错|错误|复现|异常|出[现了]问题|故障|丢失|bug|死机|\bcrash\b|超时|掉帧|^\+1', re.I)
QUESTION = re.compile(r'(?:是否|有没有|会不会|确认下|能否|可以|试试看|能够|还会|试一下|看看|再试|是不是|问一下).{0,15}'
                      r'(?:问题|复现|报错|出现|不行|解决|用不了)|(?:问题|报错|解决|复现|修复|失效|故障|正常)(?:了|的)?[吗么嘛呢]')
PROOF = re.compile(r'遇到|碰到|同样|依然|依旧|仍然|我也|还是|试了|我这|闪退|死机|卡死|白屏|黑屏|崩溃|没解决|也不|打不开|直接报错')


def rule(t):
    t = VERSION.sub('#', re.sub(r'\s+', '', t))
    stripped = OK.sub(' ', t)
    hits = len(BAD.findall(stripped))
    if re.search(r'同问\+1|^\+1.*(?:求支持|希望)', stripped) and not PROOF.search(stripped):
        hits = 0
    if QUESTION.search(stripped) and not PROOF.search(stripped):
        hits = 0
    return min(3, hits) if hits else (-2 if OK.search(t) else -1)


def features(t):
    s = '^'+VERSION.sub('#', re.sub(r'\s+', '', t.lower()))+'$'
    c = Counter(s[i:i+n] for n in range(1, 5) for i in range(len(s)-n+1))
    norm = math.sqrt(sum(v*v for v in c.values()))
    result = {k: v/norm for k, v in c.items()}
    result['__bias'] = 0.35
    return result


def fit(rows, gold):
    """Dual coordinate descent, L2-regularized linear SVM, C=4."""
    data = [(features(t), 1 if s == 'f' else -1)
            for r, y in zip(rows, gold, strict=True) for t, s in zip(r['turns'], y['status'], strict=True)]
    alpha, w = [0.]*len(data), defaultdict(float)
    for _ in range(30):
        for i, (x, y) in enumerate(data):
            margin = sum(v*w[k] for k, v in x.items()) * y
            new = min(4., max(0., alpha[i]+(1-margin)/(1+0.35**2)))
            if abs(new-alpha[i]) > 1e-7:
                for k, v in x.items():
                    w[k] += (new-alpha[i])*y*v
                alpha[i] = new
    return w


def controls(turns, weights):
    cues = [rule(t) for t in turns]
    svm = [sum(v*weights.get(k, 0.) for k, v in features(t).items()) for t in turns]
    return dict(rule=cues, svm=svm, hybrid=[s+0.5*r for s, r in zip(svm, cues)])


def combine(scores, weight, scale):
    return [(s + weight * r) * scale for s, r in zip(scores["svm"], scores["rule"])]


def calibrate(rows, labels, cfg):
    """Select the blend from the same training folds, with no access to test text."""
    groups = [int(digest(repository(t).encode()), 16) % cfg["folds"] for t in labels]
    truth = [{"status": t["gold"].replace("1", "f").replace("0", "u")} for t in labels]
    predictions = [None] * len(rows)
    for group in range(cfg["folds"]):
        model = fit([x for x, g in zip(rows, groups) if g != group],
                    [y for y, g in zip(truth, groups) if g != group])
        for i, row in enumerate(rows):
            if groups[i] == group:
                predictions[i] = controls(row["turns"], model)

    def loss(params):
        return sum(math.log1p(math.exp((1 - 2 * int(b)) * v))
                   for t, r in zip(labels, predictions)
                   for b, v in zip(t["gold"], combine(r, *params)))

    grid = [(w, s) for w in (0, .125, .25, .5, 1) for s in (.5, 1, 1.5, 2, 3, 4)]
    params = min(grid, key=loss)
    cutoff = select_cutoff([combine(p, *params) for p in predictions], labels, cfg["cutoffs"])
    return fit(rows, truth), params, cutoff
