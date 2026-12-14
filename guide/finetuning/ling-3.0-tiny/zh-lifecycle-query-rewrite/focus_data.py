"""Generate training contrasts. No issue text or labels are read."""
import hashlib
import json
import re
from pathlib import Path

VERSION = re.compile(r'(?<![\d.])\d{1,3}(?:\.\d{1,5}){1,3}(?!\d|\.\d)')
ROOT = Path(__file__).resolve().parent / 'focus'
FAIL = ('导出直接闪退', '一直卡在加载中', '无法打开项目', '复制内容为空', '启动报错',
        '点了没有反应', '窗口显示不全', '还是连不上', '同步失败', '出现白屏', '搜不到东西', '不能登录')
GOOD = ('就好了', '正常', '反而可以', '就没有这个现象', '一切正常', '没有问题',
        '能用', '可以正常工作', '完全没事', '一直很稳定', '没碰到过', '没毛病')
# x is the affected version, y the working version. Balance both discourse orders.
PATTERNS = (
    ('{x}{f}，{y}{g}', '{y}{g}，{x}{f}'),
    ('从{x}退回到{y}{g}。', '从{y}切到{x}之后才{f}。'),
    ('试了{x}，会{f}。换成{y}{g}。', '试了{y}，{g}。再换成{x}还是会{f}。'),
    ('升级到{x}之后出现的，之前用{y}{g}', '之前用{y}{g}，升到{x}就开始了'),
    ('我的是{x}，回滚{y}后问题消失', '我降到了{y}，解决了在{x}遇到的错误'),
    ('{x}有这个问题，而{y}没有', '{y}没有这个问题，但{x}有'),
    ('在{x}能复现，到了{y}已经修了', '已经在{y}修复了，原来在{x}上能复现'),
    ('{x}不行，重装了{y}才行', '{y}可以，但{x}不行'),
    ('只有{x}这样，别的比如{y}{g}', '只有{y}{g}，另外那个{x}还是{f}'),
    ('在{x}上{f}的问题，更新到{y}解决了', '更新到{y}就解决了，之前{x}会{f}'),
    ('确认{x}存在此问题，已降级至{y}临时规避', '暂时先用{y}解决，{x}还是一样'),
    ('{x}版本开始就有这 bug，退一个版本到{y}没了', '退回{y}恢复正常，这种情况是在{x}才有的'),
    ('本地复测 {x} 失败 / {y} 通过', '本地复测 {y} 通过 / {x} 失败'),
    ('同样的环境，{x} 还是不行。{y} OK', '同样的环境，{y} OK，{x} 还是不行'),
    ('用{x}又遇到了，切回{y}就不会了', '切回{y}就不会了，{x}必现'),
    ('换{x}后{f}，切回{y}就没再出现。', '原来{y}没有，换到{x}后{f}。'),
)


def versions(text):
    pair = tuple(dict.fromkeys(VERSION.findall(text)))
    if len(pair) != 2 or tuple(map(int, pair[0].split('.'))) == tuple(map(int, pair[1].split('.'))):
        raise ValueError('Expected two distinct versions of one component')
    return pair


def mask(text, reverse=False):
    a, b = versions(text)[::(-1 if reverse else 1)]
    return VERSION.sub(lambda m: '【A】' if m[0] == a else '【B】', text)


def train():
    seen = set()
    for i, patterns in enumerate(PATTERNS):
        for j in range(8):
            x, y = f'7.{j}.3', f'7.{j}.4'
            if j % 2:
                x, y = y, x
            for template in patterns:
                t = template.format(x=x, y=y, f=FAIL[(i+j) % len(FAIL)], g=GOOD[(3*i+j) % len(GOOD)])
                masked = mask(t)
                if masked not in seen:
                    seen.add(masked)
                    yield dict(id=f's{len(seen):03}', text=t, target=x)


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def dump(path, records):
    path.write_bytes(b''.join((json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n').encode() for row in records))


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


if __name__ == '__main__':
    ROOT.mkdir(exist_ok=True)
    dump(ROOT / 'train.jsonl', train())
    print(len(list(train())), 'unique training contrasts')
