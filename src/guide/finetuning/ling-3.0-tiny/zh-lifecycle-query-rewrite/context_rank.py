"""Prefer an unambiguous version from the user's own words, without guessing a date."""

import argparse
import json
from pathlib import Path
import re

from evaluate import read_json, read_jsonl
from prepare_data import BM25


UNSAFE = re.compile(r'分别|各自|哪个|哪些|比较|对比|区别|还是|或者|不要|别查|不查|排除|不是|并非|而非|改成|改为|更正|写错|填错|跳过')
NUMBER = r'\d+(?:\.\d+)*'
CHINESE = re.compile(r'[\u3400-\u9fff]{3,}')


def cues(text):
    return {span[start:start + 3] for span in CHINESE.findall(text) for start in range(len(span) - 2)
            if not any(word in span[start:start + 3] for word in ('版本', '这个', '那个', '的是', '用的', '一版', '时候'))}


class ContextRanker:
    def __init__(self, corpus):
        self.bm25 = BM25(corpus)
        self.by_id = {doc['doc_id']: (doc['project'], doc['version']) for doc in corpus}
        if not corpus or len(self.by_id) != len(corpus):
            raise ValueError('A nonempty corpus with unique document IDs is required')
        self.known = set(self.by_id.values())
        self.names = {name.casefold(): name for name, version in self.known}
        options = '|'.join(map(re.escape, sorted(self.names, key=len, reverse=True)))
        self.pattern = re.compile(rf'(?<![\w.])({options})\s*v?({NUMBER})(?![a-z0-9_.-])', re.I | re.ASCII)

    def mentions(self, text):
        return {(self.names[match[1].casefold()], match[2]) for match in self.pattern.finditer(text)}

    def anchor(self, history, question):
        if UNSAFE.search(question):
            return None
        direct = self.mentions(question)
        if direct:
            return next(iter(direct)) if len(direct) == 1 and direct <= self.known else None
        if re.search(r'\d+\.\d+|\d+\s*版', question):
            return None
        overlaps = set()
        signals = cues(question)
        for turn in history:
            if turn['role'] != 'user':
                continue
            for phrase in re.split(r'[。！？；;!?\n]', turn['content']):
                if signals.isdisjoint(cues(phrase)):
                    continue
                entities = self.mentions(phrase)
                if not entities:
                    continue
                if UNSAFE.search(phrase) or len(entities) != 1 or not entities <= self.known:
                    return None
                overlaps.update(entities)
        return next(iter(overlaps)) if len(overlaps) == 1 else None

    def rank(self, query, anchor=None, depth=10):
        if anchor is None:
            return self.bm25.rank(query, depth)
        ranked = self.bm25.rank(' '.join((query, *anchor)), len(self.by_id))
        return sorted(ranked, key=lambda ident: self.by_id[ident] != anchor)[:depth]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dialogue', type=Path, required=True)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--query', help='One model rewrite. Omit to use the follow-up alone.')
    args = parser.parse_args()
    case = read_json(args.dialogue)
    docs = read_jsonl(args.corpus)
    ranker = ContextRanker(docs)
    anchor = ranker.anchor(case['history'], case['follow_up'])
    by_id = {doc['doc_id']: doc for doc in docs}
    hits = ranker.rank(args.query or case['follow_up'], anchor)
    print(json.dumps({'anchor': anchor, 'candidates': [by_id[key] for key in hits]}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
