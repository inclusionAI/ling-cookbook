"""Version pattern and newline-stable JSON Lines helpers."""
import hashlib
import json
import re


VERSION = re.compile(r'(?<![\d.])\d{1,3}(?:\.\d{1,5}){1,3}(?!\d|\.\d)')


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def dump(path, records):
    path.write_bytes(b''.join((json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n').encode() for row in records))


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
