"""Stable split by repository, shared with the single-selection study."""
from hashlib import sha256


def fold(repo):
    return int(sha256(repo.lower().encode()).hexdigest(), 16) % 5
