"""Construct a GitHub issue search without sending it."""
from urllib.parse import quote


def query(project, version):
    # Return a search suggestion. Existence of results and root cause are not inferred.
    text = f'repo:{project} is:issue "{version}"'
    return dict(query=text, url='https://github.com/search?type=issues&q='+quote(text, safe=''))
