"""Optional online teacher rollouts. Only accepts simulated training cases."""
import argparse
import http.client
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from netops import GROUPS, cases, compact, episode, parse


class Teacher:
    def __init__(self, limit):
        base = os.environ["TEACHER_BASE_URL"].rstrip("/")
        url = urlsplit(base)
        if (url.scheme != "https" or not url.hostname or url.username is not None
                or url.password is not None or url.query or url.fragment):
            raise ValueError("Provide the provider's HTTPS base URL without credentials.")
        self.host = url.hostname
        self.port = url.port or 443
        self.path = url.path + "/chat/completions"
        self.zenmux = self.host == "zenmux.ai"
        if self.zenmux and (self.path != "/api/v1/chat/completions" or self.port != 443):
            raise ValueError("ZenMux requires https://zenmux.ai/api/v1")
        default_model = "deepseek/deepseek-v4.1-flash" if self.zenmux else "deepseek-flash"
        self.model = os.environ.get("TEACHER_MODEL", default_model)
        self.remaining = limit
        self.requests = 0
        self.key = os.environ["TEACHER_API_KEY"].strip()
        if not self.key or any(c.isspace() for c in self.key):
            raise ValueError("Invalid API key format")

    def __call__(self, history):
        if self.remaining <= 0:
            raise RuntimeError("Request cap reached. Only completed groups have been saved.")
        self.remaining -= 1
        # Relay observations as text, since JSON actions do not have native tool_call_id.
        messages = [dict(role="user", content="工具返回：" + m["content"])
                    if m["role"] == "tool" else m for m in history]
        payload = dict(model=self.model, messages=messages, max_tokens=128,
                       response_format={"type": "json_object"})
        if self.zenmux:
            payload["reasoning"] = {"enabled": False}
        else:
            payload["thinking"] = {"type": "disabled"}
        # One verified HTTPS request, no redirects and no automatic retries.
        self.requests += 1
        conn = http.client.HTTPSConnection(self.host, self.port, timeout=60)
        try:
            conn.request("POST", self.path, body=compact(payload).encode("utf8"),
                         headers={"Content-Type": "application/json",
                                  "Authorization": "Bearer " + self.key})
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"Teacher HTTP {response.status}. Check provider settings.")
            choice = json.loads(response.read())["choices"][0]
        finally:
            conn.close()
        content = choice["message"]["content"]
        if choice["finish_reason"] != "stop" or not isinstance(content, str) or not content.strip():
            raise ValueError("Empty or truncated teacher response.")
        return compact(parse(content))


def accept(run):
    counts = run["counts"]
    return (run["outcome"] == "success" and counts.get("repeat", 0) == 0
            and counts.get("calls", 0) == counts.get("valid", 0))


def collect(policy, group_count, dest):
    if not 1 <= group_count <= GROUPS["train"]:
        raise ValueError("Invalid training group count")
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError("Choose a new output to preserve the prior teacher sample.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    kept = []
    population = list(cases("train"))
    for group in range(group_count):
        for case in population[group * 8:(group + 1) * 8]:
            run = episode(case, policy)
            if accept(run):
                actions = [parse(msg["content"]) for msg in run["messages"]
                           if msg["role"] == "assistant"]
            else:
                actions = None
            kept.append(actions)
        tmp = dest.with_name(dest.name + ".tmp")
        record = dict(model=policy.model, actions=kept)
        if hasattr(policy, "requests"):
            record["requests"] = policy.requests
        tmp.write_text(compact(record) + "\n", encoding="utf8")
        tmp.replace(dest)
        print(f"{len(kept)} attempted | {sum(a is not None for a in kept)} accepted", flush=True)


def mix(path):
    """Replay every stored action, rebuilding observations locally. Keep split size fixed."""
    bundle = json.loads(Path(path).read_text(encoding="utf8"))
    actions = bundle["actions"]
    population = list(cases("train"))
    if not actions or len(actions) % 8 or len(actions) > len(population):
        raise ValueError("Expected complete eight-case training groups")
    rows, accepted, changed = [], 0, 0
    for i, case in enumerate(population):
        ref = episode(case)
        if i < len(actions) and actions[i] is not None:
            steps = iter(actions[i])
            trace = episode(case, lambda _: compact(next(steps, None)))
            if not accept(trace) or list(steps):
                raise ValueError(f"Invalid teacher trajectory at index {i}")
            accepted += 1
            changed += int(trace["messages"] != ref["messages"])
            rows.append(trace)
        else:
            rows.append(ref)
    if not accepted:
        raise ValueError("No valid trajectories. Keep the reference-only dataset.")
    return rows, dict(model=bundle["model"], attempted=len(actions), accepted=accepted,
                      changed=changed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", type=int, default=1)
    parser.add_argument("--max-requests", type=int, default=64)
    parser.add_argument("--output", default="data/teacher.json")
    args = parser.parse_args()
    collect(Teacher(args.max_requests), args.groups, args.output)
