"""Build a private evaluation bundle from verified MemoryCritic v1 files. Python 3.10+."""
import hashlib
import json
import zipfile
from pathlib import Path

from retrieve import CRITIC_CACHE, MODEL, REVISION
from verify_critic import verify

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "critic"
RESULT = ROOT / "output" / "memorycritic-ddp-qlora.zip"
TARGET = ROOT / "output" / "memorycritic-eval-v1.zip"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf8")


def lines(name):
    return list(map(json.loads, (DATA / name).read_text("utf8").splitlines()))


def build():
    verify()
    cache = json.loads(CRITIC_CACHE.read_text("utf8"))
    assert (cache["model"], cache["revision"], cache["k"]) == (MODEL, REVISION, 10)
    stats = json.loads((DATA / "stats.json").read_text("utf8"))["splits"]
    with zipfile.ZipFile(RESULT) as z:
        assert z.testzip() is None
        run = json.loads(z.read("run.json"))
        assert run["train_sha"] == stats["train"]["sha256"]
        assert run["validation_sha"] == stats["validation"]["sha256"]
        assert run["best_epoch"] == 3 and run["strategy"] == "DDP"
        assert json.loads(z.read("metrics.json")) == json.loads(z.read("epoch-3-metrics.json"))
        cfg = json.loads(z.read("adapter/adapter_config.json"))
        assert cfg["base_model_name_or_path"] == run["model"]
        assert cfg["revision"] == run["revision"] and cfg["r"] == run["r"]
        files = {f"adapter/{name}": z.read(f"adapter/{name}") for name in (
            "adapter_config.json", "adapter_model.safetensors")}
    with zipfile.ZipFile(DATA / "memorycritic-sft.zip") as original:
        files["NOTICE.txt"] = original.read("NOTICE.txt")
    audit = lines("audit.jsonl")
    ids, vector_scores, key = {}, {}, []
    for split, size in [("validation", 239), ("test", 391)]:
        source = lines(split + ".jsonl")
        meta = sorted((a for a in audit if a["split"] == split), key=lambda a: a["line"])
        assert len(source) == len(meta) == size
        inputs, scores, labels = [], [], []
        for i, (r, row) in enumerate(zip(meta, source), 1):
            messages = row["messages"]
            assert i == r["line"] and json.loads(messages[1]["content"]) == r["input"]
            cid, score = cache["ranks"][r["question_id"]][r["candidate_rank"]-1]
            assert cid == r["candidate_id"]
            scores.append(score)
            assert [x["role"] for x in messages] == ["system", "user", "assistant"]
            assert json.loads(messages[-1]["content"]) == {"decision": r["decision"]}
            inputs.append({"line": i, "messages": messages[:2]})
            if split == "test":
                ids[r["id"]] = i
                key.append({k: r[k] for k in ("line", "question_id", "reason", "decision")})
            else:
                labels.append(r["decision"])
        files[split + "-inputs.jsonl"] = b"".join(encode(v) + b"\n" for v in inputs)
        vector_scores[split] = scores
        if split == "validation":
            files["validation-labels.json"] = encode(labels)
    pairs = {k: [] for k in ("flip", "stable")}
    for p in lines("pairs.jsonl"):
        if p["split"] == "test":
            # Leave the two sides unordered. Pair metadata never goes to the model.
            pairs[p["mode"]].append(sorted([ids[p["left"]], ids[p["right"]]]))
    assert [len(pairs[k]) for k in ("flip", "stable")] == [36, 103]
    assert len({a["question_id"] for a in key}) == 35
    files["test-scoring.json"] = encode(dict(rows=key, pairs=pairs))
    files["cosine.json"] = encode(vector_scores)
    manifest = dict(schema="memorycritic-eval/1", run=run, test_sha=stats["test"]["sha256"],
                    embedder=MODEL, embedder_revision=REVISION, training_zip_sha=digest(RESULT.read_bytes()),
                    sha256={name: digest(data) for name, data in files.items()})
    files["memorycritic-eval.json"] = encode(manifest)
    # Stable timestamps allow identical rebuilds with the same Python/zlib.
    if TARGET.exists():
        with zipfile.ZipFile(TARGET) as existing:
            if set(existing.namelist()) == set(files) and all(existing.read(k) == v for k, v in files.items()):
                print("Already built", TARGET)
                return
        raise FileExistsError(f"Different bundle already exists. Preserve it before rebuilding: {TARGET}")
    with zipfile.ZipFile(TARGET, "x") as z:
        for name, data in files.items():
            z.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(TARGET) as z:
        assert z.testzip() is None and all(z.read(k) == v for k, v in files.items())
    print(TARGET, TARGET.stat().st_size)
    print("Manifest SHA256", digest(files["memorycritic-eval.json"]))


if __name__ == "__main__":
    build()
