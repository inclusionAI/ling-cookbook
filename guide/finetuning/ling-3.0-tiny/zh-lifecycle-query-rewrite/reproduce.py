"""One local smoke test. Add --refit in the full archive to retrain on CPU."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from evaluate_triage import PRIMARY, rebuild, report
from triage import HERE, check, digest, plan, lines, read, load_views, write


def validate(root):
    manifest = root / "SHA256SUMS"
    if manifest.exists():
        entries = manifest.read_text(encoding="utf8").splitlines()
        for line in entries:
            expected, name = line.split("  ", 1)
            file = (root / name).resolve()
            check(file.is_relative_to(root) and digest(file.read_bytes()) == expected, "File changed " + name)
        print("Checked", len(entries), "file hashes")


def replay(bootstrap=False):
    import test_triage
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_triage)
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    check(result.wasSuccessful(), "Offline tests failed")
    snapshot = read(HERE / "snapshot.json")
    summary, curves = report(snapshot, bootstrap=bootstrap)
    for name in ("early+R","native_set+R","native3+R", "native_role+R", "rules_svm+R","calibrated+R","expanded+R","expanded_cal+R",
                 "head1053+R","joint+R","first+R","reduced+R","projection+R","transfer+R",PRIMARY):
        stats = summary["methods"][name]
        print(name, "mean at 1..100", round(stats["early"],3), "covered at 100", curves[name]["covered"][100],
              "mean", round(stats["mean"], 3), "mean strict", round(stats["mean_strict"], 3))
    if bootstrap:
        for name, row in summary["paired"].items():
            for key, p in row.items():
                print(PRIMARY, "minus", name, key, round(p["gain"], 3), [round(t, 3) for t in p["interval"]])
    return snapshot


def refit(snapshot):
    from comparison import score
    from train_sets import train, panel
    records = HERE / "records"
    check((records / "dev.bin").is_file(), "Extract the full reproduction archive before --refit")
    from role import read_roles
    from joint_state import load_pairs
    cfg = read(HERE / "config.json")
    parts = panel(records,cfg)
    model, _ = train(records, cfg, parts=parts)
    matched, _ = train(records, cfg, with_state=False, parts=parts)
    del parts
    check(matched==read(records/"matched.json"), "Changed same-pass control weights")
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        write(out / "weights.json", model)
        exact = (out / "weights.json").read_bytes() == (HERE / "weights.json").read_bytes()
        predictions = score(records, records / "test.bin", model, reduced=matched)
        write(out / "test.json", predictions)
        same = (out / "test.json").read_bytes() == (records / "predictions.json").read_bytes()
        print("Identical weights", exact, "identical scores and decisions", same)
        check(rebuild(records, out / "test.json") == snapshot, "The refit changed the snapshot")
    rows = lines(records / "test-inputs.jsonl")
    roles = read_roles(rows, records/"test-role.bin")
    context = {r['id']:v for r,v in zip(rows,load_pairs(rows,records/'test-state.bin'),strict=True)}
    queue = plan(rows, load_views(rows, records / "test.bin", model["views"]), model, read(records / "projects.json"), 2 * len(rows), roles, context)
    for request, position in zip(queue, snapshot["orders"][PRIMARY], strict=True):
        check(request["id"] == rows[position // 2]["id"] and request["position"] == 1 + position % 2,
              "Queue mismatch")
    print("All score orders, per-issue decisions and the full request queue verified.")


def followup(bootstrap=False):
    import evaluate_triage as metrics
    from timing import compare
    sample=read(HERE/"followup.json")
    check(len(sample["issues"])==280,"Wrong follow-up")
    first=read(HERE/"snapshot.json")
    def repos(batch):
        return {r["url"].lower().rsplit("/issues/",1)[0] for r in batch["issues"]}
    check(not repos(first).intersection(repos(sample)),"Overlapping samples")
    original=metrics.COMPARE
    methods=tuple(k for k in sample["orders"] if k.endswith("+R") and k!=PRIMARY)
    try:
        metrics.COMPARE=methods
        result, data=metrics.report(sample,bootstrap=bootstrap)
    finally:
        metrics.COMPARE=original
    print("Follow-up, 280 different repositories. The two studies use different candidates.")
    print("method          mean coverage  mean strict  coverage@100  strict@100")
    for k in (PRIMARY,*methods):
        r=result['methods'][k]
        print(f"{k:18} {r['mean']:10.3f} {r['mean_strict']:10.3f} {data[k]['covered'][100]:11} {data[k]['strict'][100]:12}")
    for k,v in result.get("paired",{}).items():
        print("Revised minus",k,v["mean"],v["mean_strict"])
    t=compare(sample,"early+R",560)
    print("Strict change",t['strict'],"correct",t['necessary'],"extra",t['unnecessary'],"dual",t['both_strict'])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--followup",action="store_true",help="Replay the separate revision on 280 new repositories")
    parser.add_argument("--bootstrap", action="store_true")
    args = parser.parse_args()
    validate(HERE)
    if args.followup:
        check(not args.refit,"Use revise.py --refit in the CPU archive for the follow-up")
        followup(args.bootstrap)
        sys.exit(0)
    saved = replay(args.bootstrap)
    if args.refit:
        refit(saved)
