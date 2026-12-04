# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Compare long-history rewrites and evidence routing on fixed BM25 inputs."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import fmean

from evaluate import digest, frozen_inputs, read_json, read_jsonl, write_json, write_jsonl
from prepare_data import ndcg
from evidence_ranker import EvidenceRanker

METHODS=("raw","base","qlora","base_recent","qlora_recent","existing","evidence")


def only_input(row):
    return {"history":row["history"],"follow_up":row["follow_up"]}


def prediction_map(rows,predictions):
    known={row["id"]:row for row in predictions}
    if len(known)!=len(predictions) or known.keys()!={row["id"] for row in rows}:
        raise ValueError("Prediction IDs must match the frozen cases")
    return known


def group_scores(rows, method):
    paired=defaultdict(list)
    for row in rows:
        paired[row["pair_id"]].append(row["scores"][method])
    if any(len(values)!=2 for values in paired.values()):
        raise ValueError("Two paraphrases are required per pair")
    limits=[min(values) for values in paired.values()]
    return {"mean_nDCG@10":fmean(row["scores"][method] for row in rows),
            "pair_min_nDCG@10":fmean(limits),"pairs_both_hit_top10":sum(value>0 for value in limits)}


def score_new(corpus, rows, predictions):
    router=EvidenceRanker(corpus)
    lookup=prediction_map(rows,predictions)
    records=[]
    for row in rows:
        data=lookup[row["id"]]
        query=only_input(row)
        views=data["queries"]
        if views["full"]["raw"]!=row["follow_up"] or set(views["recent"])!={"base","qlora"}:
            raise ValueError("Unmatched context views")
        before,after,evidence=router.rank(query,views["full"]["base"],views["full"]["qlora"],data["selection"])
        ranked={tag:router.bm25.rank(views["full"][tag]) for tag in ("raw","base","qlora")}
        ranked.update({f"{tag}_recent":router.bm25.rank(views["recent"][tag]) for tag in ("base","qlora")})
        ranked.update(existing=before,evidence=after)
        scores={tag:ndcg(ranked[tag],row["relevance"]) for tag in METHODS}
        target=(row["project"].casefold(),row["version"])
        anchored=evidence["reason"]=="anchored"
        records.append({
            "id":row["id"],"pair_id":row["topic_id"],"source_url":row["source_url"],
            "event":row["event"],"target":list(target),"relevance":row["relevance"],"scores":scores,"rankings":ranked,
            "evidence":evidence,"target_missing_in_recent_versions": max(row["provenance"]["version_mentions"])
                  <= len(row["history"])-3,
            "anchored_version_correct":anchored and tuple(evidence["selection"]["key"])==target,
        })
    summary={"questions":len(records),"sources":len({row["pair_id"] for row in records}),
             "methods":{method:group_scores(records,method) for method in METHODS}}
    summary["routing"]=dict(Counter(row["evidence"]["reason"] for row in records))
    summary["anchored_version_correct"]=sum(row["anchored_version_correct"] for row in records)
    delta=[row["scores"]["evidence"]-row["scores"]["existing"] for row in records]
    summary["evidence_vs_existing"]={
        "pair_min_gain":summary["methods"]["evidence"]["pair_min_nDCG@10"]
            -summary["methods"]["existing"]["pair_min_nDCG@10"],
        "mean_query_gain":fmean(delta),"wins":sum(x>1e-12 for x in delta),"losses":sum(x<-1e-12 for x in delta),
    }
    far=[row for row in records if row["target_missing_in_recent_versions"]]
    summary["older_version_evidence"]={
        "questions":len(far),"mean_nDCG@10":{method:fmean(row["scores"][method] for row in far) for method in METHODS},
    } if far else {"questions":0}
    return summary,records


def old_guards(prior_pairs, prior_events, protocol):
    filenames={
        "pairs_cases":prior_pairs/"paraphrase-pairs.jsonl",
        "pairs_predictions":prior_pairs/"paraphrase-pairs-predictions.jsonl",
        "event_cases":prior_events/"event-external.jsonl",
        "event_predictions":prior_events/"event-contrast-predictions.jsonl",
    }
    if any(digest(path)!=protocol["historical_guards"][key] for key,path in filenames.items()):
        raise ValueError("The regression fixtures changed")
    pairs=[
        {"id":f"{item['id']}:{variant}", "pair_id":item["id"],"history":item["history"],
         "follow_up":question,"relevance":item["relevance"]}
        for item in read_jsonl(filenames["pairs_cases"])
        for variant,question in zip(("a","b"),item["follow_ups"],strict=True)
    ]
    events=read_jsonl(filenames["event_cases"])
    groups={}
    for tag,rows in (("pairs",pairs),("event",events)):
        predictions=prediction_map(rows,read_jsonl(filenames[f"{tag}_predictions"]))
        groups[tag]=[(row,predictions[row["id"]]["queries"]) for row in rows]
        if any(query["raw"]!=row["follow_up"] for row,query in groups[tag]):
            raise ValueError("A previous raw query changed")
    return groups


def score_guard(corpus, groups, decisions):
    router=EvidenceRanker(corpus)
    summaries={}
    for group,rows in groups.items():
        known=prediction_map([row for row,_ in rows],decisions[group])
        scored=[]
        for row,query in rows:
            before,after,info=router.rank(only_input(row),query["base"],query["qlora"],known[row["id"]]["selection"])
            scores={"existing":ndcg(before,row["relevance"]),"evidence":ndcg(after,row["relevance"])}
            scored.append({"id":row["id"],"pair_id":row["pair_id"],"scores":scores,"rule":info})
        a,b=(group_scores(scored,mode) for mode in ("existing","evidence"))
        summaries[group]={"questions":len(scored),"existing":a,"evidence":b,
                          "pair_min_gain":b["pair_min_nDCG@10"]-a["pair_min_nDCG@10"],"rankings":scored}
    return summaries


def replay(study,data_dir,prediction_path,output):
    formal, corpus, manifest=frozen_inputs(data_dir,"test")
    protocol=read_json(study/"evidence-protocol.json")
    cases_path=study/"independent-long-dialogues.jsonl"
    if manifest!=protocol["formal_manifest_sha256"] or digest(cases_path)!=protocol["cases_sha256"]:
        raise ValueError("Replay must use the frozen corpus and public case set")
    rows=read_jsonl(cases_path)
    metrics, ranked=score_new(corpus,rows,read_jsonl(prediction_path))
    metrics["manifest_sha256"]=manifest
    metrics["predictions_sha256"]=digest(prediction_path)
    metrics["cases_sha256"]=digest(cases_path)
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/"evidence-metrics.json",metrics)
    write_jsonl(output/"evidence-rankings.jsonl",ranked)
    return metrics


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    for name in ("study","data-dir","predictions","output"):
        arg.add_argument("--"+name,type=Path,required=True)
    args=arg.parse_args()
    print(json.dumps(replay(args.study,args.data_dir,args.predictions,args.output),indent=2))
