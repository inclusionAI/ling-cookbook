# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Test retaining grounded alternatives after the two leading existing hits."""
import argparse
import json
from pathlib import Path
from statistics import fmean

from evaluate import digest, frozen_inputs, read_json, read_jsonl, write_json, write_jsonl
from evidence_ranker import EvidenceRanker, MIN_HISTORY, MIN_OPTION_MASS, candidate_rows, requested_event, time_periods
from prepare_data import ndcg
from score_evidence import group_scores, only_input, prediction_map
from score_sensitivity import relative_choice


class EvidenceAlternatives(EvidenceRanker):
    def rank(self, case, base, lora, selection):
        assumed=relative_choice({"selection":selection})["selection"]
        before, selected, info=super().rank(case,base,lora,assumed)
        if (info["reason"]=="anchored" or info["baseline_rule"]!="base_rewrite"
            or len(case["history"])<MIN_HISTORY or not selection or selection.get("reason")):
            return before,selected,info
        event=requested_event(case["follow_up"])
        if event is None:
            return before,selected,info
        candidates=candidate_rows(case,self.known)
        if candidates!=selection["candidates"] or min(selection["option_mass"])<MIN_OPTION_MASS:
            return before,selected,info
        final_turn=len(case["history"])+1
        if any(final_turn in row["turns"] for row in candidates):
            return before,selected,info
        modes=selection["probabilities"]
        if any(sum(row[:-1])<=0 for row in modes) or fmean(sum(row[:-1]) for row in modes)<0.32:
            return before,selected,info
        weights=[fmean(order[i]/sum(order[:-1]) for order in modes) for i in range(len(candidates))]
        choices=sorted(zip(candidates,weights,strict=True),key=lambda item:item[1],reverse=True)
        periods=time_periods(case["follow_up"])
        if len(periods)>1:
            return before,selected,info
        docs=[]
        for choice,weight in choices:
            doc=self.events.get((tuple(choice["key"]),event))
            if (weight>=0.25 and doc and doc["doc_id"] not in before[:2]
                    and (not periods or doc["date"].startswith(next(iter(periods))))):
                docs.append((doc["doc_id"],choice["turns"]))
        if not docs:
            return before,selected,info
        ranked=[item[0] for item in docs[:2]]
        revised=[*before[:2],*ranked,*(doc for doc in before[2:] if doc not in ranked)][:10]
        return before,revised,{"reason":"anchored_alternatives","documents":docs[:2],"baseline_rule":info["baseline_rule"]}


def score_alternatives(rows,predictions,corpus):
    router=EvidenceAlternatives(corpus)
    lookup=prediction_map(rows,predictions)
    scored=[]
    for row in rows:
        record=lookup[row["id"]]
        queries=record["queries"]["full"]
        before, after, detail=router.rank(only_input(row),queries["base"],queries["qlora"],record["selection"])
        metrics={"existing":ndcg(before,row["relevance"]),"alternatives":ndcg(after,row["relevance"])}
        scored.append({"id":row["id"],"pair_id":row["topic_id"],"scores":metrics,
                       "existing":before,"alternatives":after,"evidence":detail})
    report={method:group_scores(scored,method) for method in ("existing","alternatives")}
    report["paired_gain"]=report["alternatives"]["pair_min_nDCG@10"]-report["existing"]["pair_min_nDCG@10"]
    delta=[row["scores"]["alternatives"]-row["scores"]["existing"] for row in scored]
    report["wins"]=sum(x>1e-12 for x in delta)
    report["losses"]=sum(x<-1e-12 for x in delta)
    return report,scored


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("study","data-dir","predictions","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    proto=read_json(args.study/"evidence-protocol.json")
    guard=read_json(args.study/"evidence-alternatives-protocol.json")
    _,corpus,manifest=frozen_inputs(args.data_dir,"test")
    case_path=args.study/"independent-long-dialogues.jsonl"
    if (manifest!=proto["formal_manifest_sha256"] or digest(case_path)!=proto["cases_sha256"]
            or digest(Path(__file__))!=guard["script_sha256"]):
        raise ValueError("Frozen corpus, case set or method changed")
    scores,ranked=score_alternatives(read_jsonl(case_path),read_jsonl(args.predictions),corpus)
    scores["protocol_sha256"]=digest(args.study/"evidence-alternatives-protocol.json")
    args.output.mkdir(parents=True,exist_ok=True)
    write_json(args.output/"alternatives-metrics.json",scores)
    write_jsonl(args.output/"alternatives-rankings.jsonl",ranked)
    print(json.dumps(scores,indent=2))


if __name__=="__main__":
    main()
