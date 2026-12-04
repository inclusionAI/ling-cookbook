# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Replay a development-motivated sensitivity check for abstention."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from statistics import fmean

from evaluate import digest, frozen_inputs, read_json, read_jsonl, write_json, write_jsonl
from score_evidence import score_new


def relative_choice(record):
    selection=record.get("selection")
    if not selection or selection.get("reason"):
        return record
    original=selection["probabilities"]
    real=[order[:-1] for order in original]
    if any(not values or sum(values)==0 for values in real):
        return record
    winners=[max(range(len(values)),key=values.__getitem__) for values in real]
    if winners[0]!=winners[1]:
        return record
    joint=winners[0]
    if min(values[joint] for values in real)<0.12:
        return record
    if all(values[joint]<=order[-1] for values,order in zip(real,original,strict=True)):
        return record
    conditional=[[score/sum(values) for score in values]+[0.0] for values in real]
    if min(order[joint] for order in conditional)<0.72:
        return record
    if any(order[joint]-max(value for i,value in enumerate(order) if i!=joint)<0.20 for order in conditional):
        return record
    return {**record,"selection":{**selection,"probabilities":conditional}}


def main():
    command=argparse.ArgumentParser(description=__doc__)
    for opt in ("data-dir","study","predictions","output"):
        command.add_argument("--"+opt,type=Path,required=True)
    args=command.parse_args()
    cases=args.study/"independent-long-dialogues.jsonl"
    proto=read_json(args.study/"evidence-protocol.json")
    study_lock=read_json(args.study/"evidence-sensitivity-protocol.json")
    _,corpus,manifest=frozen_inputs(args.data_dir,"test")
    if (manifest!=proto["formal_manifest_sha256"] or digest(cases)!=proto["cases_sha256"]
        or digest(Path(__file__))!=study_lock["script_sha256"]):
        raise ValueError("Sensitivity analysis inputs differ from the frozen protocol")
    rows=read_jsonl(cases)
    prior=read_jsonl(args.predictions)
    option_data=[relative_choice(row) for row in prior]
    metrics, ranked=score_new(corpus,rows,option_data)
    metrics["changed_probability_vectors"]=sum(a!=b for a,b in zip(prior,option_data,strict=True))
    metrics["sensitivity_protocol_sha256"]=digest(args.study/"evidence-sensitivity-protocol.json")
    args.output.mkdir(parents=True,exist_ok=True)
    write_json(args.output/"evidence-sensitivity-metrics.json",metrics)
    write_jsonl(args.output/"evidence-sensitivity-rankings.jsonl",ranked)
    print(json.dumps(metrics,indent=2))


if __name__=="__main__":
    main()
