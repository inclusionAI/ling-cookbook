"""Read one JSON object with query and candidates, print A-E or NONE."""

import argparse
import json
import sys
from pathlib import Path

from calibrate import choose
from evaluate import predict
from fusion import decide, lexical
from pairs import margins
from score_fusion import model_fingerprint, signature
from selector import load_model, validate


def main():
    import torch
    from peft import PeftModel

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--adapter", type=Path)
    rule = parser.add_mutually_exclusive_group()
    rule.add_argument(
        "--pair-threshold",
        type=float,
        help="Use pair scoring with this fixed validation threshold",
    )
    rule.add_argument(
        "--decision",
        type=Path,
        help="Load method and threshold from compare_pairs.py output",
    )
    rule.add_argument(
        "--fusion",
        type=Path,
        help="Fusion heads from train_fusion.py. Input must include aligned bm25_scores and query_idf.",
    )
    args = parser.parse_args()
    method = "relative"
    if args.decision:
        decision = json.loads(args.decision.read_text())
        args.pair_threshold = decision["threshold"]
        method = decision["method"]
    row = json.load(sys.stdin)
    validate(row)
    if args.fusion:
        run = json.loads(args.fusion.read_text())
        if (
            not args.adapter
            or signature(model_fingerprint(args.model), args.adapter)
            != run["scorers"]["round2"]
        ):
            parser.error(
                "--fusion needs the same model, adapter and scoring environment used for fitting"
            )
        if not {"bm25_scores", "query_idf"} <= row.keys():
            parser.error("Supply bm25_scores and query_idf from the same retrieval")
        lexical(row)
    tokenizer, base = load_model(args.model)
    if args.adapter:
        tuned = PeftModel.from_pretrained(
            base, args.adapter, local_files_only=True
        ).eval()
        base = tuned.get_base_model()
        saved = args.adapter / "threshold.json"
        if args.pair_threshold is None and saved.is_file():
            args.pair_threshold = json.loads(saved.read_text())["threshold"]
    with torch.no_grad():
        if args.fusion:
            answer = decide(
                row,
                margins(base, tokenizer, [row])[0],
                run["models"][run.get("selected", "fusion")],
            )
        elif args.pair_threshold is None:
            answer = predict(base, tokenizer, [row])[0]
        else:
            answer = choose(
                margins(base, tokenizer, [row])[0], args.pair_threshold, method
            )
    print("NONE" if answer == "N" else answer)


if __name__ == "__main__":
    main()
