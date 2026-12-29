#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
infer.py - End-to-end single-claim & interactive inference utility for the
Ling-3.0-tiny Scientific Claim Verification & Evidence Grounding LoRA adapter.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
for sub in ("data", "train", "eval"):
    p = str(SCRIPT_DIR / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from build_dataset import SYSTEM_PROMPT, format_user_prompt
from eval_scifact import parse_prediction
from fused_moe_patch import patch_ling3_fast_all


def load_verifier(
    model_id: str = "inclusionAI/Ling-3.0-tiny",
    adapter_dir: Optional[str] = None,
    merge_adapter: bool = True,
):
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cuda" if torch.cuda.is_available() else "auto",
        trust_remote_code=True,
        attn_implementation="eager",
    )
    patch_ling3_fast_all(model)

    if adapter_dir:
        model = PeftModel.from_pretrained(model, adapter_dir)
        if merge_adapter:
            model = model.merge_and_unload()

    model.eval()
    return model, tokenizer


def verify_claim(
    model: Any,
    tokenizer: Any,
    claim: str,
    title: str,
    abstract_sentences: List[str],
    max_new_tokens: int = 64,
) -> Dict[str, Any]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": format_user_prompt(claim, title, abstract_sentences)},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(
        prompt, return_tensors="pt", add_special_tokens=False, return_token_type_ids=False
    ).to(model.device)
    inputs.pop("token_type_ids", None)
    in_len = inputs["input_ids"].shape[1]

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    raw_output = tokenizer.decode(out_ids[0][in_len:], skip_special_tokens=True).strip()
    parsed = parse_prediction(raw_output, len(abstract_sentences))
    cited_texts = [
        {"index": idx, "sentence": abstract_sentences[idx]}
        for idx in parsed["evidence_sentences"]
        if 0 <= idx < len(abstract_sentences)
    ]
    return {
        "verdict": parsed["verdict"],
        "evidence_sentences": parsed["evidence_sentences"],
        "strict_schema_valid": parsed["strict_valid"],
        "cited_evidence": cited_texts,
        "raw_output": raw_output,
        "latency_ms": latency_ms,
    }


DEMO_CASES = [
    {
        "name": "SUPPORT (Genomics)",
        "claim": "1,000 genomes project enables mapping of genetic sequence variation consisting of rare variants with larger penetrance effects than common variants.",
        "title": "A map of human genome variation from population-scale sequencing.",
        "abstract": [
            "The 1000 Genomes Project aims to provide a deep characterization of human genome sequence variation as a foundation for investigating the relationship between genotype and phenotype.",
            "Here we present results of the pilot phase of the project, designed to develop and compare different strategies for genome-wide sequencing with high-throughput platforms.",
            "We undertook three projects: low-coverage whole-genome sequencing of 179 individuals from four populations; high-coverage sequencing of two mother-father-child trios; and exon-targeted sequencing of 697 individuals from seven populations.",
            "We describe the location, allele frequency and local haplotype structure of approximately 15 million SNPs, 1 million short insertions and deletions, and 20,000 structural variants, most of which were previously undescribed.",
            "We show that, because we have catalogued the vast majority of common variation, over 95% of the currently accessible variants found in any individual are present in this data set.",
            "On average, each person is found to carry approximately 250 to 300 loss-of-function variants in annotated genes and 50 to 100 variants previously implicated in inherited disorders.",
            "We demonstrate how these results can be used to inform association and functional studies.",
            "From the two trios, we directly estimate the rate of de novo germline base substitution mutations to be approximately 10(-8) per base pair per generation.",
            "We explore data from the pilot studies to design the full-scale project, which will provide a comprehensive public resource that supports researchers aiming to study all forms of genetic variation.",
        ],
    },
    {
        "name": "CONTRADICT (Prion Prevalence)",
        "claim": "1 in 5 million in UK have abnormal PrP positivity.",
        "title": "Prevalent abnormal prion protein in human appendixes after bovine spongiform encephalopathy epizootic: large scale survey.",
        "abstract": [
            "OBJECTIVE: To determine the prevalence of abnormal prion protein (PrP) in human appendixes in the United Kingdom.",
            "DESIGN: Large scale national survey of archived appendix samples.",
            "SETTING: 41 UK hospitals participating in the survey.",
            "PARTICIPANTS: 32,441 archived appendix samples fixed in formalin and embedded in paraffin.",
            "RESULTS: Of the 32,441 appendix samples, 16 were positive for abnormal PrP, indicating an overall prevalence of 493 per million population (95% confidence interval 282 to 801 per million), or about 1 in 2,000 people.",
            "CONCLUSIONS: This survey corroborates previous studies and suggests a high prevalence of infection with abnormal PrP, indicating vCJD carrier status in the population compared with the 177 vCJD cases to date.",
        ],
    },
    {
        "name": "NOT_ENOUGH_INFO (Unrelated Distractor)",
        "claim": "0-dimensional biomaterials show inductive properties.",
        "title": "Microstructural development of human newborn cerebral white matter assessed in vivo by diffusion tensor magnetic resonance imaging.",
        "abstract": [
            "Alterations of the architecture of cerebral white matter in the developing human brain can affect cortical development and result in functional disabilities.",
            "A line scan diffusion-weighted magnetic resonance imaging (MRI) sequence with diffusion tensor analysis was applied to measure the apparent diffusion coefficient in preterm and full-term infants.",
            "The data indicate that quantitative assessment of water diffusion by diffusion tensor MRI provides insight into microstructural development in cerebral white matter in living infants.",
        ],
    },
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Scientific Claim Verification inference with Ling-3.0-tiny.")
    ap.add_argument("--model-id", type=str, default="inclusionAI/Ling-3.0-tiny")
    ap.add_argument("--adapter-dir", type=str, default=None)
    ap.add_argument("--claim", type=str, default=None)
    ap.add_argument("--title", type=str, default="")
    ap.add_argument("--abstract-json", type=str, default=None, help="JSON list of abstract sentences.")
    args = ap.parse_args()

    model, tokenizer = load_verifier(args.model_id, args.adapter_dir)

    if args.claim and args.abstract_json:
        sents = json.loads(args.abstract_json)
        res = verify_claim(model, tokenizer, args.claim, args.title, sents)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    for case in DEMO_CASES:
        res = verify_claim(model, tokenizer, case["claim"], case["title"], case["abstract"])
        print(f"\n=== {case['name']} ===")
        print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
