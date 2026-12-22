"""
Standalone Chinese benchmark evaluation for Ling-mini-2.0 (and compatible HF models).

Tasks:
  ceval : C-Eval val, 52 subjects, 1,346 four-choice questions
  cmmu  : CMMLU test, 67 subjects, 11,582 four-choice questions
  cmath : CMATH test, 1,098 elementary math word problems, 200-problem sample by default

Protocols:
  --protocol chat (default): chat-template greedy decoding, meant for instruct/chat models.
    - C-Eval / CMMLU: prompt with the question and A-D choices, wrap in the model's
      chat template, greedily generate, parse the predicted letter.
    - CMATH: prompt asks for a final `#### <number>` line, greedily generate and
      compare the normalized number after the marker.
  --protocol ll: log-likelihood protocol, meant for base models.
    - C-Eval / CMMLU: score the letters A-D by log-probability after the prompt
      (`question ... 答案：`), matching `scripts/zh_eval.py` in nanochat.
    - CMATH is not supported in this protocol (requires generation).

Examples:
    python eval_zh_benchmarks.py --model /path/to/Ling-mini-2.0 \
        --tasks ceval,cmmu,cmath --max-problems-cmath 200 \
        --output results.json
    python eval_zh_benchmarks.py --model /path/to/Ling-mini-base-2.0 \
        --protocol ll --tasks ceval,cmmu --output base-results.json
"""
import os
import io
import re
import csv
import json
import time
import random
import zipfile
import argparse
import urllib.request
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_URL = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
CACHE_DIR = Path(os.environ.get("LING_EVAL_CACHE", Path.home() / ".cache" / "ling-zh-eval"))
LETTERS = ("A", "B", "C", "D")

CEVAL_SUBJECTS = (
    "accountant", "advanced_mathematics", "art_studies", "basic_medicine",
    "business_administration", "chinese_language_and_literature", "civil_servant",
    "clinical_medicine", "college_chemistry", "college_economics", "college_physics",
    "college_programming", "computer_architecture", "computer_network",
    "discrete_mathematics", "education_science", "electrical_engineer",
    "environmental_impact_assessment_engineer", "fire_engineer", "high_school_biology",
    "high_school_chemistry", "high_school_chinese", "high_school_geography",
    "high_school_history", "high_school_mathematics", "high_school_physics",
    "high_school_politics", "ideological_and_moral_cultivation", "law",
    "legal_professional", "logic", "mao_zedong_thought", "marxism",
    "metrology_engineer", "middle_school_biology", "middle_school_chemistry",
    "middle_school_geography", "middle_school_history", "middle_school_mathematics",
    "middle_school_physics", "middle_school_politics", "modern_chinese_history",
    "operating_system", "physician", "plant_protection",
    "probability_and_statistics", "professional_tour_guide", "sports_science",
    "tax_accountant", "teacher_qualification", "urban_and_rural_planner",
    "veterinary_medicine",
)

_CMATH_FRAC_RE = re.compile(r"\\(?:d|t)?frac\s*\{\s*([+-]?\d+)\s*\}\s*\{\s*([+-]?\d+)\s*\}")
_CMATH_NUMBER_RE = re.compile(r"^([+-]?(?:\d+(?:\.\d+)?|\.\d+))(?:\s*/\s*([+-]?\d+))?")
_CMATH_MARKER_RE = re.compile(r"#{4,}")
_CMATH_BOXED_RE = re.compile(r"\\boxed")


def _fetch_json(url):
    request = urllib.request.Request(url, headers={"User-Agent": "ling-cookbook-eval"})
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read())


def _download(url, path):
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    request = urllib.request.Request(url, headers={"User-Agent": "ling-cookbook-eval"})
    with urllib.request.urlopen(request) as response, open(tmp, "wb") as f:
        f.write(response.read())
    os.replace(tmp, path)
    return path


# -----------------------------------------------------------------------------
# Dataset loaders (download once into $LING_EVAL_CACHE)

def load_ceval(subset="all"):
    subjects = CEVAL_SUBJECTS if subset == "all" else (subset,)
    items = []
    for subject in subjects:
        parquet_dir = CACHE_DIR / "ceval" / subject
        listing_url = f"{BASE_URL}/api/datasets/ceval/ceval-exam/parquet/{subject}/val"
        shard_urls = _fetch_json(listing_url)
        for shard_index, shard_url in enumerate(shard_urls):
            shard_path = _download(shard_url, parquet_dir / f"{shard_index:05d}.parquet")
            for row in pq.read_table(shard_path).to_pylist():
                answer = row["answer"].strip()
                items.append({
                    "subject": subject,
                    "question": row["question"],
                    "choices": [row["A"], row["B"], row["C"], row["D"]],
                    "answer": "ABCD".index(answer),
                })
    return items


def load_cmmlu(subset="all"):
    archive = _download(
        f"{BASE_URL}/datasets/lmlmcat/cmmlu/resolve/main/cmmlu_v1_0_1.zip",
        CACHE_DIR / "cmmlu" / "cmmlu_v1_0_1.zip",
    )
    items = []
    with zipfile.ZipFile(archive) as zf:
        names = sorted(name for name in zf.namelist()
                       if name.startswith("test/") and name.endswith(".csv"))
        for name in names:
            subject = os.path.basename(name)[:-len(".csv")]
            if subset != "all" and subject != subset:
                continue
            with zf.open(name) as f:
                reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"))
                for row in reader:
                    items.append({
                        "subject": subject,
                        "question": row["Question"],
                        "choices": [row["A"], row["B"], row["C"], row["D"]],
                        "answer": "ABCD".index(row["Answer"].strip()),
                    })
    return items


def load_cmath():
    path = _download(
        f"{BASE_URL}/datasets/weitianwen/cmath/resolve/main/cmath_test.jsonl",
        CACHE_DIR / "cmath" / "cmath_test.jsonl",
    )
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# -----------------------------------------------------------------------------
# Scoring helpers

def render_mc_zh(question, choices):
    lines = [f"单项选择题：{question}"]
    lines += [f"- {choice}={letter}" for letter, choice in zip(LETTERS, choices)]
    lines.append("\n只回答正确选项的字母。")
    return "\n".join(lines)


def render_mc_prompt(question, choices):
    """Completion prompt for base models (same format as scripts/zh_eval.py)."""
    lines = [question]
    lines += [f"{letter}. {choice}" for letter, choice in zip(LETTERS, choices)]
    return "\n".join(lines) + "\n答案："


def extract_mc_letter(text):
    t = text.strip()
    if "</think>" in t:
        t = t.rsplit("</think>", 1)[1].strip()
    letter_class = "".join(LETTERS)
    boxed = re.search(r"\\boxed\{\s*([" + letter_class + r"])\s*\}", t)
    if boxed:
        return boxed.group(1)
    labelled = re.search(
        r"(?:答案|正确答案|最终答案|选项|选择|answer|Answer)\s*(?:是|为)?\s*[:：]?\s*[\*\"'（(\s]*(["
        + letter_class + r"])(?![A-Za-z])",
        t,
    )
    if labelled:
        return labelled.group(1)
    leading = re.match(r"\s*[\*\"'（(\[]*([" + letter_class + r"])(?![A-Za-z])", t)
    if leading:
        return leading.group(1)
    standalone = re.search(r"(?<![A-Za-z])([" + letter_class + r"])(?![A-Za-z])", t)
    if standalone:
        return standalone.group(1)
    return None


def _parse_number(text):
    """Parse a leading number, fraction or \\boxed{...} expression as a Fraction."""
    text = text.strip().replace(",", "").replace("，", "").replace("−", "-").replace("－", "-")
    text = re.sub(r"^[\s$*_`~]+", "", text)
    if text.startswith("\\boxed"):
        start = text.find("{")
        if start >= 0:
            depth = 0
            for index in range(start, len(text)):
                if text[index] == "{":
                    depth += 1
                elif text[index] == "}":
                    depth -= 1
                    if depth == 0:
                        return _parse_number(text[start + 1:index])
    match = _CMATH_FRAC_RE.search(text)
    if match is not None and int(match.group(2)) != 0:
        return Fraction(int(match.group(1)), int(match.group(2)))
    match = _CMATH_NUMBER_RE.match(text)
    if match is None:
        return None
    end = match.end()
    # avoid reading the 100 of an expression like 100\pi as a plain number
    if end < len(text) and text[end] in "\\π":
        return None
    numerator = match.group(1)
    denominator = match.group(2)
    if denominator is not None:
        if int(denominator) == 0:
            return None
        return Fraction(numerator) / Fraction(int(denominator))
    return Fraction(numerator)


def normalize_answer(text):
    """Canonical numeric form: commas stripped, ints/decimals/fractions as Fraction."""
    text = str(text).strip().replace(",", "").replace("，", "")
    value = _parse_number(text)
    return value if value is not None else text


def extract_cmath_answer(completion):
    """
    Pull the final answer from a CMATH completion.
    Tries `####` answer markers from last to first (accepting optional 答案
    labels and Markdown/LaTeX wrappers such as `**######**`, `$\\frac{2}{5}$`
    and `\\boxed{...}`), then any `\\boxed{...}` expression. If an explicit
    answer marker was emitted with no value (`#### 答案####`), falls back to the
    last numeric expression before the marker.
    """
    text = str(completion)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    markers = list(_CMATH_MARKER_RE.finditer(text))
    empty_answer_marker = None
    for position in range(len(markers) - 1, -1, -1):
        marker = markers[position]
        tail_end = markers[position + 1].start() if position + 1 < len(markers) else len(text)
        tail = text[marker.end():tail_end]
        rest = re.sub(r"^[\s$*_`~]+", "", tail)
        rest = re.sub(r"^(?:最终)?答案\s*[:：]?\s*", "", rest)
        rest = re.sub(r"^[\s$*_`~]+", "", rest)
        if not rest.strip():
            if empty_answer_marker is None and "答案" in tail:
                empty_answer_marker = marker.start()
            continue
        value = _parse_number(rest)
        if value is not None:
            return value
    for match in reversed(list(_CMATH_BOXED_RE.finditer(text))):
        value = _parse_number(text[match.start():])
        if value is not None:
            return value
    if empty_answer_marker is not None:
        prefix = text[:empty_answer_marker]
        candidates = []
        patterns = (
            r"\\boxed\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}",
            r"\\(?:d|t)?frac\s*\{[^{}]+\}\s*\{[^{}]+\}",
            r"[+-]?\d+(?:\.\d+)?\s*/\s*[+-]?\d+",
            r"[+-]?\d+(?:\.\d+)?",
        )
        for pattern in patterns:
            for match in re.finditer(pattern, prefix):
                candidates.append((match.end(), match.group(0)))
        if candidates:
            candidates.sort(key=lambda item: item[0])
            value = _parse_number(candidates[-1][1])
            if value is not None:
                return value
    return None


def subsample(indices, max_problems):
    if max_problems is None or max_problems >= len(indices):
        return list(indices)
    return sorted(random.Random(1234).sample(list(indices), max_problems))


def parse_max_memory(text):
    """Parse '0:28000MiB,1:16000MiB,cpu:64GiB' for accelerate max_memory."""
    memory = {}
    for part in text.split(","):
        key, value = part.split(":", 1)
        key = key.strip()
        memory[int(key) if key.isdigit() else key] = value.strip()
    return memory


# -----------------------------------------------------------------------------
# Generation and evaluation loops

def build_chat_prompt_ids(tokenizer, messages):
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer(text, add_special_tokens=False, return_token_type_ids=False)["input_ids"]


def generate_one(model, tokenizer, prompt_ids, max_new_tokens, device):
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    return tokenizer.decode(output[0][input_ids.shape[1]:], skip_special_tokens=True)


def evaluate_mc(name, items, model, tokenizer, device, args, pred_file):
    indices = subsample(range(len(items)), args.max_problems)
    correct = 0
    per_subject = defaultdict(lambda: [0, 0])
    start = time.time()
    for position, index in enumerate(indices):
        item = items[index]
        prompt_ids = build_chat_prompt_ids(
            tokenizer, [{"role": "user", "content": render_mc_zh(item["question"], item["choices"])}],
        )
        completion = generate_one(model, tokenizer, prompt_ids, args.mc_max_new_tokens, device)
        predicted = extract_mc_letter(completion)
        hit = int(predicted == LETTERS[item["answer"]])
        correct += hit
        per_subject[item["subject"]][0] += hit
        per_subject[item["subject"]][1] += 1
        if pred_file:
            pred_file.write(json.dumps({
                "task": name, "index": index, "subject": item["subject"],
                "gold": LETTERS[item["answer"]], "predicted": predicted,
                "completion": completion[:1000],
            }, ensure_ascii=False) + "\n")
        if (position + 1) % 20 == 0 or position + 1 == len(indices):
            print(f"\r{name}: {position + 1}/{len(indices)} ({100 * correct / (position + 1):.2f}%)",
                  end="", flush=True)
    print()
    elapsed = time.time() - start
    print(f"{name}: {100 * correct / len(indices):.2f}% ({correct}/{len(indices)}, {elapsed:.1f}s)")
    return {
        "accuracy": correct / len(indices),
        "correct": correct,
        "num_problems": len(indices),
        "elapsed_s": elapsed,
        "per_subject": {k: v[0] / v[1] for k, v in sorted(per_subject.items())},
    }


def score_letters_ll(model, tokenizer, prompt_ids_list, batch_size, device):
    """
    Score A-D continuations by log-probability.
    Fast path: each letter is one token, so one forward pass per batch reads
    the four logits at the last prompt position. If a tokenizer splits a letter
    into several tokens, fall back to one forward pass per (prompt, letter).
    """
    letter_ids = [tokenizer.encode(letter, add_special_tokens=False) for letter in LETTERS]
    scores = []
    if all(len(ids) == 1 for ids in letter_ids):
        letter_token_ids = [ids[0] for ids in letter_ids]
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        for start in range(0, len(prompt_ids_list), batch_size):
            batch = prompt_ids_list[start:start + batch_size]
            max_len = max(len(ids) for ids in batch)
            input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=device)
            attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
            for row, ids in enumerate(batch):
                input_ids[row, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                attention_mask[row, :len(ids)] = 1
            position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0)
            with torch.no_grad():
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=False,
                ).logits
            last_positions = torch.tensor(
                [len(ids) - 1 for ids in batch], dtype=torch.long, device=logits.device,
            )
            batch_index = torch.arange(len(batch), device=logits.device)
            last_logits = logits[batch_index, last_positions, :].float()
            log_probs = torch.log_softmax(last_logits, dim=-1)
            token_index = torch.tensor(letter_token_ids, dtype=torch.long, device=logits.device)
            scores.extend(log_probs[:, token_index].tolist())
            del logits, last_logits, log_probs
    else:
        for prompt_ids in prompt_ids_list:
            row_scores = []
            for ids in letter_ids:
                full_ids = prompt_ids + ids
                input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
                with torch.no_grad():
                    logits = model(input_ids=input_ids, use_cache=False).logits[0].float()
                log_probs = torch.log_softmax(logits, dim=-1)
                score = 0.0
                for offset, token_id in enumerate(ids):
                    score += log_probs[len(prompt_ids) - 1 + offset, token_id].item()
                row_scores.append(score)
            scores.append(row_scores)
    return scores


def evaluate_mc_ll(name, items, model, tokenizer, device, args, pred_file):
    indices = subsample(range(len(items)), args.max_problems)
    prompts = [render_mc_prompt(items[index]["question"], items[index]["choices"]) for index in indices]
    prompt_ids_list = [
        tokenizer(prompt, add_special_tokens=False, return_token_type_ids=False)["input_ids"]
        for prompt in prompts
    ]
    correct = 0
    per_subject = defaultdict(lambda: [0, 0])
    start = time.time()
    for batch_start in range(0, len(indices), args.batch_size):
        batch_end = min(batch_start + args.batch_size, len(indices))
        batch_scores = score_letters_ll(
            model, tokenizer, prompt_ids_list[batch_start:batch_end], args.batch_size, device,
        )
        for offset, batch_score in enumerate(batch_scores):
            position = batch_start + offset
            index = indices[position]
            item = items[index]
            predicted_index = max(range(len(LETTERS)), key=lambda i: batch_score[i])
            predicted = LETTERS[predicted_index]
            hit = int(predicted == LETTERS[item["answer"]])
            correct += hit
            per_subject[item["subject"]][0] += hit
            per_subject[item["subject"]][1] += 1
            if pred_file:
                pred_file.write(json.dumps({
                    "task": name, "index": index, "subject": item["subject"],
                    "gold": LETTERS[item["answer"]], "predicted": predicted,
                    "scores": {letter: round(score, 6) for letter, score in zip(LETTERS, batch_score)},
                }, ensure_ascii=False) + "\n")
        if batch_end % 20 < args.batch_size or batch_end == len(indices):
            print(f"\r{name}: {batch_end}/{len(indices)} ({100 * correct / batch_end:.2f}%)",
                  end="", flush=True)
    print()
    elapsed = time.time() - start
    print(f"{name}: {100 * correct / len(indices):.2f}% ({correct}/{len(indices)}, {elapsed:.1f}s)")
    return {
        "accuracy": correct / len(indices),
        "correct": correct,
        "num_problems": len(indices),
        "elapsed_s": elapsed,
        "per_subject": {k: v[0] / v[1] for k, v in sorted(per_subject.items())},
    }


def evaluate_cmath(items, model, tokenizer, device, args, pred_file):
    indices = subsample(range(len(items)), args.max_problems_cmath)
    correct = 0
    per_grade = defaultdict(lambda: [0, 0])
    start = time.time()
    for position, index in enumerate(indices):
        item = items[index]
        user_message = (
            "请一步一步解答下面的数学题，并在最后一行用「#### 答案」的格式给出最终答案。\n\n"
            + item["question"]
        )
        prompt_ids = build_chat_prompt_ids(tokenizer, [{"role": "user", "content": user_message}])
        completion = generate_one(model, tokenizer, prompt_ids, args.max_new_tokens, device)
        predicted = extract_cmath_answer(completion)
        reference = normalize_answer(item["golden"])
        hit = int(predicted == reference)
        correct += hit
        per_grade[item["grade"]][0] += hit
        per_grade[item["grade"]][1] += 1
        if pred_file:
            pred_file.write(json.dumps({
                "task": "CMATH", "index": index, "grade": item["grade"],
                "gold": f"#### {item['golden']}",
                "predicted": None if predicted is None else str(predicted),
                "passed": hit, "completion": completion[:2000],
            }, ensure_ascii=False) + "\n")
        if (position + 1) % 20 == 0 or position + 1 == len(indices):
            print(f"\rCMATH: {position + 1}/{len(indices)} ({100 * correct / (position + 1):.2f}%)",
                  end="", flush=True)
    print()
    elapsed = time.time() - start
    print(f"CMATH: {100 * correct / len(indices):.2f}% ({correct}/{len(indices)}, {elapsed:.1f}s)")
    return {
        "accuracy": correct / len(indices),
        "correct": correct,
        "num_problems": len(indices),
        "elapsed_s": elapsed,
        "per_grade": {str(k): v[0] / v[1] for k, v in sorted(per_grade.items())},
    }


def main():
    parser = argparse.ArgumentParser(description="Chinese benchmark evaluation for Ling-mini-2.0")
    parser.add_argument("--model", type=str, required=True, help="Local model directory or HF model id")
    parser.add_argument("--protocol", type=str, default="chat", choices=["chat", "ll"],
                        help="chat = chat template + greedy decoding, ll = letter log-likelihood (base models)")
    parser.add_argument("--tasks", type=str, default="ceval,cmmu", help="Comma-separated: ceval,cmmu,cmath")
    parser.add_argument("--max-problems", type=int, default=None,
                        help="Deterministic sample per C-Eval/CMMLU task (seed 1234)")
    parser.add_argument("--max-problems-cmath", type=int, default=200,
                        help="Deterministic CMATH sample size (seed 1234); default 200")
    parser.add_argument("--batch-size", type=int, default=4,
                        help="Batch size for the ll protocol")
    parser.add_argument("--mc-max-new-tokens", type=int, default=512,
                        help="Generation budget for C-Eval/CMMLU answers (chat protocol)")
    parser.add_argument("--max-new-tokens", type=int, default=512,
                        help="Generation budget for CMATH solutions (chat protocol)")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"])
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Device such as cuda:0, or auto to shard with device_map=auto")
    parser.add_argument("--max-memory", type=str, default=None,
                        help="Optional accelerate max_memory, e.g. '0:28000MiB,1:16000MiB,cpu:64GiB'")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--output", type=str, default=None, help="JSON summary path")
    args = parser.parse_args()

    tasks = [task.strip() for task in args.tasks.split(",") if task.strip()]
    invalid = set(tasks) - {"ceval", "cmmu", "cmath"}
    if invalid:
        parser.error(f"Unknown tasks: {invalid}")
    if args.protocol == "ll" and "cmath" in tasks:
        parser.error("CMATH requires --protocol chat")

    print(f"Loading {args.model} on {args.device} ({args.dtype}, protocol={args.protocol}) ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    device_map = "auto" if args.device == "auto" else {"": args.device}
    load_kwargs = {
        "dtype": torch.bfloat16 if args.dtype == "bfloat16" else torch.float16,
        "device_map": device_map,
        "trust_remote_code": args.trust_remote_code,
    }
    if args.max_memory:
        load_kwargs["max_memory"] = parse_max_memory(args.max_memory)
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    model.eval()
    device = next(model.parameters()).device

    pred_file = None
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        pred_file = open(args.output + ".predictions.jsonl", "w", encoding="utf-8")

    results = {}
    if "ceval" in tasks:
        print("\n=== C-Eval ===")
        if args.protocol == "ll":
            results["C-Eval"] = evaluate_mc_ll(
                "C-Eval", load_ceval(), model, tokenizer, device, args, pred_file)
        else:
            results["C-Eval"] = evaluate_mc(
                "C-Eval", load_ceval(), model, tokenizer, device, args, pred_file)
    if "cmmu" in tasks:
        print("\n=== CMMLU ===")
        if args.protocol == "ll":
            results["CMMLU"] = evaluate_mc_ll(
                "CMMLU", load_cmmlu(), model, tokenizer, device, args, pred_file)
        else:
            results["CMMLU"] = evaluate_mc(
                "CMMLU", load_cmmlu(), model, tokenizer, device, args, pred_file)
    if "cmath" in tasks:
        print("\n=== CMATH ===")
        results["CMATH"] = evaluate_cmath(
            load_cmath(), model, tokenizer, device, args, pred_file)

    if pred_file:
        pred_file.close()

    print("\n=== Summary ===")
    for name, result in results.items():
        print(f"{name}: {100 * result['accuracy']:.2f}% ({result['correct']}/{result['num_problems']})")

    if args.output:
        summary = {
            "model": args.model,
            "protocol": args.protocol,
            "tasks": tasks,
            "dtype": args.dtype,
            "max_problems": args.max_problems,
            "max_problems_cmath": args.max_problems_cmath,
            "batch_size": args.batch_size,
            "mc_max_new_tokens": args.mc_max_new_tokens,
            "max_new_tokens": args.max_new_tokens,
            "results": results,
        }
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"Wrote {args.output} and {args.output}.predictions.jsonl")


if __name__ == "__main__":
    main()
