---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.8
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# MemoryCritic · A Long-Term Memory Selector for Question-Answering Agents

**Ling-3.0-tiny · Two Kaggle T4s · 4-bit QLoRA**　|　[简体中文](memorycritic-zh.ipynb)　|　[Adapter](https://huggingface.co/Huoyiit/Ling-3.0-tiny-MemoryCritic-QLoRA)　|　[Dataset](https://huggingface.co/datasets/Huoyiit/MemoryCritic-LoCoMo-v1)

**MemoryCritic filters an agent’s long-term memories after retrieval and before answer generation.** Once the agent has selected some memories, would adding the next candidate supply information the answer still needs?

This tutorial fine-tunes Ling-3.0-tiny on LoCoMo conversations. On 391 test decisions, Macro-F1 for memory selection rose from **31.28%** to **84.57%**.

+++

## 1　Why filter memories after retrieval?

Before answering, an agent can search past conversations for related memories. The top matches might include an earlier version of the same question or several accounts of the same event. Sending all of them to the answering model uses context space and can bury a useful clue in repetition.

The decision depends on **which facts the answer still needs**. Suppose the user asks when and where an event took place. The selected memory gives the date. A candidate that repeats the date but adds the location is worth keeping. Once both facts are known, a further mention of the date can be skipped.

### How MemoryCritic makes one decision at a time

[Base Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny/tree/9a98e35fe1c9ee255f78dd64771c7ae15a799481) accepted 237 of 239 validation candidates, although only 101 were labeled ADD. We break selection from the top K results into individual decisions and fine-tune Ling to answer one question at each step. **Given the user’s question, the memories already selected and one candidate, does the candidate add at least one missing fact that helps answer the question?**

- **ADD** means the candidate supplies a missing fact. Include it in the current selection before evaluating the next candidate.
- **SKIP** means the candidate is irrelevant or all useful facts are covered. Keep the current selection and move on. The original memory stays in long-term storage.

The agent passes the question and the final selection to the answering model.

### Why keep the same candidate in one case and skip it in another?

The user asks, **“Which types of cars does Dave like the most?”** The candidate says Dave visited a car show last weekend and takes an interest in classic cars and automotive engineering.

![The same car-show memory leads to ADD or SKIP depending on the selected memory](figures/workflow.png)

In test row 179, the selected memory only mentions customizing cars. The candidate supplies a specific type, classic cars, so the model returns **ADD**. In row 227, the selected memory already establishes Dave’s preference for classic cars. The visit is new information but adds no other car type, so the model returns **SKIP**.

The question and candidate are identical in both cases, so their cosine similarity is identical too. **Changing the selected memory changes what the candidate contributes to the answer.**

+++

## 2　Set up the environment

- **Recompute scores offline.** Open this notebook in its directory, keep `RUN_GPU = False` and run all cells. The Python standard library and the bundled `results/` directory are sufficient.
- **Try two examples.** Import this notebook into a fresh Kaggle GPU session with Internet enabled. Set `RUN_GPU = True` in section 4 and run its cells in order. The example uses GPU 0.
- **Train and evaluate.** Select two T4s on Kaggle. Use a fresh session for each linked notebook in section 4. They keep Kaggle’s CUDA build of PyTorch and install the other dependencies.

The recorded run used PyTorch 2.11.0+cu130, Triton 3.6.0, Transformers 4.57.6, PEFT 0.18.1, BitsAndBytes 0.49.2, Accelerate 1.15.0 and FLA 0.4.2.

+++

## 3　Build decision examples from LoCoMo

We selected 140 questions from six [LoCoMo](https://github.com/snap-research/locomo) conversations. For each question, [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) retrieved the ten closest observation summaries by cosine similarity within that conversation. Retrieval had no access to the answers. Unlabeled candidates were not automatically counted as negatives.

Each input contains a `query`, zero to two `selected_memories` and one `candidate_memory`. Every memory has a time and text. The [fact annotations](critic/facts.tsv) determine training labels. At inference, the model only sees the question and memories in natural language.

| Contribution to the answer | Target |
| --- | --- |
| Adds at least one missing fact, even with partial overlap | `{"decision":"ADD"}` |
| Irrelevant or already covered in full | `{"decision":"SKIP"}` |

Splitting by conversation keeps every version of a question in the same partition.

| Split | Conversation IDs | Questions | ADD | SKIP | Decisions |
| --- | --- | ---: | ---: | ---: | ---: |
| Train | 26, 30, 41 | 87 | 441 | 541 | 982 |
| Validation | 44 | 18 | 101 | 138 | 239 |
| Test | 48, 50 | 35 | 160 | 231 | 391 |

The dataset contains **1,612 decisions**. Only training includes controlled rewrites. Validation and test use the original summaries. Labels were AI-assisted without an independent second annotation. See the [data recipe](DATASET.md).

+++

## 4　Train, run inference and evaluate

### Reproduce the experiment on Kaggle

Download the [training bundle](https://huggingface.co/datasets/Huoyiit/MemoryCritic-LoCoMo-v1/resolve/c0b5c6a6a7e0a580b91d8cbf019e7a6ae4145fb6/memorycritic-sft.zip) and [evaluation bundle](https://huggingface.co/Huoyiit/Ling-3.0-tiny-MemoryCritic-QLoRA/resolve/61b7d5f00e543a9e684a0c83fdcd8c4a70d51ee7/memorycritic-eval-v1.zip). Attach the appropriate ZIP as a private Kaggle Dataset under Input. To evaluate the published weights, go straight to 03.

| Step | Input and action | Output |
| --- | --- | --- |
| [01 Inspect the base](notebooks/01_baseline.ipynb) | Attach the training bundle. Preview ten examples, then set `RUN_FULL = True` in the last cell | 239 validation predictions |
| [02 Train on two GPUs](notebooks/02_qlora_ddp.ipynb) | Attach the training bundle. Set `PER_GPU = 8` and `RUN_FULL = True` and run all cells | `memorycritic-ddp-qlora.zip` and a resume checkpoint |
| [03 Evaluate independently](notebooks/03_evaluation.ipynb) | Attach only the evaluation bundle and run all cells to compare base Ling and the bundled adapter | `memorycritic-evaluation.zip` |

To fit the model on a T4, QLoRA freezes the base in 4-bit NF4 and updates only **2,064,384** LoRA parameters on the q, k, v and o projections. Only the assistant’s decision JSON and end token contribute to the loss.

The run used FP16 compute with LoRA rank 8, alpha 16 and dropout 0.05. Two GPUs synchronized gradients, normally processing 16 examples per update. AdamW reached a peak learning rate of 0.0002 after ten warmup steps, then used cosine decay. Training took 62 updates per epoch for three epochs. See the [training configuration](config/train.json).

Notebook 03 uses the published epoch 3 adapter by default. Allow about 16 GB of disk space for the first base model download.

<details>
<summary>Evaluate your own adapter</summary>

1. Download `memorycritic-ddp-qlora.zip` from `/kaggle/working/` in notebook 02 and put it in `output/` in your local tutorial directory. Keep `memorycritic-ddp-resume.pt` separately to resume training.
2. Follow the [data recipe](DATASET.md) to rebuild the retrieval cache and audit records. Move any old bundle aside, then run [`python build_evaluation.py`](build_evaluation.py) in the tutorial directory. The published checks expect epoch 3. If another epoch wins, keep the actual selection and update the checks in the script and notebook 03.
3. Verify the splits and model configuration. Calculate the SHA-256 digest of the manifest inside the new bundle locally.

```python
import hashlib
import zipfile

with zipfile.ZipFile("output/memorycritic-eval-v1.zip") as z:
    print(hashlib.sha256(z.read("memorycritic-eval.json")).hexdigest())
```

4. Set `MANIFEST_SHA` in the first section of 03 to that digest and attach only the new bundle. Download `/kaggle/working/memorycritic-evaluation.zip` after the run. Keep the original digest when evaluating the published weights.

</details>

<details>
<summary>Resume training or evaluation on two GPUs</summary>

- **02 prints Writing.** The script files are ready. Continue to section 7 to start training. If memory runs out, use a fresh `RUN_NAME` and set `PER_GPU = 4` for two accumulation steps.
- **Training stops in 02.** Once the old processes exit, rerun section 7 in the same session. For a new session, attach your checkpoint, set `RESUME_FROM` in the first cell and run from the start.
- **Inference stops in 03.** Back up the JSON files and logs under `memorycritic-progress-*/`. Avoid restarting active workers. With 392 records on GPU 0 and 390 on GPU 1 and the session variables intact, resume at the merge check in section 7. After a kernel restart, rerun from the start to reuse saved predictions if the working directory and settings are unchanged.

</details>

### Try Dave’s two examples with the published adapter

Enable `RUN_GPU` in the first code cell below. The example downloads and verifies the bundle, reading only the adapter and test inputs. Inspect the [pinned model code](https://huggingface.co/inclusionAI/Ling-3.0-tiny/tree/9a98e35fe1c9ee255f78dd64771c7ae15a799481) before loading it with `trust_remote_code=True`.

<details>
<summary>Try a missed example or download the adapter separately</summary>

Set `SAMPLE_LINES = (179, 227, 134)` below to include the Calvin example from the [error analysis](RESULTS.md). For standalone use, put the [weights](https://huggingface.co/Huoyiit/Ling-3.0-tiny-MemoryCritic-QLoRA/resolve/61b7d5f00e543a9e684a0c83fdcd8c4a70d51ee7/adapter_model.safetensors) and [configuration](https://huggingface.co/Huoyiit/Ling-3.0-tiny-MemoryCritic-QLoRA/resolve/61b7d5f00e543a9e684a0c83fdcd8c4a70d51ee7/adapter_config.json) in the same directory. The weights have SHA-256 digest `a0ec2e8010321d6fcec756299e16ae383e0740a1a8a4b8a1bca36ab52b8bc745`.

</details>

```{code-cell} ipython3
RUN_GPU = False
from pathlib import Path
import csv, hashlib, io, json, os, subprocess, sys, tempfile, zipfile
from importlib.metadata import version
from urllib.request import urlopen
```

```{code-cell} ipython3
EVAL_URL = "https://huggingface.co/Huoyiit/Ling-3.0-tiny-MemoryCritic-QLoRA/resolve/61b7d5f00e543a9e684a0c83fdcd8c4a70d51ee7/memorycritic-eval-v1.zip"
EVAL_SHA = "b9c3a107c1b247ee037dd04450b63f94bc80760555ea89800ebcd2b9f21ec32e"
BASE_ID = "inclusionAI/Ling-3.0-tiny"
REVISION = "9a98e35fe1c9ee255f78dd64771c7ae15a799481"
SAMPLE_LINES = (179, 227)

def load_bundle(blob, adapter_dir):
    if hashlib.sha256(blob).hexdigest() != EVAL_SHA:
        raise ValueError("Expected the published v1 evaluation bundle")
    with zipfile.ZipFile(io.BytesIO(blob)) as bundle:
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            (adapter_dir / name).write_bytes(bundle.read("adapter/" + name))
        inputs = [json.loads(line) for line in bundle.read("test-inputs.jsonl").splitlines()]
    messages = {r["line"]: r["messages"] for r in inputs if r["line"] in SAMPLE_LINES}
    assert set(messages) == set(SAMPLE_LINES)
    assert all([m["role"] for m in chat] == ["system", "user"] for chat in messages.values())
    first, second = (json.loads(messages[i][1]["content"]) for i in (179, 227))
    assert first["query"] == second["query"]
    assert first["candidate_memory"] == second["candidate_memory"]
    assert first["selected_memories"] != second["selected_memories"]
    return messages

if RUN_GPU:
    adapter_dir = Path(tempfile.mkdtemp(prefix="memorycritic-adapter-"))
    with urlopen(EVAL_URL, timeout=120) as stream:
        examples = load_bundle(stream.read(), adapter_dir)
    print(json.loads(examples[179][1]["content"]))
```

```{code-cell} ipython3
if RUN_GPU:
    deps = [
        "transformers==4.57.6", "peft==0.18.1", "accelerate==1.15.0",
        "bitsandbytes==0.49.2", "huggingface-hub==0.36.2", "einops>=0.8,<1",
        "flash-linear-attention==0.4.2", "fla-core==0.4.2",
        "torch==" + version("torch").split("+")[0],
    ]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *deps])
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel
    from fla.ops.kda import fused_recurrent_kda

    assert torch.cuda.is_available(), "Select a GPU runtime"
    torch.cuda.set_device(0)
    folder = snapshot_download(BASE_ID, revision=REVISION, max_workers=3,
        allow_patterns=["*.json", "chat_template.jinja", "model*.safetensors",
                        "configuration_bailing_moe_v3.py", "modeling_bailing_moe_v3.py"])
    cfg = AutoConfig.from_pretrained(folder, trust_remote_code=True, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(folder, trust_remote_code=True, local_files_only=True)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(
        folder, config=cfg, local_files_only=True, trust_remote_code=True, use_safetensors=True,
        quantization_config=quant, dtype=torch.float16, device_map={"": 0},
        attn_implementation="eager", low_cpu_mem_usage=True).eval()
    layers = [m for m in base.modules() if type(m).__name__ == "BailingMoeV3KimiDeltaAttention"]
    assert len(layers) == 18 and base.is_loaded_in_4bit
    for layer in layers:
        layer.mode = "fused_recurrent"
    model = PeftModel.from_pretrained(base, str(adapter_dir), local_files_only=True,
                                      is_trainable=False).eval()
    assert model.get_model_status().enabled is True
```

```{code-cell} ipython3
def parse_decision(raw):
    try:
        obj = json.loads(raw, object_pairs_hook=tuple)
    except (ValueError, TypeError):
        return "INVALID"
    for label in ("ADD", "SKIP"):
        if obj == (("decision", label),):
            return label
    return "INVALID"

assert parse_decision('{"decision":"ADD","decision":"SKIP"}') == "INVALID"
assert parse_decision('{"decision":"SKIP"}') == "SKIP"

def predict(chat):
    ids = tok.apply_chat_template(chat, tokenize=True, add_generation_prompt=True,
                                  enable_thinking=False, return_tensors="pt").to("cuda:0")
    with torch.inference_mode():
        output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
            do_sample=False, num_beams=1, use_cache=True, max_new_tokens=24,
            eos_token_id=cfg.eos_token_id, pad_token_id=cfg.pad_token_id)
    tail = output[0, ids.shape[1]:].tolist()
    if tail and tail[-1] == cfg.eos_token_id:
        tail.pop()
    raw = tok.decode(tail, skip_special_tokens=False).strip()
    return raw, parse_decision(raw)

if RUN_GPU:
    for line in SAMPLE_LINES:
        raw, decision = predict(examples[line])
        print(line, raw, decision)
```

The recorded outputs were `{"decision":"ADD"}` for row 179 and `{"decision":"SKIP"}` for row 227. Only the selected memory changed.

**Optional · Try your own memories.** After running the GPU example above, set `RUN_CUSTOM = True` and edit the question or memories in the next cell. The example reuses the system instruction. The hiking club adds a missing fact, so the target is `ADD`. This is an illustrative input, not a measured test result.

```{code-cell} ipython3
RUN_CUSTOM = False

def judge(query, selected_memories, candidate_memory):
    payload = {"query": query, "selected_memories": selected_memories,
               "candidate_memory": candidate_memory}
    user = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    chat = [examples[179][0], {"role": "user", "content": user}]
    raw, decision = predict(chat)
    if decision == "INVALID":
        raise ValueError(f"Unexpected model output: {raw!r}")
    return {"decision": decision}

if RUN_CUSTOM:
    if not RUN_GPU:
        raise RuntimeError("Enable RUN_GPU and run the preceding cells in section 4 first.")
    selected = [{"time": "2026-04-12", "text": "Mina joined the chess club."}]
    candidate = {"time": "2026-04-15", "text": "Mina joined the chess and hiking clubs."}
    answer = judge("Which clubs did Mina join?", selected, candidate)
    if answer["decision"] == "ADD":
        selected.append(candidate)
    print(answer)
```

## 5　How much did fine-tuning help?

**Choose the adapter on validation.** Over 186 updates, mean loss fell from 0.11884 to 0.02456. Epoch 3 achieved the highest validation Macro-F1 at **85.94%**, so we used it for testing.

![Training loss and validation Macro-F1 over three epochs](figures/training.png)

**Compare five methods on the same 391 test decisions.** The cosine and MiniLM reranker thresholds were chosen on validation. Accuracy measures the fraction of correct decisions. Macro-F1 gives the F1 scores for ADD and SKIP equal weight.

![170 more correct decisions than base Ling, with gains of 43.48 points in accuracy and 53.28 points in Macro-F1](figures/benchmark.png)

- **Fine-tuning.** Incorrect additions fell from 226 to 18, while missed additions rose from 1 to 39. The model filtered out more distractions at the cost of losing some useful evidence.
- **The role of selected memories.** We frame memory selection as a sequence of decisions. At each step, the fine-tuned model considers the memories already selected and decides whether the next candidate adds information that helps answer the user’s question. To test this ability, we kept the adapter and test labels fixed. Macro-F1 rose from 80.92% with the selected memories hidden to **84.57%** with them visible, a gain of **3.65 percentage points**. On this test set, **seeing the selected memories helped the model judge the usefulness of the next candidate more accurately**.

The test covers 35 questions in two conversations. These results measure individual memory decisions. The effect on downstream answers remains untested.

Recompute all five scores offline from the [saved decisions](results/predictions.csv) below.

```{code-cell} ipython3
paths = [Path("results"), Path("guide/finetuning/ling-3.0-tiny/memorycritic/results")]
results = next((p for p in paths if (p / "predictions.csv").is_file()), None)
if results:
    with (results / "predictions.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 391 and {int(r["line"]) for r in rows} == set(range(1, 392))
    print(f"{'Method':18} {'Correct':>8} {'Accuracy':>10} {'Macro-F1':>10}")
    for key in ("cosine", "reranker", "base", "without_memory", "critic"):
        hits = sum(r[key] == r["decision"] for r in rows)
        f1 = []
        for tag in ("ADD", "SKIP"):
            tp = sum(r[key] == r["decision"] == tag for r in rows)
            total = sum((r[key] == tag) + (r["decision"] == tag) for r in rows)
            f1.append(2 * tp / total)
        print(f"{key:18} {hits:8} {hits/len(rows):10.2%} {sum(f1)/2:10.2%}")
else:
    print("Offline scores skipped. Open this notebook next to results/predictions.csv.")
```

[Detailed results](RESULTS.md) · [Full audit script](audit_results.py) · [AI use](AI_USAGE.md)

Contributed by [@huoyiit](https://github.com/huoyiit). Data adapted from [LoCoMo by Maharana et al.](https://aclanthology.org/2024.acl-long.747/) under the attribution and noncommercial terms of [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Retain the [source and modification notice](critic/NOTICE.txt) and review the [Ling-3.0-tiny model terms](https://huggingface.co/inclusionAI/Ling-3.0-tiny/tree/9a98e35fe1c9ee255f78dd64771c7ae15a799481).
