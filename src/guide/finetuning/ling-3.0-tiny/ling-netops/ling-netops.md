---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.6
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Fine-tune Ling-3.0-tiny for multi-turn tool calls in optical networks

[@ljh136123](https://github.com/ljh136123) · [Issue #11](https://github.com/inclusionAI/ling-cookbook/issues/11) · [中文](ling-netops-zh.ipynb)

During an optical network inspection, an operator needs to know how much received power has dropped and which connection needs another measurement. Alarms lack the full measurement history. The list of power changes identifies each receiver by device and port, but the power history requires a connection ID. Operators have to match the two through the connection inventory.

This recipe uses single-GPU QLoRA to fine-tune **Ling-3.0-tiny** to perform those queries. If every drop is below the task threshold of 10 dB, the model can stop after checking the list. Otherwise it selects one qualifying receiver, retrieves its connection ID and verifies both readings. The operator can follow the citations in the recommendation back to the tool responses.

## Before and after fine-tuning

We evaluate the eight channels in topology 3 in their original port order. Both runs use the same BF16 base, prompt, tools and greedy Transformers decoding, one prompt at a time. **A decision passes if it agrees with the attenuator setting and its cited measurements support it.** Any qualifying receiver is acceptable.

| Metric | Base | Released LoRA |
| --- | ---: | ---: |
| End-to-end success | 18.40% (53/288) | **97.92% (282/288)** |
| Retrieved the connection for a listed port | 63/133 | 133/133 |
| Confirmed power at a qualifying receiver | 58/133 | 133/133 |
| Passed when the first row did not qualify but another did | 0/13 | 13/13 |
| Requested an unnecessary recheck | 73/152 | 3/152 |

Of 288 steps, 136 had a setting at or above the threshold and 152 were below it. Three of the 136 had measured drops below 10 dB. They remain in the overall score. That leaves 133 lists with a qualifying receiver, including 13 that require skipping the first row. We score eight resets separately.

The released adapter retained all 53 passes and added 229, a gain of 79.51 percentage points using unrounded rates. Each channel gained 22 to 35 passes.

Run Sections 1–4 on a CPU to rescore saved outputs. For GPU inference or training, download the assets in Section 1 and continue with Section 5.

[Training configuration](rx/config.json) · [Inference](hf_inference.py) · [Scoring](pair_score.py) · [Dataset and traces](https://github.com/ljh136123/ling-cookbook/releases/download/ling-optical-inspection-v3.0.2/ling-optical-inspection-data-v3.0.2.zip) · [LoRA adapter](https://github.com/ljh136123/ling-cookbook/releases/download/ling-optical-inspection-v3.0.2/ling-optical-inspection-lora-v3.0.2.zip) · [SHA-256](https://github.com/ljh136123/ling-cookbook/releases/download/ling-optical-inspection-v3.0.2/SHA256SUMS)

## 1. Replay a tool call

Start at the repository root or in the notebook directory. The first cell needs only the Python 3.10+ standard library. It runs the saved requests from both models through the tools and prints each query and the final citations.

```{code-cell} ipython3
import json
import os
import sys
from pathlib import Path

home = Path.cwd()
if not (home / "rx" / "tools.py").is_file():
    home = home / "guide/finetuning/ling-3.0-tiny/ling-netops"
assert (home / "rx/tools.py").is_file()
sys.path.insert(0, str(home))
from rx.examples import describe, examples

cases = list(examples())
assert cases[0][1]["adapted"].messages[:2] == cases[1][1]["adapted"].messages[:2]
for sid, traces in cases:
    print(sid, [p["drop_db"] for p in traces["adapted"].screen["ports"]], "dB")
    for name, session in traces.items():
        print(f"  {name:10} {describe(session)}")
```

### Download the dataset and weights

The next cell fetches the two ZIPs and verifies the files against `assets.json`. To run offline, place both ZIPs in a directory and point `LING_OPTICAL_ASSETS` to it.

Alternatively, run these commands from `guide/finetuning/ling-3.0-tiny/ling-netops/`.

```bash
python -B -S -m rx.examples
python -B -S hydrate.py --download
python -B -S -m rx.verify
python -B -S -m unittest test_setup
```

Look for `53/288 -> 282/288` on the line labelled `Transformers BF16 native-lora`. Section 5 explains the separate batched comparison at the end.

```{code-cell} ipython3
from hydrate import install

local = os.environ.get("LING_OPTICAL_ASSETS")
install(local or home, download=not local)

from rx.eval import inputs
from rx.tools import HOME, lines, site
from rx.train import OUT, C

views = inputs()
settings = dict(lines(HOME / "audit/operations.jsonl"))
assert set(views) == set(settings)
print(len(views), "observations", sum(v["kind"] == "reset" for v in settings.values()), "resets")
```

### Pass arguments from one tool to the next

The first user message contains the active alarms as JSON. The model can make one call per turn and up to six per conversation.

| Tool | Arguments | Response |
| --- | --- | --- |
| `query_rx_changes` | None | Receiver count and three largest drops |
| `query_topology` | `resource_id` and `port` from the same row | Inventory entry with a `connection_id` |
| `query_optical_power` | The `connection_id` returned by the lookup | Reference and current power readings in dBm |

Replay a recorded recheck one turn at a time. The tools return measured data. The next arguments and final citations come from the saved model output. Each number in `evidence_refs` identifies a tool response.

```{code-cell} ipython3
from rx.demo import detail

sid, traces = cases[3]
record = detail(sid, traces["adapted"])
for step in record["steps"]:
    print(step["index"], step["call"])
    print(step["returned"])
print(record["answer"])
assert record["verified"]


```

If the largest drop is below 10 dB, the model can cite the list and return `below_limit`. If several receivers qualify, a complete lookup and power check for any one of them can support `recheck_rx`. The schema reserves `review` for missing readings. This dataset covers the first two actions.

## 2. Build conversations from measurements

The [BUPT optical transport experiment](https://github.com/shengnanli1996/optical-network-fault-dataset/blob/79b4a4fc6f31d04e7b2fe69966ac853ee471d863/docs/data_collection.md) started with the attenuator set to 2 dB. Operators increased it in 0.5 dB steps, waited 10 seconds before each capture, and reset it after reaching 20 dB. We score changes relative to the starting point. A 10 dB increase corresponds to a 12 dB reading on the instrument.

The [rebuild script](rebuild.py) matches readings by channel, port and metric. It converts power to dBm and excludes values at or below −60 dBm. The drop is the reference reading minus the current reading. The scorer reads instrument settings from a separate table.

- **Training** uses 407 observations from 11 channels on topologies 1 and 2. We deduplicate histories, pair reference times and vary the port order.
- **Test** on eight channels from topology 3. The 296 records contain 30 distinct alarm inputs and 294 combinations of alarms and receiver lists. None of those combinations appears in training, even if we ignore row order.

### Cover every receiver position

Mark each receiver with a bit indicating whether it meets the threshold. In a 010 list only the middle receiver qualifies. The source data contains just one 010 list and 34 lists where only the last receiver qualifies. The next cell compares these counts before and after augmentation.

```{code-cell} ipython3
from collections import Counter

from rx.augment import dataset, ports

before = lines(HOME / "data/train.jsonl")
after = dataset(HOME, C["strategy"])
assert after == lines(HOME / "data/sft.jsonl")


def flags(row):
    return "".join("1" if p["drop_db"] >= 10 else "0" for p in ports(row))


for group in (before, after):
    print(len(group), "histories", sorted(Counter(map(flags, group)).items()))
```

The training recipe changes the order of the rows and the time of the reference measurement.

**Vary the row order.** Keep the original conversations and rotate the rows of each new paired list three ways. Move the equipment, slot and port together so each receiver occupies each position once. The `orders` run and its two loss variants in Section 3 use all six permutations for mixed lists and lists with a peak drop in [8, 10) dB.

**Vary the reference time.** Keep the current readings, alarms and three ports fixed. Pick two earlier measurements on the same channel. Require both peak drops to fall within 8–12 dB, one below 10 dB and the other at or above it with at least one receiver still below the threshold. Exclude the original baseline. Keep the closest crossing per current capture.

```{code-cell} ipython3
pairs = lines(HOME / "data/windows.jsonl")
example = next(p for p in pairs if p["current"] == "0420f7d6269807deaf7e73fc")
a, b = example["views"]
assert a["alarms"] == b["alarms"] and a["topology"] == b["topology"]
from rx.augment import training_messages

for v, target in ((a, "below_limit"), (b, "recheck_rx")):
    messages = training_messages(v, target)
    print([p["drop_db"] for p in v["changes"]["ports"]], json.loads(messages[-1]["content"]))
```

The first two topologies yield 142 pairs. Combine 402 unique original conversations with 142 × 2 × 3 paired conversations and remove nine duplicates to obtain 1,245 training conversations. See [rx/augment.py](rx/augment.py).

### Rebuild from the original ZIPs

Download the three topology ZIPs and the metadata file ending in `documentation-and-metadata.zip` from the [v1.0.0 release](https://github.com/shengnanli1996/optical-network-fault-dataset/releases/tag/v1.0.0). Keep the filenames and replace `../bupt` below with their directory. The `--check` option compares all nine rebuilt files with the published inputs byte for byte.

```bash
python -B -S rebuild.py ../bupt ../rebuilt --check
python -B -S -m rx.verify --raw ../bupt
```

## 3. Compare training data and loss functions

Hold out three entire channels from the first two topologies for development. Of these 111 observations, 23 mix eligible and ineligible ports. The training side has 291 original conversations left. Count an observation as stable if the model supports its decision in all six display orders.

| Recipe | Change |
| --- | --- |
| `original` | Original conversations |
| `repeat` / `orders` | Repeat the original order or use all six permutations, with equal training counts |
| `weighted` | Use `orders` and weight the first generated token after the list by 12, normalizing by total weight |
| `turn` | Use `orders` and average two losses equally, the mean over all assistant tokens and the mean over the entire response after the list |
| `fixed` / `windows` | Use the same reference pairs with a fixed order or three rotations |

All seven runs use the same expert quantization and batched greedy decoder.

```{code-cell} ipython3
from rx.experiments import study

print("method    rows steps original/111 all6/111 mixed6/23 skip/82  stop-early  wrong-port")
for name, r in study():
    p = r["presentations"]
    print(
        f"{name:9} {r['records']:4} {r['steps']:5} {r['original']['proof']:12} "
        f"{r['all_six']:8} {r['mixed_all_six']:9} {r['must_skip_first']['proof']:7} {p['early_stop']:11} {p['wrong_port']:11}"
    )
```

| Condition | Histories | Updates | Stable / 111 | Stable mixed / 23 | Early stops / 666 | Wrong port / 666 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `original` | 291 | 146 | 87 | 3 | 18 | 23 |
| `repeat` | 621 | 312 | 104 | 18 | 9 | 5 |
| `orders` | 621 | 312 | 108 | 22 | 8 | 0 |
| `weighted` | 621 | 312 | 97 | 11 | 4 | 15 |
| `turn` | 621 | 312 | 109 | 22 | 1 | 0 |
| `fixed` | 858 | 430 | 106 | 20 | 10 | 0 |
| `windows` | 858 | 430 | 109 | 23 | 3 | 0 |

In the original order, `repeat` and `orders` both passed 108/111. Across all six permutations, they passed 104 and 108 observations respectively with equal training counts.

`turn` and `windows` each passed 109 observations in all six orders. To break the tie I compared the 82 presentations that required skipping the first row. The two recipes passed 81 and 82 respectively. I chose `windows` with ordinary cross-entropy.

## 4. Find the failing step

Refit the selected recipe on both training topologies. The following comparison uses the original receiver order and standard BF16 inference on topology 3. We had examined this topology in earlier work and used only the development split in Section 3 to select the recipe.

```{code-cell} ipython3
from pair_score import print_comparison, replay, score
from rx.score import label

checks = HOME / "audit/checks"
systems = ("native-bf16", "native-lora")
base_file = checks / "native-bf16.jsonl"
main = score(base_file, checks / "native-lora.jsonl")
print_comparison({"base": main["base"], "LoRA": main["adapted"]})
print("paired changes", main["comparison"]["moves"])
print("net changes per channel", dict(sorted(main["comparison"]["channel_deltas"].items())))


```

The base model named `query_topology` on all 133 lists with a qualifying receiver. It completed 63 lookups and confirmed power at a qualifying receiver in 58 cases. In the other 70 replies it emitted two requests 49 times and three requests 21 times. The executor rejected these replies before executing any lookup because it accepts one call per turn.

The adapter confirmed power at a qualifying receiver in all 133 cases. Across 296 observations including resets, mean executed calls fell from 2.084 to 1.919. Rejected requests do not count as executed calls.

### Score decisions and evidence separately

The [scorer](rx/score.py) replays the model's requests and checks that the list, inventory, measurements and citations refer to the same connection. The model may choose a different qualifying receiver or use a different number of calls. The `evidence only` count checks the citations. The main table also requires agreement with the instrument setting.

```{code-cell} ipython3
from rx.positions import detailed


def grade(name):
    raw = replay(checks / (name + ".jsonl"), views)
    return {k: label(k, r, settings[k]) for k, r in raw.items()}


graded = {n: grade(n) for n in systems}

for name in systems:
    result = detailed(checks / (name + ".jsonl"), views, settings)
    print(name, "evidence only", result["proof"], "of", result["n"], "joint", result["outcomes"])
conflicts = [v for v in graded["native-lora"].values() if v["measured"] != v["actual"]]
assert len(conflicts) == 3
print(sorted((v["channel"], v["setting_db"], v["peak"]) for v in conflicts))
print("Original-order lists with an ineligible first entry and a valid alternative")
for k, row in graded["native-bf16"].items():
    if not row["reset"] and row["measured"] and not row["first_is_hot"]:
        drops = [p["drop_db"] for p in views[k]["changes"]["ports"]]
        print(k[:8], drops, "base", row["passed"], "LoRA", graded["native-lora"][k]["passed"])

from pair_score import sessions

current = sessions(checks / "native-lora.jsonl", views)
print("False rechecks with LoRA")
for k, row in graded["native-lora"].items():
    if row["false_recheck"]:
        case = current[k]
        readings = case.actions[-1][1]["rx_dbm"]
        print(k[:8], "peak", row["peak"], "dB", readings, case.answer, "supported", case.proof())
```

Three 10.0 dB steps produced maximum measured drops of 9.9, 9.5 and 9.9 dB. A recheck would lack measurement support. Stopping would disagree with the instrument. All three steps remain in the denominator.

There were three other errors, all unnecessary rechecks. In record `630eb49e`, the three drops were 7.4, 9.0 and 9.0 dB. The model retrieved a change from −13.6 to −22.6 dBm on `C175`. It still requested a recheck for this 9.0 dB drop.

### What changes when the rows move?

These diagnostics check measurement support only. The order test covers all 296 observations in six orders each. The reference test uses a separate set of 108 pairs. It keeps current readings fixed and changes the reference time to check whether the model can justify both decisions.

```{code-cell} ipython3
from rx.experiments import standard

audit = standard()
r = audit["native-lora"]
order = r["orders"]
print(
    "All six",
    order["all_six"],
    "/",
    order["observations"],
    "mixed",
    order["mixed_all_six"],
    "/",
    order["mixed"],
)
print(
    "Eligible first vs skip first",
    f"{order['mixed_first_eligible_rate']:.2%}",
    f"{order['mixed_skip_first_rate']:.2%}",
)
print("Different decisions across orders", order["changed_decision"])
print("Different references", r["controls"])
print("Unbound requests", r["unbound"])

from rx.augment import presentations
from rx.tools import parse

key = "235daee5fd0bad02a6eda2d2"
shown = dict(presentations({key: views[key]}))
for row in lines(checks / "native-lora-orders.jsonl"):
    if row["id"] not in (key + ".012", key + ".102"):
        continue
    ports_shown = shown[row["id"]]["changes"]["ports"]
    query, _ = parse(row["texts"][1][0])
    requested = site(query["arguments"])
    offered = [site(p) for p in ports_shown]
    print(row["id"][-3:], offered, "request", requested, row["stop"])
    assert (requested in offered) == (row["stop"] == "answered")
```

This LoRA supported all six orders on 256/296 observations, including 36/41 mixed lists. With equal weight for each mixed list, the evidence pass rate was 100.00% when the first item qualified and 93.90% when it did not. With a different measured reference for the same current capture, the adapter supported both decisions for 100/108 pairs.

**A binding error after a permutation.** On observation `235daee5` all three ports qualify. After swapping the first two rows, the model requested `NE1-4/11 T_IN`. The list contains `NE1-4/1 WIN` and `NE1-1/11 T_IN`. The tool rejects the request with `unbound_port`. These errors affected 28 observations in 50 of 1,776 presentations, all with three qualifying receivers. Seven observations received different valid action types across orders.

```{code-cell} ipython3
connections = set()
for name, ep in cases[2][1].items():
    print(name, describe(ep))
    assert ep.proof()
    connections.add(ep.answer["resource"])
assert len(connections) == 2
```

The two models selected different connections and supported their decisions. To adapt the evaluation, define the available queries and required evidence in `Session.fetch` and `Session.proof` in [rx/tools.py](rx/tools.py). Update the independent evidence check and business labels in [rx/score.py](rx/score.py) as well.

## 5. Single-GPU training and inference

```{code-cell} ipython3
from rx.verify import adapter

summary = json.loads((OUT / "summary.json").read_bytes())
assert summary["config"] == C
print("trainable", adapter(OUT / "adapter"), "steps", summary["steps"], "peak MiB", summary["peak_mib"])
print("training", summary["training"])
print("GPU", summary["gpu"], summary["dependencies"])
print("model revision", C["revision"])
print("adapter SHA-256", summary["weights"])
```

The run used Linux, Python 3.12, an RTX 4090 D with 24 GB of memory and CUDA 12.8. Store frozen routed experts in NF4 and keep the rest of the base in BF16. Use PEFT to apply rank-16 LoRA with alpha 32 to attention projections in the top 12 blocks, for 2,617,344 trainable parameters. Use the official chat template and supervise assistant outputs only.

The main run used seed 136123 and AdamW with a learning rate of 0.0002 and four gradient accumulation steps. Save the adapter at the last of 624 updates over two epochs. Each epoch supervises 64,654 of 1,158,643 tokens. Training took 464.59 seconds with peak allocated GPU memory of 15,823 MiB. The script checks for 20,000 MiB of free GPU memory at startup.

The main table uses single-prompt Transformers inference on the BF16 base. Section 3 and the final `Batched checks` block use a batch decoder. In the latter, compare `nf4-base` with `sft` under matched quantization. We report the two decoders separately.

Download the assets in Section 1, then run the following commands from the `ling-netops/` directory. The loader checks 41 files before using the [pinned base checkpoint](https://huggingface.co/inclusionAI/Ling-3.0-tiny/tree/9a98e35fe1c9ee255f78dd64771c7ae15a799481).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-gpu.txt
python -m pip install --no-deps fla-core==0.4.2 flash-linear-attention==0.4.2
python -m pip check
export LING_HOME="$HOME/models/Ling-3.0-tiny"
python -m recipe.model_files "$LING_HOME" --download
bash run.sh -m rx.train --check
```

### Run the published adapter

The first two commands run two examples each. The next three reproduce the main comparison. The last four vary the display order and the reference time. Generation uses greedy decoding with thinking disabled and at most 96 tokens per turn. Choose fresh output paths.

```bash
bash run.sh hf_inference.py
bash run.sh hf_inference.py --adapter
bash run.sh hf_inference.py --save base.jsonl
bash run.sh hf_inference.py --adapter --save lora.jsonl
python -B -S pair_score.py base.jsonl lora.jsonl

bash run.sh hf_inference.py --adapter --orders --save orders.jsonl
python -B -S -m rx.positions orders.jsonl
bash run.sh hf_inference.py --adapter --paired --save paired.jsonl
python -B -S -c "from pathlib import Path; from rx.experiments import pair_check; print(pair_check(Path('paired.jsonl')))"
```

### Train your own adapter

`workspace.py` copies training conversations and visible observations into a new directory. After training, load the new adapter on the BF16 base and compare its predictions against `base.jsonl` from the previous step.

```bash
python -B -S workspace.py ../power-run
bash ../power-run/run.sh -m rx.train
bash ../power-run/run.sh hf_inference.py --adapter --save fresh.jsonl
python -B -S pair_score.py base.jsonl ../power-run/fresh.jsonl
```

### Reproduce batched inference and development runs

Run all four conditions in the same training directory. After each run, `--mode verify` replays the saved outputs against the prompts. The `--score-from` command brings the predictions and instrument settings together in a separate directory for scoring.

```bash
for arm in bf16-base nf4-base sft reorder
do
    bash ../power-run/run.sh -m rx.eval "$arm"
    bash ../power-run/run.sh -m rx.eval "$arm" --mode verify
done
python -B -S workspace.py ../power-rescore --score-from ../power-run
(cd ../power-rescore && python -B -S -m rx.verify)
```

The commands below reproduce the `orders` experiment in Section 3.

```bash
python -B -S workspace.py ../dev-order --development orders
bash ../dev-order/run.sh -m rx.train
bash ../dev-order/run.sh -m rx.eval sft
bash ../dev-order/run.sh -m rx.eval sft --mode verify
python -B -S -m rx.positions ../dev-order/rx/results/sft/predictions.jsonl --development
```

## Data and references

- [Source measurements](https://doi.org/10.5281/zenodo.23471382) by Shengnan Li, Fubin Wang, Min Zhang and Danshi Wang, BUPT, 2026. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This recipe normalizes units, matches ports, pairs references, permutes rows and generates tool-use conversations.
- The evaluation draws on [BFCL, ICML 2025](https://proceedings.mlr.press/v267/patil25a.html) and [ToolSandbox, Findings of NAACL 2025](https://aclanthology.org/2025.findings-naacl.65/). The permutation test draws on [work on order sensitivity, Findings of NAACL 2024](https://aclanthology.org/2024.findings-naacl.130/).

## AI usage

I used Codex to help process measurements and write training and evaluation scripts. The base model named the right tool on all 133 lists that required a lookup but completed only 63 lookups. I asked Codex to align the raw replies with executed requests and tool responses by session. In 49 replies the model attempted two lookups and in 21 it attempted three. The executor accepts one per turn. I separated tool names, completed lookups and power confirmations in the report and added a regression test.

Some sessions ended even though a receiver qualified. I asked Codex to reorder the rows without changing the readings and compare the decisions turn by turn. It suggested a 12× loss weight for the first generated token after the list. Over 666 development presentations, premature stops fell from eight to four, but wrong port selections rose from zero to 15. I kept ordinary cross-entropy with paired references and row rotations. I compared fixed and rotated port orders using 858 training conversations in each run. Of the 23 development lists with both eligible and ineligible receivers, the number with supported decisions in all six orders rose from 20 to 23.
