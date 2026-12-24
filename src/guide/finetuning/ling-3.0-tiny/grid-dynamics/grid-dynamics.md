---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Predict a warehouse transition with Ling-3.0-tiny

A robot moves in a fully observed grid with one crate. Given the walls, current coordinates and one action, predict the next robot and crate coordinates. Feed predicted states back for five steps. This checks whether a text model can execute stated transition rules. It cannot demonstrate discovery of physical laws from video or control of a real robot.

## Check a transition by hand

Run the notebook from this directory. The robot starts at (2,0), just above a crate at (2,1). Moving down pushes the crate into (2,2). Moving up hits the boundary. Blocking (2,2) would prevent both the robot and crate from moving down.

```{code-cell} python
from world import Board, messages, step

b = Board(5, ((0, 3), (1, 2), (2, 3), (4, 0), (4, 4)))
s = (2, 0, 2, 1)
for move in ["U", "D", "L", "R"]:
    print(messages(b, s, move)[1]["content"], "->", step(b, s, move))
```

## Split by layout

Seed 20261223 fixes generation. A map and all its rotations and reflections belong to one split. Each map has three starting states with a push, a blocked push or a distant crate. The training set uses all four actions from each start. The first rollout action is stratified by start type and the next four are random. Training uses only one-step transitions.

```{code-cell} python
from evaluate import score, copy_state, no_push
from world import generate

splits = generate()
for split, cases in splits.items():
    print(split, len(cases) // 3, "maps,", len(cases) * 4, "transitions")
for control in (copy_state, no_push):
    print(control.__name__, score(splits["dev"], control))
```

These CPU checks require only the Python standard library. Export to a new directory.

```bash
python -B test_grid.py -v
python -B world.py ../grid-data
python -B evaluate.py
```

Train, dev and test contain 96, 12 and 24 maps of size 5×5. A further 24 maps of size 7×7 change both context length and coordinate range. A predictor treating crates as walls scores 11/12 on one-step accuracy despite missing every push. The primary metric requires all four actions from the same state to be correct. Also inspect macro accuracy over event types, push accuracy, full five-step paths, final states and invalid outputs. Only a JSON array of four integer coordinates in valid free cells is accepted. Invalid states terminate a rollout as a failure. Valid mistakes are fed back without correction.

## Download the evaluation data and trained adapter

Save the [dataset and rollouts](https://github.com/zoechen281/ling-grid-dynamics/releases/download/v1.0.0/ling-grid-data.zip), [step-288 LoRA adapter](https://github.com/zoechen281/ling-grid-dynamics/releases/download/v1.0.0/ling-grid-adapter.zip) and [SHA256SUMS](https://raw.githubusercontent.com/zoechen281/ling-grid-dynamics/v1.0.0/SHA256SUMS) in a new `../grid-assets` directory next to this recipe. Download the raw checksum file. From the recipe directory on Linux, verify the archives and extract them separately. Stop if any check fails.

```bash
(
  cd ../grid-assets &&
  sha256sum -c SHA256SUMS &&
  python -m zipfile -e ling-grid-data.zip data &&
  python -m zipfile -e ling-grid-adapter.zip adapter &&
  (cd data && sha256sum -c SHA256SUMS) &&
  (cd adapter && sha256sum -c SHA256SUMS)
)
```

The archives contain eight JSONL files and the adapter, respectively. Keep the [pinned base model](https://huggingface.co/inclusionAI/Ling-3.0-tiny/tree/9a98e35fe1c9ee255f78dd64771c7ae15a799481) separate. Training and evaluation regenerate the examples with `world.py`. To check that the same splits are in use, compare each exported file with its released counterpart after the CPU steps above.

```bash
(
  for f in ../grid-assets/data/*.jsonl; do
    cmp "$f" "../grid-data/${f##*/}" || exit 1
  done
)
```

## Run on a suitable GPU host

Use a locally reviewed [model snapshot](https://huggingface.co/inclusionAI/Ling-3.0-tiny/tree/9a98e35fe1c9ee255f78dd64771c7ae15a799481) isolated from credentials and the network. Before loading custom Python, the script streams and verifies SHA256 hashes for 32 weight shards and nine configuration, code and tokenizer files.

The smoke environment uses Linux, Python 3.12.3, an RTX 4090, PyTorch 2.8.0+cu128, Triton 3.4.0, Transformers 4.57.6, PEFT 0.18.1, bitsandbytes 0.49.2, Accelerate 1.12.0, einops 0.8.2, fla-core and flash-linear-attention 0.4.2. Ling enables safe_gate for KDA with a lower bound of −5. [FLA 0.4.1](https://github.com/fla-org/flash-linear-attention/blob/v0.4.1/fla/ops/kda/chunk.py) accepts extra keyword arguments but does not implement these options. The script checks for explicit [gate arguments](https://github.com/fla-org/flash-linear-attention/blob/v0.4.2/fla/ops/kda/chunk.py) before loading weights.

For evaluation or training, set these variables in one shell and point the model path at the verified base directory. Use fresh output paths for each run.

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
MODEL=/path/to/verified/Ling-3.0-tiny
```

### Evaluate without training

Use the extracted adapter directory. The prompt lengths within each batch must match. Run each grid size separately.

```bash
ADAPTER=../grid-assets/adapter
python ling.py eval --model "$MODEL" --reviewed-local-code --batch-size 24 --split dev --output ../base-dev
python ling.py eval --model "$MODEL" --reviewed-local-code --batch-size 24 --split dev --adapter "$ADAPTER" --output ../tuned-dev
```

Inspect the four predictions for the first dev start. Coordinates list the robot’s x and y followed by the crate’s x and y.

```bash
head -n 4 ../base-dev/predictions.jsonl ../tuned-dev/predictions.jsonl
```

After fixing the configuration, repeat both evaluations on test and large with distinct output directories. Both variants use the same quantized base and greedy decoding for up to 24 new tokens, with thinking and the KV cache disabled. Predict all four actions at each start. Reuse the first action's prediction for the rollout, feeding only valid model predictions into the next step. Retain predictions.jsonl and metrics.json.

### Optional training run

Start with smoke mode. It generates all four actions for the first dev state and takes one optimizer step on eight training examples without warmup. It checks the loss and updates to LoRA B matrices. Inspect the peak memory for loading, decoding and training and the timings in smoke.json before proceeding. The smoke run exports no adapter. Training starts again from the base model.

```bash
python ling.py smoke --model "$MODEL" --reviewed-local-code --output ../grid-smoke
```

Use double-quantized NF4 with BF16 compute, rank 8 and alpha 16. Warm up to a learning rate of 0.0001 over nine steps, then apply cosine decay. Compute loss only on assistant tokens and EOS. Two epochs over 1,152 examples give 288 updates of eight examples each. The full run uses a microbatch of eight. Smoke mode accumulates eight microbatches of one.

After the smoke check, train from the base with a microbatch of 1, 2, 4 or 8. The script adjusts gradient accumulation to keep eight examples per update. For evaluation of this run, set `ADAPTER=../grid-run/adapter` instead and use fresh output paths.

```bash
python ling.py train --model "$MODEL" --reviewed-local-code --batch-size 8 --output ../grid-run
```

## What one smoke run showed

On the 4090 above, with some KDA kernels already compiled, loading took 21.24 seconds, four generations took 40.52 seconds in total and one update on eight examples took 52.61 seconds. PyTorch peak allocations were 7298, 4743 and 6327 MiB respectively, excluding unused allocator reserves. All 102 LoRA B matrices changed from their zero initialization. The smoke test skips the warmup used in full training.

On the first dev state, the base model returned four valid arrays but got only the upward move right. For the leftward push it repeated [3,3,2,3] instead of [2,3,1,3]. This illustrates why the evaluation checks both format and motion.

## Which actions improved after fine-tuning?

On one RTX 4090, the trainer took 2,234 seconds and peak PyTorch allocation reached 8,463 MiB. The adapter trained 2,804,736 parameters across 102 attention projections. We used the final adapter at step 288. The step and event macro columns are percentages. The other columns are counts. Invalid counts cover the four actions at each ground-truth start.

| Split | Model | All four | Step % | Event macro % | Push | Blocked push | Full path | Final state | Invalid |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5×5 dev | NF4 | 0/36 | 31.25 | 30.67 | 0/12 | 7/12 | 0/36 | 0/36 | 31/144 |
| 5×5 dev | QLoRA | 11/36 | 73.61 | 56.16 | 8/12 | 1/12 | 11/36 | 11/36 | 35/144 |
| 5×5 test | NF4 | 0/72 | 27.43 | 27.81 | 1/24 | 13/24 | 2/72 | 4/72 | 79/288 |
| 5×5 test | QLoRA | 21/72 | 74.65 | 61.16 | 18/24 | 5/24 | 17/72 | 17/72 | 66/288 |
| 7×7 large | NF4 | 1/72 | 29.86 | 27.49 | 6/24 | 7/24 | 1/72 | 1/72 | 88/288 |
| 7×7 large | QLoRA | 14/72 | 68.40 | 56.81 | 18/24 | 5/24 | 16/72 | 16/72 | 60/288 |

The all-four score rose by 29.17 percentage points on the 5×5 test. Of 24 layouts, 17 improved and seven tied. On 7×7 layouts the gain was 18.06 points, with 12 improvements, 11 ties and one decline. Three starts share each layout. A single training seed leaves retraining variability unknown. On both tests, the adapter still trailed the rule that treats the crate as a wall on the all-four score (48/72 for that control), even though the rule misses every push.

**Try the example at the top.** It is the first 5×5 test start. Moving down once, the base gives [2,1,2,1], overlapping the robot and crate. The adapter gives the correct [2,1,2,2]. On the next downward move a wall at (2,3) should stop the crate. The adapter gives [2,2,2,3], placing the crate inside the wall and ending the rollout. The tuned model solved 17 more valid pushes but eight fewer blocked pushes on this test. Overall accuracy hides the regression.

The adapter missed 19 of 24 blocked pushes on each test. All 38 misses were invalid states. In the [recorded results](https://github.com/zoechen281/ling-grid-dynamics/blob/v1.0.0/results.json), 169 inputs occurred more than once within a model and split across initial steps and rollouts. For 22 of these groups the generated text varied despite greedy decoding. We scored every occurrence in order. The cause is unknown, so a rerun may differ.

## AI assistance

Codex helped implement the simulator, training and evaluation scripts, prepare the bilingual guide and check the released files. The simulator supplied the labels. The no-push control exposed how common actions dominate step accuracy, so the evaluation also scores events equally and checks all four actions from each start.
