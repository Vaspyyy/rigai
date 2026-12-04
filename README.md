<img src="assets/icon.svg" width="64" height="64" alt="">

# RigAI

RigAI is a research project in **recursive self-improvement (RSI)** on consumer hardware. The goal is for **Rai Nano**, a family of small local models, to rewrite and optimize the software it runs on, then use each verified upgrade to do the next round of engineering.

## How the loop closes

**RigInfer**, an inference engine written in Rig, is the first target. A Nano worker running on RigInfer gets a work order to rewrite a quantized matrix-vector kernel in its own runtime. RigAI checks the candidate against an independent numerical reference, runs regression tests, and measures its speed against the active version. A runtime that passes those checks and meets the speed target can be promoted for Nano to use in the next cycle. The same approach can target the compiler or the tools used to train the next Nano. [RSI research plan](docs/RESEARCH.md#recursive-self-improvement-rsi-capability-ladder)

Nano already runs on RigInfer and has switched to a faster runtime revision after promotion. In two early trials of Nano rewriting its active runtime, a CPU kernel rewrite ran out of time and a GPU kernel rewrite failed to produce valid SPIR-V. Sustained Nano-authored upgrades are the research milestone. [Runtime promotion and live RSI experiments](results/rsi/live_rsi_on_riginfer_report.json)

## How Nano writes a verified patch

RigAI starts with a unit of work it can check independently. A planning model supplies the task and acceptance criteria. Nano writes the patch in Rig, a low-level language written in typed SSA form. The same verification path handles a voxel-index implementation and a candidate kernel for Nano’s own runtime. [Rig language and compiler](https://github.com/Vaspyyy/rigc)

A work order specifies the source digest, target function and its signature, expected behavior, acceptance check, and retry budget. [Work-order protocol](src/rigai/protocol.py)

1. **Propose.** The worker supplies a replacement body or asks a question about an underspecified contract.
2. **Verify.** RigAI checks the source digest, applies the candidate to a temporary copy, and uses `rigc` to validate the program and edit scope. An independent check exercises the compiled code against the contract.
3. **Repair or return.** Within the retry budget, the worker can try again using a compiler diagnostic or a failing example. RigAI returns a diff and check results when the candidate passes. It reports clarification, stale source, or failure as explicit outcomes.

The voxel demo asks for the linear index in a 16 × 16 × 16 chunk with x stored contiguously, then y, then z. The first candidate compiles and returns 256 for `(1, 0, 0)`, where the acceptance check expects 1. Once the swapped axes are fixed, the candidate passes the check across all 4,096 coordinates.

## Try it locally

The demo uses scripted candidates and runs without model weights. Run it on x86-64-v3 Linux with Python 3.11+, uv, and a built `rigc` inside its Git checkout. From a RigAI checkout, use Make and a C toolchain to build the compiler revision used in the holdout runs. [uv installation](https://docs.astral.sh/uv/getting-started/installation/)

```bash
git clone https://github.com/Vaspyyy/rigc.git ../rigc
git -C ../rigc switch --detach 7af3215
make -C ../rigc
export RIGC_BIN="$(cd ../rigc && pwd)/build/rigc"

uv sync --locked
uv run rigai demo
```

If you already have that compiler built, set `RIGC_BIN` to its absolute path and start with `uv sync --locked`. The demo prints JSON for the successful repair, a stale-source rejection, and a clarification request about an unspecified axis order.

To try the same work order with your own model, point RigAI at a running OpenAI-compatible server. Use the server URL before `/v1` and substitute the model ID it serves.

```bash
uv run rigai run-chunk --base-url http://127.0.0.1:8080 --model YOUR_MODEL_ID
```

Run `uv run rigai bench --help` for options to evaluate a model on the checked-in suites. Python callers can submit a work order directly to the verifier. [`run_work_order` implementation](src/rigai/harness.py)

## How RigAI measures progress

For RSI, RigAI tracks **planning-model tokens per verified improvement to RigAI itself**. The test of a successful cycle is whether the upgraded system can deliver its next improvement with less time, compute, or outside help.

At the worker level, RigAI tracks **verified code work orders per second**. It divides the number of implementation and repair tasks that passed by the time spent on all code tasks, including failed attempts, compilation, and acceptance checks. RigAI reports success rate alongside throughput so the cost of choosing a faster worker is visible.

These runs used a Ryzen 7 5800X and an RTX 3070 with 8 GB of VRAM. The held-out suite contained 160 code tasks and 16 clarification tasks.

| Worker configuration | Code tasks passed within budget | Verified code work orders/s | VRAM including desktop | Report |
| --- | ---: | ---: | ---: | --- |
| Rai Nano 3 1.5B | 75/160 | 1.006 | 2,671 MiB | [exp310d](results/holdout_v4/exp310d_h4_rai3_1.5b_rlvr.json) |
| Rai Nano 3 1.5B with Rai Nano 2 7B fallback | 114/160 | 0.585 | 6,662 MiB | [exp310g](results/holdout_v4/exp310g_h4_rai3_cascade_cross.json) |

Both runs asked for clarification on all 16 ambiguous tasks and on zero code tasks. The full comparison includes the model formats, compiler revision, and per-category results. [Holdout methodology and results](docs/RESEARCH.md#exp-308310--milestone-3-riginfer-puny-fix-69-153-record-3-repeatability--one-shot-sealed-eval_holdout_v4-2026-12-02)

The experimental **Rai Puny** orchestrator takes on multi-function changes by turning a feature specification into dependent work orders. On a cold run for a nine-function RigInfer module, it verified six functions locally and escalated three. The planning model produced 1,596 output tokens with delegation and 2,442 when implementing the module directly. The assembled module passed a separate end-to-end check. [Run report](results/riginfer/exp308c_riginfer_nano3_cross.json)

[Original design](docs/DESIGN.md) · [Experiment ledger](docs/LEDGER.md) · [Training and evaluation scripts](scripts/)
