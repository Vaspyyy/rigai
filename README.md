<img src="assets/icon.svg" width="64" height="64" alt="">

# RigAI

**Rai Nano 1** is the planned first RigAI model, a local worker that writes Rig for an orchestrating LLM. The orchestrator supplies a bounded job, a function interface and a way to check the result. The worker proposes a small patch. A local harness compiles it with `rigc`, runs the specified checks and returns the patch with evidence, or reports what prevented completion.

The deployment target is a Ryzen 7 5800X and an RTX 3070 with 8 GB of VRAM. The project is at the design stage. The first milestone is to measure how quickly an orchestrator can get a correct Rig edit from an existing small model on that machine.

[Read the co-design and evaluation plan](docs/DESIGN.md) · [Experimental research backlog](docs/RESEARCH.md) · [Rig compiler](https://github.com/Vaspyyy/rigc)

## Milestone 1 Quickstart

```bash
uv sync
uv run pytest
uv run rigai check-env
uv run rigai demo

# Run the 12-task Milestone 1 benchmark against a local OpenAI-compatible server:
uv run rigai bench --base-url http://127.0.0.1:8080 --model <model-name> --grammar none
uv run rigai bench --base-url http://127.0.0.1:8080 --model <model-name> --grammar body-or-clarify

# Reproduce the 4-way RTX 3070 baseline matrix (1.5B & 3B x unconstrained vs Rig GBNF):
python3 scripts/run_baseline_matrix.py
```
