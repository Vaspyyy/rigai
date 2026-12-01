# Rai Nano 1 and Rig

## What an orchestrator delegates

Rai Nano 1 is the first planned RigAI worker. An orchestrating LLM decides what the program should do, divides the job and owns integration. Nano receives one implementation decision at a time with enough context to finish it. A useful first release can implement a specified function, repair a function from a failing example, and explain precisely when the specification leaves a choice open.

Consider a voxel world. The orchestrator chooses the terrain, chunk layout, coordinate convention and appearance. One good Nano job is “implement the linear index of a voxel in this chunk.” A second could be “emit the exposed-face mask under these six neighbor rules.” Those jobs admit small independent references. Choosing what the world should look like stays with the orchestrator. This division also makes training practical: we can tell whether an implementation works without teaching a reward model to judge a scene.

## One work order, end to end

For the index job, the orchestrator supplies the following inputs. The fields describe a proposed local protocol.

| Field | Example |
| --- | --- |
| Source identity | Repository revision, pinned compiler revision, target file, function name and digest of the original source |
| Scope | Replace the body of `chunk_index` only. Keep its three i64 parameters, i64 result and pure effect declaration. |
| Contract | Coordinates are in 0 through 15 inclusive on each axis. Store x contiguously, then y, then z. Inputs outside the contract are the caller’s responsibility. |
| Context | Current definition, signatures of available helpers and one neighboring function showing the module’s conventions |
| Acceptance | Harness-owned check `chunk-index-16`. Expected indices include 1 for (1,0,0), 16 for (0,1,0), 256 for (0,0,1) and 4095 for (15,15,15). |
| Budget | One initial candidate and one repair, under a caller-supplied wall-clock limit |

The worker returns a replacement body against the supplied digest. The harness applies it to an isolated copy, checks scope and compiles the containing program. For this job an independent reference enumerates coordinates in z/y/x loop order, increments a counter and checks all 4,096 results. This catches axis swaps that pass a corners-only test. Run generated native code with bounded resources, isolated from the working checkout and the check definitions.

On a mismatch the harness gives Nano one failing input, expected value and actual value. The response carries a status, patch when successful, source and compiler revisions, checks run, attempts and elapsed time. Distinguish a failed candidate, a failed verifier and a stale source digest so the caller can retry the right operation. If axis order was never specified, return a clarification request before generating a body. The orchestrator reviews and applies successful edits against the matching revision.

## Compiler contract

At the inspected `rigc` revision, Rig already has a compact agent-facing representation: typed SSA text with explicit operations, block arguments and strict layout. The compiler emits static x86-64 Linux binaries and supports Vulkan compute kernels. It reports structured errors, and its `--map` output supplies function and effect information. The repository provides working programs, negative fixtures and CPU reference tools. These are enough to bootstrap ordinary source edits today. [Rig language and compiler reference at f51bb95](https://github.com/Vaspyyy/rigc/blob/f51bb95/CLAUDE.md) · [Guide to examples and diagnostics](https://github.com/Vaspyyy/rigc/blob/f51bb95/skill/SKILL.md)

| Need | First implementation | Possible compiler addition |
| --- | --- | --- |
| Compact context | Extract the target source and relevant signatures from the pinned checkout. Treat map addresses as compiled addresses. | Versioned source spans for declarations and bodies |
| Reliable repair | Preserve the diagnostic code and span and include the corresponding source excerpt. Check the whole patched unit. | Incremental checking if repeated full checks dominate latency |
| Fewer generated tokens | Reuse the caller’s function header and unchanged source verbatim. Keep a readable Rig diff as the review surface. | A grammar interface for legal continuations if invalid syntax accounts for enough failures |
| Semantic verification | Use explicit contracts plus independent outputs. For GPU tasks specify device, tolerance and the comparison cases. Record skipped device checks. | A stable manifest of oracle capabilities across compiler revisions |

The compiler can reject many ill-formed programs. It can accept a perfectly typed index calculation with two axes swapped. That distinction determines which examples enter training and which patches the worker may report as verified.

## Model and training

Start with a pretrained dense coding model in the 1.5B–3B range as a candidate. Preserve its ability to follow an English work order. Compare an unmodified checkpoint given the Rig reference and examples against the same checkpoint after supervised fine-tuning. Choose size and tokenizer using performance on held-out work orders.

Build examples from Rig standard-library functions, tests, benchmarks and actual repairs. Each record needs a work order, permitted context, compiler revision, patch and reproducible oracle. A negative fixture labels a compiler rejection. It becomes a repair example only after the intended behavior and a checked correction are available. Split by module, algorithm and synthetic generator family before making variants. Keep held-out solutions and near-duplicates out of retrieval as well as training. Replay the corpus when the compiler changes and tag incompatible records.

Once supervised training works, trial reinforcement learning with verifiable rewards on tasks with an independent oracle. Reward correctness first. Compare length or runtime only among passing implementations. Evaluate on separate cases that the repair loop never sees. PocketRL is an option for that training experiment. Its authors report 14.3 GiB peak for their 1.5B RL workload and 22.5 GiB for 7B. Those measurements concern math post-training on a 5090. Budget a Rig run from its own rollout lengths and measured peak memory. A low-bit training remainder, sparse-model recovery and local training within 8 GB are research questions. [PocketRL, Tables 1–3](https://arxiv.org/abs/2611.37942)

## Inference on the RTX 3070

Begin with one resident four-bit model, one request and the base tokenizer. For scale, streaming 1.5 billion four-bit weights once per generated token moves 0.75 GB per step. At the design assumption of 448 GB/s peak that gives an illustrative weight-only ceiling of about 597 tokens/s. Scales, cache traffic, kernel launches and other work consume part of that budget. Actual streamed bytes depend on the architecture. A 500 tokens/s goal for one stream is a measurement question. No Rai Nano throughput has been measured.

Try the following changes independently, retaining those that improve time to a correct edit on the target machine.

| Experiment | Why it could help | Deciding measurement |
| --- | --- | --- |
| Cache exact prompt prefixes | Repeated work orders share compiler instructions and module context. | Cold and warm time to first token, cache hit rate and peak VRAM |
| Draft from nearby source, then verify blocks with the target | Repairs often reuse identifiers and instruction sequences. A learned block drafter is a later candidate if copy coverage is low. | Accepted output tokens per verification step, including draft cost and rejected suffixes |
| Factor out fixed syntax and test Rig-specific tokens | The harness can supply the header. Within the generated body, forced spans can be processed together, but still need to update the model state. | Output bytes, actual model tokens, pass rate and elapsed time on identical edits |
| Profile quantization and kernel variants | Smaller weights can save bandwidth. Unpacking, sparse gathers or extra launches can consume the saving. | End-to-end decode at matched quality, plus prefill and peak allocation for each format |

Only pursue compiler-guided vocabulary projection, activation sparsity, 2:4 sparsity or CUDA graph/kernel fusion after profiling the baseline. For MoE, measure the union of experts a speculative block touches and time any host transfers. For long context, budget weights, KV cache, runtime buffers, desktop use and any concurrent Vulkan oracle against the same 8 GB. Schedule device verification separately if residency conflicts. Record aggregate throughput across workers separately from latency for one orchestrator.

## Delivery sequence

1. **While Rig evolves**, pin a compiler revision and build the function-edit harness around existing files. Start with pure CPU jobs covering implementation, repair and ambiguous contracts. The first vertical slice is the chunk-index work order from request through exhaustive check and a stale-patch rejection.
2. **Before training**, freeze a held-out task set. Run the same tasks with the orchestrator alone and with the orchestrator delegating to an unmodified small model. Include context preparation, generation, compilation, tests, retries and escalations in the clock.
3. **When the supported Rig subset is stable**, train Nano on checked examples and repeat the comparison with the same context and repair budget. Track first-attempt correctness, correctness within budget, and orchestrator interventions. Expand to kernels when an independent reference and device check exist.
4. **Optimize the measured bottleneck.** Report correct jobs per hour across all requests, median and p95 request latency, cold/warm prefill, actual generated tokens/s and peak VRAM. Keep failure counts beside latency so early failures cannot masquerade as speed. Advance a faster variant only when held-out correctness holds and the orchestrator finishes comparable work sooner.

The first decision is whether delegation buys the orchestrator time on real Rig changes. The baseline can answer that before the project commits to a custom model architecture, new language syntax or a GPU inference engine.

Once Rai Nano proves function-level reliability and throughput, the next architectural pillar scales delegation from single functions to full multi-function features via **Rai Puny** (a local "neural task compiler" paired with deterministic `rigc --map` analysis, guarded against the weak-oracle trap by Frontier-owned outer acceptance oracles), evaluated end-to-end across **System A (Frontier-only)**, **System B (Frontier → Nano)**, and **System C (Frontier → Puny → Nano)** with **`RigInfer`** (a Rig-native inference engine) as the graduation exam. See [docs/RESEARCH.md](RESEARCH.md#ecosystem-architecture-rai-puny-riginfer-and-measurable-rsi) for the full ecosystem architecture, System A/B/C protocol, and RSI capability ladder.
