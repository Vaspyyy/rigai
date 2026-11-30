"""RESEARCH.md §3.6: Batch-free parallel Best-of-K worker filtered by 0.2ms `rigc`.

Exploits GA104's memory-bandwidth-bound decode ridge point (~22-45 parallel tokens):
dispatching K=4..8 concurrent completions to `llama-server -np K` shares prefix KV
and streams weights once per decode step, then filters candidates through `rigc`
(compiler + `--map` scope only; never touches the acceptance oracle) in ~1-2ms on CPU.
"""

from __future__ import annotations

import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rigai.compiler import compile_rig, default_rigc_bin, ensure_entry_wrapper, inspect_map, verify_map_scope
from rigai.protocol import TokenUsage, WorkerCandidate, WorkerContext
from rigai.rig_source import RigSourceError, replace_function_body
from rigai.workers import OpenAICompatWorker


class ParallelRigVerifiedWorker:
    """Samples K candidates concurrently (slot 0 greedy, slots 1..K-1 sampled) and picks the best compiling body."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        k: int = 4,
        adaptive_k: bool = False,
        sample_temperature: float = 0.4,
        max_tokens: int = 448,
        prompt_version: str = "v2",
        grammar_mode: str = "none",
        rigc_bin: Path | None = None,
    ) -> None:
        self.base_url = base_url
        self.model = model
        self.k = max(1, k)
        self.adaptive_k = adaptive_k
        self.sample_temperature = sample_temperature
        self.max_tokens = max_tokens
        self.prompt_version = prompt_version
        self.grammar_mode = grammar_mode
        self.rigc_bin = rigc_bin or default_rigc_bin()

    def _call_slot(self, idx: int, ctx: WorkerContext) -> tuple[int, WorkerCandidate]:
        temp = 0.0 if idx == 0 else self.sample_temperature
        w = OpenAICompatWorker(
            base_url=self.base_url,
            model=self.model,
            temperature=temp,
            max_tokens=self.max_tokens,
            prompt_version=self.prompt_version,  # type: ignore[arg-type]
            grammar_mode=self.grammar_mode,  # type: ignore[arg-type]
        )
        return idx, w.propose(ctx)

    def _compiles_cleanly(self, ctx: WorkerContext, cand: WorkerCandidate) -> bool:
        if cand.kind != "patch" or not cand.body:
            return False
        target_path = Path(ctx.work_order.source.target_file)
        orig_src = target_path.read_text(encoding="utf-8")
        try:
            patched_src, _ = replace_function_body(
                orig_src, ctx.work_order.scope.function_name, cand.body
            )
        except RigSourceError:
            return False

        with tempfile.TemporaryDirectory(prefix="rigai_kfilt_") as tmp:
            tmp_dir = Path(tmp)
            p = tmp_dir / target_path.name
            p.write_text(patched_src, encoding="utf-8")
            entry = ensure_entry_wrapper(tmp_dir, p)
            comp = compile_rig(self.rigc_bin, entry, tmp_dir / "b", stack_guard=True)
            if not comp.ok:
                return False
            m = inspect_map(self.rigc_bin, entry)
            return verify_map_scope(m, ctx.work_order.scope) is None

    def propose(self, context: WorkerContext) -> WorkerCandidate:
        if self.k == 1 or (self.adaptive_k and context.attempt == 1):
            return self._call_slot(0, context)[1]

        with ThreadPoolExecutor(max_workers=self.k) as pool:
            futs = [pool.submit(self._call_slot, i, context) for i in range(self.k)]
            results = [f.result() for f in futs]
        results.sort(key=lambda x: x[0])
        cands = [c for _, c in results]

        # Aggregate token/timing telemetry across the parallel batch
        tot_prompt = sum(c.usage.prompt_tokens for c in cands)
        tot_comp = sum(c.usage.completion_tokens for c in cands)
        tot_cached = sum(c.usage.cached_tokens for c in cands)
        max_decode_ms = max((c.usage.decode_ms for c in cands), default=0.0)
        ttfts = [c.usage.ttft_ms for c in cands if c.usage.ttft_ms is not None]
        agg_usage = TokenUsage(
            prompt_tokens=tot_prompt,
            completion_tokens=tot_comp,
            cached_tokens=tot_cached,
            decode_ms=max_decode_ms,
            ttft_ms=max(ttfts) if ttfts else None,
            decode_tok_s=(tot_comp / (max_decode_ms / 1000.0)) if max_decode_ms > 0 else None,
        )

        # If greedy slot 0 asks for clarification, honor it immediately unless a majority disagree
        if cands[0].kind == "clarify":
            clar_votes = sum(1 for c in cands if c.kind == "clarify")
            if clar_votes >= (self.k + 1) // 2:
                return WorkerCandidate(
                    kind="clarify",
                    question=cands[0].question,
                    usage=agg_usage,
                    raw_text=cands[0].raw_text,
                )

        # Filter candidates through real `rigc` (0.2ms each!)
        compiling: list[tuple[int, WorkerCandidate]] = []
        for idx, cand in enumerate(cands):
            if self._compiles_cleanly(context, cand):
                compiling.append((idx, cand))

        if compiling:
            # Prefer greedy slot 0 if it compiled; otherwise pick the most concise compiling body
            for idx, cand in compiling:
                if idx == 0:
                    return WorkerCandidate(
                        kind="patch", body=cand.body, usage=agg_usage, raw_text=cand.raw_text
                    )
            best = min(compiling, key=lambda pair: len(pair[1].body or ""))[1]
            return WorkerCandidate(
                kind="patch", body=best.body, usage=agg_usage, raw_text=best.raw_text
            )

        # Fallback: return greedy slot 0 (or first patch) so harness feeds diagnostic into repair turn
        chosen = next((c for c in cands if c.kind == "patch"), cands[0])
        return WorkerCandidate(
            kind=chosen.kind,
            body=chosen.body,
            question=chosen.question,
            usage=agg_usage,
            raw_text=chosen.raw_text,
        )
