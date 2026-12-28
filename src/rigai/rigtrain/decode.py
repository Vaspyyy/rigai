"""One resident LoRA policy, shared prompt prefill and graph-replayed Qwen2 decode."""

from __future__ import annotations

import inspect

import torch

from rigai.hf_constrained import (
    BatchedRolloutRow,
    left_pad_prompt_batch,
    split_batched_generation,
)

from .grammar import IndexedVocabulary, MaskBank, Processor


class DecodeBuffer:
    """Static addresses for one decode shape. Every prefill overwrites the live prefix."""

    def __init__(self, lm, batch, capacity, graphs, block=1):
        self.lm = lm
        self.batch = batch
        self.capacity = capacity
        self.graphs = graphs
        self.graph = None
        self.device = lm.device
        self.block = block
        self.token = torch.zeros((batch, block), dtype=torch.long, device=self.device)
        self.starts = torch.zeros(batch, 1, dtype=torch.long, device=self.device)
        self.pad = torch.zeros_like(self.starts)
        self.offset = torch.arange(block, device=self.device)
        self.keys = torch.arange(capacity, device=self.device)
        self.position = torch.zeros_like(self.token)
        self.column = torch.zeros(1, dtype=torch.long, device=self.device)
        self.valid = torch.zeros(batch, 1, 1, capacity, dtype=torch.bool, device=self.device)
        self.kv = []
        self.cache_name = (
            "cache" if "cache" in inspect.signature(lm.forward).parameters else "past_key_values"
        )

    def update(self, key, value, layer_idx, *args, **kwargs):
        k, v = self.kv[layer_idx]
        if self.block == 1:
            k.index_copy_(2, self.column, key)
            v.index_copy_(2, self.column, value)
        else:
            index = self.indices[:, None, :, None].expand_as(key)
            k.scatter_(2, index, key)
            v.scatter_(2, index, value)
        return k, v

    def prefill(self, prompts, pad_id):
        # Deduplicate exact prompts only. Do not retain any prompt KV across calls
        # (even for identical token ids, the policy may have just been updated).
        unique = {}
        inverse = [unique.setdefault(tuple(p), len(unique)) for p in prompts]
        ids, att, width = left_pad_prompt_batch(list(unique), pad_id)
        idx = torch.tensor(inverse, device=self.device)
        mask = torch.tensor(att, device=self.device)
        input_ids = torch.tensor(ids, device=self.device)
        positions = (mask.cumsum(-1) - 1).masked_fill_(mask == 0, 1)
        out = self.lm(
            input_ids=input_ids, attention_mask=mask, position_ids=positions, logits_to_keep=1, use_cache=True
        )
        cache = getattr(out, self.cache_name)
        for i, layer in enumerate(cache.layers):
            if i == len(self.kv):
                shape = (self.batch, layer.keys.size(1), self.capacity, layer.keys.size(-1))
                self.kv.append((layer.keys.new_zeros(shape), layer.values.new_zeros(shape)))
            for dest, src in zip(self.kv[i], (layer.keys, layer.values)):
                dest[: len(prompts), :, :width].copy_(src.index_select(0, idx))
        self.valid.zero_()
        self.valid[: len(prompts), 0, 0, :width].copy_(mask.index_select(0, idx))
        self.column.fill_(width)
        self.position.zero_()
        self.position[: len(prompts), 0].copy_(mask.sum(1).index_select(0, idx))
        self.pad[: len(prompts), 0].copy_(width - self.position[: len(prompts), 0])
        return out.logits[:, -1].index_select(0, idx).float(), input_ids.index_select(0, idx)

    def _forward(self):
        if self.block > 1:
            self.indices = self.starts + self.offset
            mask = (self.keys >= self.pad[:, :, None]) & (self.keys <= self.indices[:, :, None])
            return self.lm(
                input_ids=self.token,
                position_ids=self.indices - self.pad,
                attention_mask={"full_attention": mask[:, None]},
                use_cache=True,
                **{self.cache_name: self},
            ).logits.float()
        self.valid.index_fill_(3, self.column, True)
        return (
            self.lm(
                input_ids=self.token,
                position_ids=self.position,
                attention_mask={"full_attention": self.valid},
                use_cache=True,
                logits_to_keep=1,
                **{self.cache_name: self},
            )
            .logits[:, 0]
            .float()
        )

    def block_step(self, tokens, starts):
        self.token[: len(tokens)].copy_(torch.tensor(tokens, device=self.device))
        self.starts[: len(tokens), 0].copy_(torch.tensor(starts, device=self.device))
        return self._run()[: len(tokens)]

    def step(self, ids):
        self.token[: len(ids), 0].copy_(ids)
        logits = self._run()
        self.column.add_(1)
        self.position.add_(1)
        return logits[: len(ids)]

    def _run(self):
        if self.graphs:
            if self.graph is None:
                # Warmup/capture rewrite the same single KV slot. Only replay
                # advances the caller-visible sequence by one token.
                stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._forward()
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.output = self._forward()
            self.graph.replay()
            logits = self.output
        else:
            logits = self._forward()
        return logits


class RolloutEngine:
    """For standard Qwen2 + LoRA with a fixed resident policy and SDPA."""

    def __init__(
        self,
        model,
        vocab,
        *,
        graphs=True,
        block=1,
        eval_block=None,
        templates=None,
        compiler_drafts=False,
        parallel_drafts=False,
    ):
        self.compiler_drafts = compiler_drafts
        self.parallel_drafts = parallel_drafts
        self.eval_block = block if eval_block is None else eval_block
        if not (1 <= block <= 64 and 1 <= self.eval_block <= 64):
            raise ValueError("Draft blocks must contain 1 to 64 tokens")
        self.block = block
        self.templates = templates
        self.buffers = {}
        self.draft_stats = {
            key: {"tokens": 0, "checked": 0, "accepted": 0, "blocks": 0, "row_blocks": 0}
            for key in ("sample", "greedy")
        }
        self.previous = {}
        self.blocks = 0
        self.lm = model.get_base_model() if hasattr(model, "get_base_model") else model
        config = self.lm.config
        if (
            config.model_type != "qwen2"
            or getattr(config, "use_sliding_window", False)
            or config._attn_implementation != "sdpa"
            or getattr(self.lm, "is_loaded_in_4bit", False)
        ):
            raise ValueError("RigTrain graph decode requires dense Qwen2 SDPA. Use --hf-rollouts otherwise.")
        self.vocab = IndexedVocabulary(vocab)
        self.bank = MaskBank(config.vocab_size, self.lm.device)
        self.graphs = graphs and self.lm.device.type == "cuda"
        self.buffer = None

    @torch.no_grad()
    def generate(
        self,
        prompts,
        headers,
        modes,
        budgets,
        *,
        pad_id,
        eos_id,
        do_sample,
        temperature,
        top_p,
        record_masks,
        max_rows=0,
    ):
        if self.lm.training:
            raise RuntimeError("Rollouts require eval mode")
        if not len(prompts) == len(headers) == len(modes) == len(budgets) or not prompts or min(budgets) < 1:
            raise ValueError("Each prompt needs a header, mode and positive token budget")
        size = max_rows or len(prompts)
        if not 1 <= size <= self.bank.slots:
            raise ValueError("Invalid decode batch size")
        rows = []
        for start in range(0, len(prompts), size):
            sl = slice(start, start + size)
            rows.extend(
                self._batch(
                    prompts[sl],
                    headers[sl],
                    modes[sl],
                    budgets[sl],
                    pad_id,
                    eos_id,
                    do_sample,
                    temperature,
                    top_p,
                    record_masks,
                )
            )
        return rows

    def _batch(self, prompts, headers, modes, budgets, pad_id, eos_id, sample, temperature, top_p, record):
        from transformers import LogitsProcessorList

        width = max(map(len, prompts))
        n = len(prompts)
        steps = max(budgets)
        block = self.block if sample else self.eval_block
        required = width + steps + block - 1
        self.buffer = self.buffers.get(block)
        if self.buffer is None or self.buffer.capacity < required or self.buffer.batch < n:
            capacity = ((required + 511) // 512) * 512
            batch = max(n, self.buffer.batch if self.buffer else 0)
            capacity = max(capacity, self.buffer.capacity if self.buffer else 0)
            self.buffer = DecodeBuffer(self.lm, batch, capacity, self.graphs, block)
            self.buffers[block] = self.buffer
        proc = Processor(
            self.vocab,
            headers,
            prompt_len=width,
            row_modes=modes,
            row_max_new_tokens=budgets if len(set(budgets)) > 1 else None,
            record_masks=record,
        )
        scores, prefix = self.buffer.prefill(prompts, pad_id)
        seq = prefix.new_empty((n, width + steps))
        seq[:, :width] = prefix

        def grammar(input_ids, scores):
            slots = self.bank.lookup(proc.next_masks())
            return scores.masked_fill_(~self.bank.rows.index_select(0, slots), -torch.inf)

        # HF applies repetition penalties before the grammar and top-k/top-p
        # afterwards. Reuse its processors, including checkpoint-specific defaults.
        sampling = {"temperature": temperature, "top_p": top_p} if sample else {}
        cfg, _ = self.lm._prepare_generation_config(
            None,
            do_sample=sample,
            max_new_tokens=steps,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
            use_cache=True,
            **sampling,
        )
        cfg.max_length = width + steps
        self.lm._prepare_special_tokens(cfg, kwargs_has_attention_mask=True, device=prefix.device)
        processors = self.lm._get_logits_processor(
            generation_config=cfg,
            input_ids_seq_length=width,
            device=prefix.device,
            logits_processor=LogitsProcessorList([grammar] if block == 1 else []),
            model_kwargs={},
        )
        if block > 1:
            from .draft import verify_blocks

            return verify_blocks(
                self,
                scores,
                prefix,
                prompts,
                headers,
                modes,
                budgets,
                pad_id,
                eos_id,
                sample,
                record,
                processors,
            )
        for i in range(steps):
            scores = processors(seq[:, : width + i], scores)
            ids = torch.multinomial(scores.softmax(-1), 1).squeeze(1) if sample else scores.argmax(-1)
            seq[:, width + i] = ids
            if i + 1 == steps or proc.all_done:
                break
            # One sampled column crosses to the host. Queue the next forward
            # before parsing it so grammar work overlaps GPU execution.
            col = ids.tolist()
            if all(t == eos_id for t in col):
                break
            scores = self.buffer.step(ids)
            self.blocks += 1
            proc.advance(col)
        split = split_batched_generation(
            seq[:, : width + i + 1].tolist(),
            prompt_len=width,
            eos_id=eos_id,
            pad_id=pad_id,
            step_masks=proc.step_masks if record else None,
            budget_truncated=proc.budget_truncated,
            row_max_new_tokens=budgets,
        )
        return [
            BatchedRolloutRow(p, ids, masks, truncated)
            for p, (ids, masks), truncated in zip(prompts, split, proc.budget_truncated)
        ]
