#!/usr/bin/env python3
"""Wrapper around llama.cpp/convert_hf_to_gguf.py that supports pruned-vocab pre-tokenizer override."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LCPP = ROOT / "tools" / "llama.cpp"
sys.path.insert(0, str(LCPP))
sys.path.insert(0, str(LCPP / "gguf-py"))


def main() -> int:
    force_pre: str | None = None
    argv = [sys.argv[0]]
    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == "--force-pre-tokenizer" and i + 1 < len(sys.argv):
            force_pre = sys.argv[i + 1]
            i += 2
        else:
            argv.append(sys.argv[i])
            i += 1
    sys.argv = argv

    import convert_hf_to_gguf as conv  # type: ignore
    from conversion.base import TextModel  # type: ignore

    if force_pre:
        orig_fn = TextModel.get_vocab_base_pre

        def _patched(self, tokenizer):  # type: ignore
            try:
                return orig_fn(self, tokenizer)
            except NotImplementedError:
                return force_pre

        TextModel.get_vocab_base_pre = _patched  # type: ignore

    conv.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
