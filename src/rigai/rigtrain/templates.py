"""Mine Rig continuations from training answers, matching modulo SSA names.

An index hit is a suggestion, never a grammar constraint or an oracle result.
The lookup has no access to the evaluation bank, test cases or reference bodies.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict, deque

# Keep punctuation, layout and opcode/type spellings. A complete SSA name may
# cover several BPE tokens. Rebinding only a single token would corrupt it.
_LEX = re.compile(r"%[a-zA-Z_]\w*|[a-zA-Z_][\w.]*|[0-9]+|[^\S\n]+|.", re.DOTALL)


def _key(parts):
    return tuple("%" if x.startswith("%") else x for x in parts)


class RigTemplates:
    def __init__(self, answers, tokenizer, max_lexemes=250_000):
        self.tok = tokenizer
        self.index = defaultdict(lambda: deque(maxlen=16))
        self.size = 0
        for answer in answers:
            if "entry:" not in answer:
                continue
            parts = _LEX.findall(answer)
            if self.size + len(parts) > max_lexemes:
                break
            self.size += len(parts)
            for i in range(4, len(parts)):
                self.index[_key(parts[i - 4 : i])].append((parts, i))
        if not self.size:
            raise ValueError("No Rig training bodies in the SFT proposal file")

    @classmethod
    def load(cls, path, tok):
        def answers():
            with path.open() as stream:
                for line in stream:
                    rec = json.loads(line)
                    if rec.get("split", "train") != "train":
                        raise ValueError("Draft templates must come from the training split")
                    msg = rec["messages"][-1]
                    if msg["role"] != "assistant":
                        raise ValueError("Expected SFT messages ending with an assistant answer")
                    yield msg["content"]

        return cls(answers(), tok)

    def continuation(self, prefix, count):
        """Longest recent syntactic match with a consistent one-to-one SSA renaming."""
        active = _LEX.findall(prefix[-512:])[-64:]
        if len(active) < 4:
            return 0, ""
        best_score = 0
        result = ""
        for parts, end in self.index.get(_key(active[-4:]), ()):
            rename, inverse = {}, {}
            score = 0
            for n, actual in enumerate(reversed(active), start=1):
                if n > end:
                    break
                old = parts[end - n]
                if old.startswith("%") and actual.startswith("%"):
                    if rename.get(old, actual) != actual or inverse.get(actual, old) != old:
                        break
                    rename[old] = actual
                    inverse[actual] = old
                elif actual != old:
                    break
                score += 1
                if old == actual and actual.startswith("%"):
                    score += 1
            if score > best_score:
                best_score = score
                result = "".join(rename.get(x, x) for x in parts[end : end + 2 * count])
        return best_score, result

    def guess(self, prefix, count):
        score, text = self.continuation(prefix, count)
        if not text:
            return 0, []
        return score, self.tok.encode(text, add_special_tokens=False)[:count]
