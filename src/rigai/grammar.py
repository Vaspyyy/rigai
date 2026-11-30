"""Track 1.1: Canonical Rig function-body GBNF grammars for constrained decoding.

Constrains an LLM (e.g. via llama-server's native `grammar` field) to emit
either a single-line `CLARIFY: ...` question or strictly canonical typed-SSA
Rig function-body lines (no comments, no infix, no untyped literals, no braces,
no prose preamble).
"""

from __future__ import annotations

from typing import Literal

GrammarMode = Literal["none", "body", "body-or-clarify"]

_GRAMMAR_TEMPLATE = r"""__ROOT__
clarify ::= "CLARIFY: " [^\r\n]{8,200} "\n"

body ::= "entry:\n" inst* term block*
block ::= ident block-params? ":\n" inst* term
block-params ::= "(" param (", " param)* ")"
param ::= ssa-val ": " type

inst ::= "  " (assign-inst | void-call-inst | store-inst | check-inst) "\n"
assign-inst ::= ssa-val ": " type " = " rhs
rhs ::= binop "." type " " opnd ", " opnd | castop "." type " " opnd | "select." type " " opnd ", " opnd ", " opnd | "ptradd.ptr " opnd ", " opnd | ("load" | "loadu") "." type " " opnd | ("load8" | "load16" | "load32") ".i64 " opnd | "call " ident "(" args? ")"

store-inst ::= ("store" | "storeu") "." type " " opnd ", " opnd | ("store8" | "store16" | "store32") ".i64 " opnd ", " opnd
void-call-inst ::= "call " ident "(" args? ")"
check-inst ::= "check " opnd

term ::= "  " (__RET__ | br-uncond | br-cond) "\n"
br-uncond ::= "br " target
br-cond ::= "br " opnd ", " target ", " target
target ::= ident ("(" args ")")?
args ::= opnd (", " opnd)*

opnd ::= ssa-val | literal | const-ref
ssa-val ::= "%" [a-zA-Z_][a-zA-Z0-9_]{0,20}
const-ref ::= "$" [A-Z_][A-Z0-9_]{0,24}
literal ::= "-"? [0-9]{1,12} ":" lit-type
ident ::= [a-zA-Z_][a-zA-Z0-9_]{0,24}

type ::= "i64" | "i32" | "bool" | "ptr" | "f64" | "f32"
lit-type ::= "i64" | "i32" | "bool" | "ptr"

binop ::= "add" | "sub" | "mul" | "div" | "rem" | "udiv" | "urem" | "and" | "or" | "xor" | "shl" | "shr" | "sar" | "eq" | "ne" | "lt" | "le" | "gt" | "ge" | "ult" | "ule" | "ugt" | "uge" | "min" | "max"
castop ::= "zext" | "sext" | "trunc" | "sitofp" | "fptosi" | "fpext" | "fptrunc" | "inttoptr" | "ptrtoint"
"""


def build_rig_body_grammar(
    *,
    ret_type: str = "i64",
    allow_clarify: bool = True,
) -> str:
    """Build a llama.cpp GBNF grammar for a canonical Rig function body."""
    root_rule = "root ::= clarify | body" if allow_clarify else "root ::= body"
    ret_expr = '"ret"' if ret_type == "void" else '"ret " opnd'
    return (
        _GRAMMAR_TEMPLATE.replace("__ROOT__", root_rule)
        .replace("__RET__", ret_expr)
    )
