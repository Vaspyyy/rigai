"""Finite scan plans for typed buffer layouts. A choice never contains source text."""

import re


def _rank_pair(dst, src, n, ty, choice):
    compare = "gt" if choice % 2 else "lt"
    first, second = ("%ia", "%ib") if choice < 2 else ("%ib", "%ia")
    zero = "0.0:f32" if ty == "f32" else "0:i64"
    return f"""entry:
  br test(0:i64, {zero}, {zero}, -1:i64, -1:i64)
test(%i: i64, %a: {ty}, %b: {ty}, %ia: i64, %ib: i64):
  %more: bool = lt.i64 %i, {n}
  br %more, read, done
read:
  %p: ptr = elem_ptr.{ty} {src}, %i
  %v: {ty} = load.{ty} %p
  %ca: bool = {compare}.{ty} %v, %a
  %cb: bool = {compare}.{ty} %v, %b
  %empty: bool = lt.i64 %ia, 0:i64
  %single: bool = lt.i64 %ib, 0:i64
  %win: bool = or.bool %empty, %ca
  %place: bool = or.bool %single, %cb
  %alt: {ty} = select.{ty} %place, %v, %b
  %alt_i: i64 = select.i64 %place, %i, %ib
  %new_b: {ty} = select.{ty} %win, %a, %alt
  %new_ib: i64 = select.i64 %win, %ia, %alt_i
  %new_a: {ty} = select.{ty} %win, %v, %a
  %new_ia: i64 = select.i64 %win, %i, %ia
  %ip: i64 = add.i64 %i, 1:i64
  br test(%ip, %new_a, %new_b, %new_ia, %new_ib)
done:
  %slot: ptr = elem_ptr.i64 {dst}, 1:i64
  store.i64 {dst}, {first}
  store.i64 %slot, {second}
  %count: i64 = clamp.i64 {n}, 0:i64, 2:i64
  ret %count"""


def _rank_value(src, n, choice):
    op = "lt" if choice == 3 else "gt"
    floor = "1e30:f32" if choice == 3 else "-1e30:f32"
    result = [
        "  ret %a",
        "  ret %b",
        """  %valid: bool = ge.i64 %i, 2:i64
  %gap: f32 = sub.f32 %a, %b
  %answer: f32 = select.f32 %valid, %gap, 0.0:f32
  ret %answer""",
        "  ret %a",
    ][choice]
    return f"""entry:
  br test(0:i64, {floor}, {floor})
test(%i: i64, %a: f32, %b: f32):
  %more: bool = lt.i64 %i, {n}
  br %more, read, done
read:
  %p: ptr = elem_ptr.f32 {src}, %i
  %v: f32 = load.f32 %p
  %ip: i64 = add.i64 %i, 1:i64
  %wins: bool = {op}.f32 %v, %a
  %empty: bool = eq.i64 %i, 0:i64
  %first: bool = or.bool %wins, %empty
  br %first, test(%ip, %v, %a), runner
runner:
  %places: bool = {op}.f32 %v, %b
  br %places, test(%ip, %a, %v), test(%ip, %a, %b)
done:
{result}"""


def _pack(kind, args, ty, choice):
    dst = args[0]
    n = args[-2] if kind == "threshold" else args[-1]
    src = args[0] if kind == "inplace" else args[1]
    value = "%v"
    lines = [
        "entry:",
        f"  br test(0:i64, 0:i64, {dst})",
        "test(%i: i64, %k: i64, %out: ptr):",
        f"  %more: bool = lt.i64 %i, {n}",
        "  br %more, read, done",
        "read:",
        "  %ip: i64 = add.i64 %i, 1:i64",
    ]
    if kind in ("mask", "index"):
        flags = args[-2]
        op = ("eq", "ne", "ne", "eq")[choice] if kind == "mask" else ("ne", "eq", "eq", "gt")[choice]
        test = int(kind == "index" and choice >= 2)
        lines.extend(
            [
                f"  %bp: ptr = ptradd.ptr {flags}, %i",
                "  %byte: i64 = load8.i64 %bp",
                f"  %keep: bool = {op}.i64 %byte, {test}:i64",
            ]
        )
        if kind == "index" or choice in (1, 3):
            value = "%i"
    if value == "%v":
        lines.extend([f"  %p: ptr = elem_ptr.{ty} {src}, %i", f"  %v: {ty} = load.{ty} %p"])
    if kind == "threshold":
        op = ("lt", "ge", "le", "gt")[choice]
        lines.append(f"  %keep: bool = {op}.f32 %v, {args[-1]}")
    if kind == "inplace":
        op = ("gt", "lt", "ne", "eq")[choice]
        lines.append(f"  %keep: bool = {op}.i64 %v, 0:i64")
    if kind == "mask":
        lines.extend(
            [
                "  %old: i64 = load.i64 %out",
                f"  %write: i64 = select.i64 %keep, {value}, %old",
                "  store.i64 %out, %write",
                "  %inc: i64 = zext.i64 %keep",
            ]
        )
        step = "%inc"
    else:
        lines.extend(["  br %keep, emit, test(%ip, %k, %out)", "emit:", f"  store.{ty} %out, {value}"])
        step = "1:i64"
    lines.extend(
        [
            f"  %kp: i64 = add.i64 %k, {step}",
            f"  %next: ptr = elem_ptr.{ty} %out, {step}",
            "  br test(%ip, %kp, %next)",
            "done:",
        ]
    )
    if kind == "inplace":
        lines.extend(
            [
                "  br tail(%k)",
                "tail(%j: i64):",
                f"  %rest: bool = lt.i64 %j, {n}",
                "  br %rest, clear, exit",
                "clear:",
                f"  %slot: ptr = elem_ptr.i64 {dst}, %j",
                "  store.i64 %slot, 0:i64",
                "  %jp: i64 = add.i64 %j, 1:i64",
                "  br tail(%jp)",
                "exit:",
            ]
        )
    lines.append("  ret %k")
    return "\n".join(lines)


def lower(layout, params, ret, choice):
    """Emit only for a supplied, compatible layout. Reserve internal SSA names."""
    kind, ty = layout
    signatures = {
        "pair": (("ptr", "ptr", "i64"), "i64", ("i64", "f32")),
        "scalar": (("ptr", "i64"), "f32", ("f32",)),
        "mask": (("ptr", "ptr", "ptr", "i64"), "i64", ("i64",)),
        "threshold": (("ptr", "ptr", "i64", "f32"), "i64", ("f32",)),
        "index": (("ptr", "ptr", "i64"), "i64", ("i64",)),
        "inplace": (("ptr", "i64"), "i64", ("i64",)),
    }
    if kind not in signatures or choice not in range(4):
        raise ValueError("Unsupported scan choice")
    types, returns, allowed = signatures[kind]
    if ret != returns or ty not in allowed or tuple(t for _, t in params) != types:
        raise ValueError("Layout and signature disagree")
    names = [name for name, _ in params]
    if len(set(names)) != len(names) or any(
        not re.fullmatch(r"%[A-Za-z_][A-Za-z0-9_]*", x) or x.startswith("%rq_") for x in names
    ):
        raise ValueError("Invalid parameter name")
    slots = [f"@{i}" for i in range(len(names))]
    if kind == "pair":
        body = _rank_pair(*slots, ty, choice)
    elif kind == "scalar":
        body = _rank_value(*slots, choice)
    else:
        body = _pack(kind, slots, ty, choice)
    return re.sub(r"@(\d+)", lambda m: names[int(m[1])], body.replace("%", "%rq_"))
