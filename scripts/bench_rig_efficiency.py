"""RigEfficiency. Compare verified synthesized loops with handwritten optimized C."""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import struct
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter_ns

from rigai.compiler import compile_rig, default_rigc_bin, run_sandboxed_binary
from rigai.kernel_v71_core import Driver, pk_i64
from rigai.rigtrain import autonomy, tomorrow, transfer
from rigai.rigtrain.behavior import execute
from rigai.rigtrain.tomorrow_tasks import private_probes, signed
from rigai.rigtrain.verified_library import digest

# Independent implementations, authored for this comparison. GCC is free to vectorize.
LOOPS = {
    "lag_product": "d[i] = x * (i ? b[i-1] : 0) + y;",
    "running_weight": "s += x + y * h; h += x; d[i] = s;",
    "envelope": "d[i] = (x - y) ^ h; if (y > h) h = y;",
    "three_scans": "s += x + y * h; h ^= x; t ^= s; u += t; d[i] = u;",
}
OPTIONS = ("-O3", "-march=native", "-fwrapv", "-std=gnu11")


def reference(name, rows):
    out = []
    acc = parity = total = prior = 0
    for i, (a, b) in enumerate(rows):
        if name == "lag_product":
            v = a * rows[i - 1][1] + b if i else b
        elif name == "running_weight":
            acc += a + b * prior
            prior += a
            v = acc
        elif name == "envelope":
            v = signed(a - b) ^ prior
            prior = max(prior, b)
        elif name == "three_scans":
            acc += a + b * prior
            prior ^= a
            parity ^= signed(acc)
            total += parity
            v = total
        else:
            raise ValueError(name)
        out.append(signed(v))
    return tuple(out)


def c_source(name, rows, count):
    left, right = zip(*rows)
    return f"""
#include <stdint.h>
#include <stdio.h>
#include <time.h>
#define N {len(rows)}
typedef int64_t I;
static const I A[N] __attribute__((aligned(64))) = {{{",".join(map(str, left))}}};
static const I B[N] __attribute__((aligned(64))) = {{{",".join(map(str, right))}}};
static I D[N] __attribute__((aligned(64)));
static I now(void) {{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000000000LL + ts.tv_nsec;
}}
__attribute__((noipa)) static I stream(I *restrict d, const I *restrict a, const I *restrict b, I n) {{
    I s=0,h=0,t=0,u=0;
    for (I i=0;i<n;++i) {{
        I x=a[i],y=b[i];
        {LOOPS[name]}
    }}
    return n;
}}
int main(void) {{
    stream(D,A,B,N);
    I start=now(), n=0;
    for (int i=0;i<{count};++i) {{
        n=stream(D,A,B,N);
        __asm__ volatile("":::"memory");
    }}
    I elapsed=now()-start;
    fwrite(&elapsed,8,1,stdout);
    fwrite(&n,8,1,stdout);
    fwrite(D,8,N,stdout);
}}
"""


def driver(rows, count):
    d = Driver("candidate", "stream", mode="i64", imports=("std/time.rig",))
    n = len(rows)
    a, b = (d.ro(pk_i64(col)) for col in zip(*rows))
    dst = d.zeros(n * 8)
    args = [dst, a, b, f"{n}:i64"]
    d.call(args, "i64")
    d.raw("  %start: i64 = call time_now_ns()")
    d.raw("  br again(0:i64)")
    d.raw("again(%i: i64):")
    result = d.call(args, "i64")
    d.raw("  %next: i64 = add.i64 %i, 1:i64")
    d.raw(f"  %more: bool = lt.i64 %next, {count}:i64")
    d.raw(f"  br %more, again(%next), finish({result})")
    d.raw("finish(%n: i64):")
    d.raw("  %stop: i64 = call time_now_ns()")
    d.raw("  %elapsed: i64 = sub.i64 %stop, %start")
    d.emit("%elapsed", "i64", 0)
    d.emit("%n", "i64", n)
    d.raw(f"  %bytes: i64 = syscall 1:i64, 1:i64, {dst}, {n * 8}:i64")
    return d.render()


def measure(name, plan, rigc, rows, *, count=4096, repeats=8):
    if not rows or count < 1 or repeats < 2:
        raise ValueError("Invalid benchmark sizes")
    n = len(rows)
    expected = pk_i64([n, *reference(name, rows)])
    times = {"rig": [], "c": []}
    with tempfile.TemporaryDirectory(prefix="rig-efficiency-") as dirname:
        folder = Path(dirname)
        (folder / "candidate.rig").write_text(plan.source())
        (folder / "main.rig").write_text(driver(rows, count))
        built = compile_rig(rigc.resolve(), folder / "main.rig", folder / "rig")
        if not built.ok:
            raise RuntimeError(built.stderr_raw)
        (folder / "bench.c").write_text(c_source(name, rows, count))
        subprocess.run(["gcc", *OPTIONS, "bench.c", "-o", "c"], cwd=folder, check=True)
        for rep in range(repeats):
            for binary in ("rig", "c") if rep % 2 == 0 else ("c", "rig"):
                run = run_sandboxed_binary(folder / binary, folder)
                if not run.ok or run.stdout[8:] != expected:
                    raise RuntimeError(f"Native mismatch: {name}, {binary}")
                elapsed = struct.unpack("<q", run.stdout[:8])[0]
                if elapsed <= 0:
                    raise RuntimeError("Invalid native clock")
                times[binary].append(elapsed)
    medians = {k: round(statistics.median(v) / (count * n), 4) for k, v in times.items()}
    return {
        "iterations": count,
        "output": digest(reference(name, rows)),
        "rig_source": digest(plan.source()),
        "c_source": digest(c_source(name, rows, count)),
        "ns": times,
        "ns_per_row": medians,
        "rig_over_c_time": round(statistics.median(times["rig"]) / statistics.median(times["c"]), 3),
    }


def run(rigc, folder):
    allowed = os.sched_getaffinity(0)
    cpu = min(allowed)
    try:
        os.sched_setaffinity(0, {cpu})
        report = _run(rigc, folder)
        report["cpu"] = next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        )
        report["core"] = cpu
        return report
    finally:
        os.sched_setaffinity(0, allowed)


def _run(rigc, folder):
    end = tomorrow.read(folder / "end.gz")
    if end["compiler"] != autonomy.compiler_id(rigc) or end["version"] != tomorrow.version():
        raise ValueError("Wrong compiler or search version")
    bank = autonomy.unpack(end["bank"])
    rng = random.Random(30131)
    rows = tuple((rng.randint(-(2**35), 2**35), rng.randint(-(2**35), 2**35)) for _ in range(4096))
    report = {
        "input": digest(rows),
        "rows": len(rows),
        "gcc": subprocess.check_output(["gcc", "-dumpfullversion"], text=True).strip(),
        "flags": OPTIONS,
        "compiler": end["compiler"],
        "policy": digest(bank),
        "cases": {},
    }
    for name in LOOPS:
        autonomy.idle()
        start = perf_counter_ns()
        result = transfer.solve(lambda r, k=name: reference(k, r), rigc, bank=bank)
        case = {"search_ns": perf_counter_ns() - start, "queries": result.questions, "status": result.reason}
        report["cases"][name] = case
        if plan := result.plan:
            tests = tuple(private_probes(1469))
            if execute(plan, tests, rigc) != tuple(reference(name, r) for r in tests):
                raise RuntimeError("Private check failed")
            case["program"] = plan.key
            case.update(measure(name, plan, rigc, rows))
    autonomy.idle()
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rigc", type=Path, default=default_rigc_bin())
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.out.write_text(json.dumps(run(args.rigc, args.archive), indent=2, sort_keys=True) + "\n")
