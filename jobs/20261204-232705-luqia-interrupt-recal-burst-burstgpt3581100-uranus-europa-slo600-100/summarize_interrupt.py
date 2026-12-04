#!/usr/bin/env python3
"""SLO 600/100 attainment of each run of the interrupt job, per replay window.

Reads <out>/<run>/replay_replay.jsonl (one line per request: arrival_s, ttft, itl,
output_len, error) and, for int_r*, <run>/interrupt/interrupt_summary.json. A request is
good as bench_production scores it: a first token, TTFT <= 600 ms, and TPOT (sum of ITLs
over output - 1) <= 100 ms; requests are binned by arrival. Windows are fixed replay
minutes, plus a window aligned to each interrupt (-5 .. +10 min around its replay second)
scored for every run, baselines included.
usage: summarize_interrupt.py <results dir>
"""

import json
import sys
from pathlib import Path

TTFT_S, TPOT_S = 0.6, 0.1
WINDOWS = [("all", 0, 105), ("pre 0-25", 0, 25), ("ramp 25-30", 25, 30),
           ("burst 30-45", 30, 45), ("burst 30-80", 30, 80), ("tail 80-105", 80, 105)]


def load(path: Path) -> list[tuple[float, bool]]:
    out = []
    for line in path.open():
        r = json.loads(line)
        ttft, itl, n = r.get("ttft"), r.get("itl") or [], r.get("output_len") or 0
        if r.get("error") or not ttft:
            out.append((r["arrival_s"], False))
            continue
        tpot = sum(itl) / (n - 1) if itl and n > 1 else None
        out.append((r["arrival_s"], ttft <= TTFT_S and (tpot is None or tpot <= TPOT_S)))
    return out


def score(rows, a_s, b_s):
    sel = [g for t, g in rows if a_s <= t < b_s]
    return (sum(sel) / len(sel), len(sel)) if sel else (float("nan"), 0)


def main() -> int:
    out = Path(sys.argv[1])
    runs = {}
    for d in sorted(out.iterdir()):
        f = d / "replay_replay.jsonl"
        if d.is_dir() and f.exists() and (d.name.startswith("b0_") or d.name.startswith("int_")):
            runs[d.name] = load(f)
    interrupts = {}
    for name in runs:
        f = out / name / "interrupt" / "interrupt_summary.json"
        if f.exists():
            interrupts[name] = json.loads(f.read_text())
    print("SLO 600/100 attainment by arrival window (n = requests)")
    print(f"{'run':10s} " + " ".join(f"{w:>16s}" for w, _, _ in WINDOWS))
    for name, rows in runs.items():
        cells = []
        for _, a, b in WINDOWS:
            v, n = score(rows, a * 60, b * 60)
            cells.append(f"{v:8.4f} ({n:5d})")
        print(f"{name:10s} " + " ".join(f"{c:>16s}" for c in cells))
    print("\ninterrupts (replay s; abort_at_s of a natural one has the watchdog's 2 s resolution;"
          " the exact time is the canary_abort event in <run>/events.jsonl)")
    for name, s in interrupts.items():
        print(f"  {name}: interrupt={s.get('interrupt')} outcome={s.get('outcome')} "
              f"requested_at_s={s.get('requested_at_s')} abort_at_s={s.get('abort_at_s')} "
              f"force_action={s.get('force_action')}")
        at = s.get("abort_at_s")
        if at is None:
            continue
        line = []
        for other, rows in runs.items():
            v, n = score(rows, at - 300, at + 600)
            line.append(f"{other}={v:.4f}({n})")
        print(f"    aligned [{at - 300:.0f}, {at + 600:.0f}) s: " + " ".join(line))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
