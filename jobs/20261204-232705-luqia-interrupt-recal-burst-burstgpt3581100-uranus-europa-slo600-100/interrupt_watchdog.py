#!/usr/bin/env python3
"""Interrupt experiment driver: request one full calibration during a replay, then make
sure it is interrupted (by the system under load, or by force at a deadline).

Timeline (replay seconds, from bench_production's ": replaying " console line):
  1. at --request-at-s, once the cold-start windows are older than the locator cache,
     POST /canatune/canary {"action": "full"}; a refusal (mode not energy, min_interval,
     recent rejections, ...) is retried every --poll-s until --request-until-s.
  2. while the experiment runs, watch /canatune/state:
       * it ends with outcome "aborted" and we sent no abort -> natural interrupt
         (the controller entered full effort under production pressure);
       * it ends otherwise (published / failed) -> no interrupt, logged as such;
       * it is still running (or draining) at --deadline-s and production is not in
         full effort (which aborts it already) -> forced interrupt with
         POST {"action": "full_effort"} (--force-action, default): the controller enters
         full effort exactly as under production pressure (every group at MAX, baseline
         routing, experiment aborted, Canary reclaimed after the drain check; CanaTune
         branch interrupt-api). A build without that action refuses it; the watchdog
         then falls back to {"action": "abort"}, which only cancels the experiment and
         returns the Canary at its tier (summary field "force_action" says which).
  3. never requests another calibration after an interrupt (unlike force_recal.py).

Every step is one JSON line in <out>/interrupt_watchdog.jsonl; the result is
<out>/interrupt_summary.json. Exit 0 on an interrupt (natural or forced), 1 when no
calibration could be started, 2 when the calibration ended without an interrupt.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

Call = Callable[[str, dict | None], dict | None]


def http_call(base: str) -> Call:
    def call(path: str, body: dict | None = None) -> dict | None:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(base + path, data=data,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return json.loads(resp.read())
        except Exception:
            return None
    return call


def _key(entry: dict) -> tuple:
    return (entry.get("kind"), entry.get("reason"), entry.get("outcome"), entry.get("end"))


def run(call: Call, t0: float, args: argparse.Namespace,
        log: Callable[..., None], clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """The watchdog after the replay started at wall time t0 -> summary."""
    rel = lambda: clock() - t0  # noqa: E731
    summary: dict[str, Any] = {"interrupt": "none", "requested_at_s": None,
                               "abort_at_s": None, "outcome": None, "force_action": None}

    def wait_until(s: float) -> None:
        while rel() < s:
            sleep(min(args.poll_s, s - rel()))

    # 1. request the calibration
    wait_until(args.request_at_s)
    seen: set[tuple] | None = None
    refusal = None
    while True:
        if rel() > args.request_until_s:
            log("never_started", last_refusal=refusal)
            summary["outcome"] = "never_started"
            summary["last_refusal"] = refusal
            return summary
        state = call("/canatune/state", None) or {}
        tiers = call("/canatune/tiers", None) or {}
        table = tiers.get("table")
        if table is None:
            refusal = "no_table"
            sleep(args.poll_s)
            continue
        age = clock() - float(table.get("published_at", clock()))
        if age < args.cache_ttl_s + 30:
            refusal = f"cache_not_expired(age={age:.0f}s)"
            sleep(args.poll_s)
            continue
        history = (state.get("canary") or {}).get("history") or []
        seen = {_key(h) for h in history}
        reply = call("/canatune/canary", {"action": "full"})
        if reply and reply.get("ok"):
            summary["requested_at_s"] = round(rel(), 1)
            summary["h_before"] = table.get("h")
            log("requested", mode=(state.get("controller") or {}).get("mode"))
            break
        reason = None if reply is None else reply.get("reason")
        if reason != refusal:
            refusal = reason
            log("refused", reason=reason, mode=(state.get("controller") or {}).get("mode"))
        sleep(args.poll_s)

    # 2. watch it; force the abort at the deadline
    assert seen is not None
    forced = False
    phase = None
    while True:
        state = call("/canatune/state", None)
        if state is not None:
            canary = state.get("canary") or {}
            if canary.get("phase") != phase:
                phase = canary.get("phase")
                log("phase", phase=phase, windows=canary.get("windows"),
                    mode=(state.get("controller") or {}).get("mode"))
            new = [h for h in canary.get("history") or []
                   if h.get("reason") == "api" and _key(h) not in seen]
            busy = canary.get("running") or canary.get("pending") is not None
            if new and not busy:
                outcome = new[-1].get("outcome")
                summary["outcome"] = outcome
                if outcome == "aborted":
                    summary["interrupt"] = "forced" if forced else "natural"
                    if not forced:
                        summary["abort_at_s"] = round(rel(), 1)  # +poll_s resolution
                    log("interrupted", how=summary["interrupt"],
                        mode=(state.get("controller") or {}).get("mode"))
                else:
                    log("ended_without_interrupt", outcome=outcome, error=new[-1].get("error"))
                return summary
            if forced and not busy and not new:
                # aborted while still draining: the scheduler records no history entry
                summary["outcome"] = "aborted_before_start"
                summary["interrupt"] = "forced"
                log("interrupted", how="forced", note="aborted while draining")
                return summary
        mode = None if state is None else (state.get("controller") or {}).get("mode")
        if not forced and rel() >= args.deadline_s and mode == "full_effort":
            # entering full effort already aborted it (cleanup in progress): a second
            # cancel would interrupt the drain check and leave the Canary EXPLORING
            if not summary.get("deadline_in_full_effort"):
                summary["deadline_in_full_effort"] = True
                log("deadline_in_full_effort")
        elif not forced and rel() >= args.deadline_s:
            action = args.force_action
            reply = call("/canatune/canary", {"action": action})
            if action == "full_effort" and not (reply and reply.get("ok")):
                log("full_effort_refused", reply=reply)  # older build: fall back to abort
                action = "abort"
                reply = call("/canatune/canary", {"action": action})
            forced = True
            summary["force_action"] = action
            summary["abort_at_s"] = round(rel(), 1)
            log("forced_interrupt", action=action, reply=reply, mode=mode)
        if rel() >= args.deadline_s + args.abort_timeout_s and (
                forced or summary.get("deadline_in_full_effort")):
            summary["outcome"] = "abort_timeout"
            summary["interrupt"] = "forced"
            log("abort_timeout")
            return summary
        sleep(args.poll_s)


def wait_replay_start(console: Path, offset: int, sleep=time.sleep) -> float:
    while True:
        try:
            with open(console, "rb") as handle:
                handle.seek(offset)
                if b": replaying " in handle.read():
                    return time.time()
        except OSError:
            pass
        sleep(1.0)


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", required=True, help="proxy URL, e.g. http://127.0.0.1:8000")
    ap.add_argument("--console", type=Path, required=True, help="bench console log")
    ap.add_argument("--console-offset", type=int, default=0, help="bytes to skip")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-ttl-s", type=float, required=True,
                    help="locator.cache_ttl_s of the run (cold-start windows must expire)")
    ap.add_argument("--request-at-s", type=float, default=1200.0)
    ap.add_argument("--request-until-s", type=float, default=1500.0,
                    help="give up starting the calibration after this replay second")
    ap.add_argument("--deadline-s", type=float, default=2100.0,
                    help="force the abort if the calibration still runs at this second")
    ap.add_argument("--force-action", choices=("full_effort", "abort"), default="full_effort",
                    help="full_effort: the natural pressure path; abort: cancel only")
    ap.add_argument("--abort-timeout-s", type=float, default=300.0)
    ap.add_argument("--poll-s", type=float, default=2.0)
    args = ap.parse_args(argv)
    if not args.request_at_s <= args.request_until_s < args.deadline_s:
        ap.error("need request-at-s <= request-until-s < deadline-s")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "interrupt_watchdog.jsonl"
    t0 = wait_replay_start(args.console, args.console_offset)

    def log(event: str, **fields: Any) -> None:
        record = {"t": time.time(), "replay_s": round(time.time() - t0, 1), "event": event,
                  **fields}
        with open(log_path, "a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(f"interrupt_watchdog: {json.dumps(record)[:400]}", flush=True)

    log("replay_started", request_at_s=args.request_at_s, deadline_s=args.deadline_s)
    summary = run(http_call(args.base), t0, args, log)
    (args.out / "interrupt_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if summary["interrupt"] != "none":
        return 0
    return 1 if summary["outcome"] == "never_started" else 2


if __name__ == "__main__":
    raise SystemExit(main())
