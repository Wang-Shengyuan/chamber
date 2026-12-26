"""summary.json of the same-harness (mini-swe-agent==2.4.6) head-to-head, from a results dir.

    python same_harness_summary.py <results> --out reports/blsc_same_harness_mini_swe/summary.json

Inputs (written on the VM by same_harness_queue.sh): `<label>.wall`, `marks.jsonl` (run
start/end), `calls.jsonl` (llm_timing_proxy.py: one line per model call), `harbor_<label>.json`
(harbor_summary.py) and the Chamber job dirs under `chamber_jobs/<label>/`.

"LLM time" is what the proxy measured on the VM for every model HTTP call of a run (both sides
call through it): `llm_busy_sec` is the union of the call intervals (wall time with at least one
call in flight), `llm_call_sec_sum` the sum of call latencies. "Infra overhead per episode" is
(sum over episodes of episode time - LLM call seconds) / episodes.
"""

import argparse
import json
import statistics
from datetime import datetime
from pathlib import Path

PHASES = ("environment_setup", "agent_setup", "agent_execution", "verifier")


def _union(intervals):
    total, end = 0.0, None
    for a, b in sorted(intervals):
        if end is None or a > end:
            total += b - a
            end = b
        elif b > end:
            total += b - end
            end = b
    return total


def _stats(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {
        "mean": round(statistics.mean(xs), 3),
        "std": round(statistics.pstdev(xs), 3),
        "min": round(min(xs), 3),
        "max": round(max(xs), 3),
        "n": len(xs),
    }


def _ts(v):
    if not v:
        return None
    return datetime.fromisoformat(str(v).replace("Z", "+00:00")).timestamp()


def llm_calls(res: Path, label: str):
    marks = [json.loads(x) for x in (res / "marks.jsonl").read_text().splitlines() if x.strip()]
    t0 = max(m["t0"] for m in marks if m["label"] == label and "t0" in m)
    t1 = max(m["t1"] for m in marks if m["label"] == label and "t1" in m)
    calls = []
    for line in (res / "calls.jsonl").read_text().splitlines():
        c = json.loads(line)
        if c["path"].endswith("/chat/completions") and t0 <= c["t0"] <= t1:
            calls.append(c)
    secs = [c["sec"] for c in calls]
    return {
        "calls": len(calls),
        "http_errors": sum(1 for c in calls if c["status"] != 200),
        "llm_call_sec_sum": round(sum(secs), 3),
        "llm_busy_sec": round(_union([(c["t0"], c["t1"]) for c in calls]), 3),
        "latency_sec": _stats(secs),
        "window": [t0, t1],
    }, calls


def wall(res: Path, label: str):
    return json.loads((res / f"{label}.wall").read_text())


def harbor_run(res: Path, label: str):
    w = wall(res, label)
    h = json.loads((res / f"harbor_{label}.json").read_text())
    llm, calls = llm_calls(res, label)
    trials = h["trials"]
    n = len(trials)
    ep = [t["total_sec"] for t in trials]
    teardown = [
        t["total_sec"] - sum(t[f"{p}_sec"] or 0 for p in PHASES)
        for t in trials
        if t["total_sec"] is not None
    ]
    # LLM seconds per trial: the calls inside each trial's agent_execution window.
    job = res / "jobs" / label
    per_trial_llm = []
    for t in trials:
        r = json.loads((job / t["trial"] / "result.json").read_text())
        ae = r.get("agent_execution") or {}
        a, b = _ts(ae.get("started_at")), _ts(ae.get("finished_at"))
        if a is None or b is None:
            per_trial_llm.append(0.0)
            continue
        per_trial_llm.append(sum(c["sec"] for c in calls if a - 0.5 <= c["t0"] <= b + 0.5))
    agent_exec = [t["agent_execution_sec"] for t in trials]
    agent_non_llm = [
        (x or 0) - y for x, y in zip(agent_exec, per_trial_llm, strict=True) if x is not None
    ]
    sum_ep = sum(x for x in ep if x is not None)
    return {
        "label": label,
        "side": "EFE + Harbor",
        "episodes": n,
        "completed_with_reward": h["n_with_reward"],
        "exceptions": h["exceptions"],
        "success_rate": h["success_rate"],
        "wall_sec": w["wall_sec"],
        "exit_code": w["exit_code"],
        "s_per_episode_wall": round(w["wall_sec"] / max(1, n), 3),
        "episodes_per_min": round(60 * n / w["wall_sec"], 3) if w["wall_sec"] else None,
        "episode_latency_sec": _stats(ep),
        "phases_sec": {
            "environment_setup (compose build/up, container start)": h["environment_setup_sec"],
            "agent_setup (apt + uv + mini-swe-agent install in container)": h["agent_setup_sec"],
            "agent_execution (mini-swe-agent run)": h["agent_execution_sec"],
            "agent_execution_llm_calls": _stats(per_trial_llm),
            "agent_execution_non_llm": _stats(agent_non_llm),
            "verifier (separate verifier container)": h["verifier_sec"],
            "teardown_and_collect (trial total - phases)": _stats(teardown),
        },
        "llm": llm,
        "infra_overhead_sec_per_episode": round((sum_ep - sum(per_trial_llm)) / max(1, n), 3),
        "llm_sec_per_episode": round(sum(per_trial_llm) / max(1, n), 3),
        "vram_mib": w.get("vram_mib"),
    }


def _chamber_payload(res: Path, label: str):
    root = res / "chamber_jobs" / label
    for name in ("rollout_summary.json", "summary.json", "stats.json", "result.json"):
        for p in sorted(root.rglob(name)):
            d = json.loads(p.read_text())
            if "world" in d or "pool" in d or "episodes_detail" in d:
                return d.get("world", d), p
    raise FileNotFoundError(f"no Chamber rollout summary under {root}")


def chamber_run(res: Path, label: str, workers: int):
    w = wall(res, label)
    d, path = _chamber_payload(res, label)
    llm, calls = llm_calls(res, label)
    eps = d.get("episodes_detail") or []
    n = d.get("episodes", len(eps))
    pol = [e["policy_sec"] for e in eps]
    reset = [e["reset_sec"] for e in eps]
    ver = [e["verify_sec"] for e in eps]
    sim = [(e.get("breakdown") or {}).get("sim_step_sec") for e in eps]
    root = res / "chamber_jobs" / label
    traj = sorted((root).rglob("*.atif.json"))
    # Waves: the first `workers` episodes ran on freshly booted workers, the rest on reused ones.
    ep_total = [r + p + v + (s or 0) for r, p, v, s in zip(reset, pol, ver, sim, strict=True)]
    pool = d.get("pool") or {}
    harness = d.get("harness") or {}
    left = res / f"{label}.leftover_tmp"
    leftover = left.read_text().strip() if left.exists() else None
    llm_sum = llm["llm_call_sec_sum"]
    return {
        "label": label,
        "side": "EFE + Chamber",
        "episodes": n,
        "workers": workers,
        "failed": d.get("failed"),
        "harness_failures": len(d.get("failed") or []),
        "success_rate": d.get("success_rate"),
        "wall_sec": w["wall_sec"],
        "wall_sec_rollout_inside_job": d.get("wall_sec"),
        "exit_code": w["exit_code"],
        "s_per_episode_wall": round(w["wall_sec"] / max(1, n), 3),
        "episodes_per_min": round(60 * n / w["wall_sec"], 3) if w["wall_sec"] else None,
        "episode_latency_sec": _stats(ep_total),
        "phases_sec": {
            "harness_install_once (uv venv + mini-swe-agent==2.4.6)": harness.get("install_sec"),
            "harness_source": harness.get("source"),
            "pool_boot / pool summary": pool,
            "reset (warm Session.reset)": _stats(reset),
            "agent (mini-swe-agent process incl. LLM, minus sim steps)": _stats(pol),
            "sim_step": _stats(sim),
            "verify (in-worker grader)": _stats(ver),
        },
        "pool": {
            k: pool.get(k)
            for k in ("boots", "reuses", "restarts", "boot_sec_total", "teardowns", "size")
            if k in pool
        },
        "llm": llm,
        "infra_overhead_sec_per_episode": round((sum(ep_total) - llm_sum) / max(1, n), 3),
        "llm_sec_per_episode": round(llm_sum / max(1, n), 3),
        "turns": _stats([e.get("turns") for e in eps]),
        "stop_reasons": sorted({str(e.get("stop_reason")) for e in eps}),
        "atif_files": len(traj),
        "leftover_tmp_dirs": leftover,
        "summary_path": str(path.relative_to(res)),
        "vram_mib": w.get("vram_mib"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = a.results
    out = {"runs": {}}
    for label in ("h_check_unmodified_allowlist", "h_warmup", "h_k4_n1", "h_k8_n4"):
        if (res / f"harbor_{label}.json").exists():
            try:
                out["runs"][label] = harbor_run(res, label)
            except Exception as exc:  # noqa: BLE001
                out["runs"][label] = {"error": f"{type(exc).__name__}: {exc}"}
    for label, wk in (("c_k8_w4", 4), ("c_k16_w8", 8)):
        if (res / f"{label}.wall").exists():
            try:
                out["runs"][label] = chamber_run(res, label, wk)
            except Exception as exc:  # noqa: BLE001
                out["runs"][label] = {"error": f"{type(exc).__name__}: {exc}"}
    for extra in ("sanity.json", "atif_validation.json", "env.json"):
        if (res / extra).exists():
            out[extra.removesuffix(".json")] = json.loads((res / extra).read_text())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: {
                    kk: v.get(kk)
                    for kk in (
                        "wall_sec",
                        "episodes",
                        "llm_sec_per_episode",
                        "infra_overhead_sec_per_episode",
                    )
                }
                for k, v in out["runs"].items()
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
