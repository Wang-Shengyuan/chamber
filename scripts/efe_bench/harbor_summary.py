"""Summarize one `harbor run` job dir: wall time, per-phase timings, rewards and the verifier's
replay state_sha.

    python harbor_summary.py <jobs_dir>/<job_name> [--wall-sec S] [--out summary.json]

Reads every `<trial>/result.json` (Harbor's `TrialResult`: environment_setup / agent_setup /
agent_execution /
verifier `TimingInfo`) and the verifier's own files (`verifier/reward.json`,
`verifier/replay-0.json`).
"""

import argparse
import json
import statistics
from datetime import datetime
from pathlib import Path

PHASES = ("environment_setup", "agent_setup", "agent_execution", "verifier")


def _ts(v):
    return datetime.fromisoformat(v.replace("Z", "+00:00")) if v else None


def _dur(t):
    if not isinstance(t, dict):
        return None
    a, b = _ts(t.get("started_at")), _ts(t.get("finished_at"))
    return (b - a).total_seconds() if a and b else None


def _reward(vr):
    r = (vr or {}).get("rewards") or {} if isinstance(vr, dict) else {}
    v = r.get("reward", r.get("success"))
    return float(v) if v is not None else None


def _stats(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {
        "mean": round(statistics.mean(xs), 3),
        "std": round(statistics.pstdev(xs), 3),
        "min": round(min(xs), 3),
        "max": round(max(xs), 3),
    }


def summarize(job: Path, wall_sec: float | None = None) -> dict:
    trials = []
    for rf in sorted(job.glob("*/result.json")):
        r = json.loads(rf.read_text())
        d = rf.parent
        vdir = next((p for p in (d / "verifier", d / "logs" / "verifier") if p.is_dir()), None)
        replay = reward = None
        if vdir is not None:
            for name in ("replay-0.json", "reward.json"):
                hits = list(vdir.rglob(name))
                if hits:
                    data = json.loads(hits[0].read_text())
                    if name == "replay-0.json":
                        replay = data
                    else:
                        reward = data
        vr = r.get("verifier_result") or {}
        exc = r.get("exception_info") or {}
        trials.append(
            {
                "trial": d.name,
                "total_sec": _dur(r),
                **{f"{p}_sec": _dur(r.get(p)) for p in PHASES},
                "reward": _reward(vr),
                "exception": (exc.get("exception_type") if isinstance(exc, dict) else None),
                "exception_msg": (str(exc.get("exception_message", ""))[:300] if exc else None),
                "verifier_success": (reward or {}).get("success"),
                "state_sha": (replay or {}).get("state_sha"),
            }
        )
    starts = [
        _ts(json.loads((job / t["trial"] / "result.json").read_text()).get("started_at"))
        for t in trials
    ]
    ends = [
        _ts(json.loads((job / t["trial"] / "result.json").read_text()).get("finished_at"))
        for t in trials
    ]
    starts, ends = [s for s in starts if s], [e for e in ends if e]
    span = (max(ends) - min(starts)).total_seconds() if starts and ends else None
    ok = [t for t in trials if t["reward"] is not None and not t["exception"]]
    return {
        "job": job.name,
        "n_trials": len(trials),
        "n_with_reward": len(ok),
        "n_exceptions": sum(1 for t in trials if t["exception"]),
        "exceptions": sorted(
            {f"{t['exception']}: {t['exception_msg']}" for t in trials if t["exception"]}
        )[:4],
        "success_rate": round(
            sum(1 for t in ok if (t["reward"] or 0) > 0) / max(1, len(trials)), 3
        ),
        "wall_sec_cli": wall_sec,
        "wall_sec_trials_span": round(span, 3) if span else None,
        "trial_total_sec": _stats(t["total_sec"] for t in trials),
        **{f"{p}_sec": _stats(t[f"{p}_sec"] for t in trials) for p in PHASES},
        "state_shas": sorted({t["state_sha"] for t in trials if t["state_sha"]}),
        "trials": trials,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("job", type=Path)
    ap.add_argument("--wall-sec", type=float)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    s = summarize(a.job, a.wall_sec)
    text = json.dumps(s, indent=2)
    if a.out:
        a.out.write_text(text + "\n")
    print(json.dumps({k: v for k, v in s.items() if k != "trials"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
