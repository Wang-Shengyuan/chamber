#!/usr/bin/env python3
"""Zero-leakage audit of Chamber job directories (`chamber.agents.audit`).

    python scripts/audit_trajectories.py JOB_DIR [JOB_DIR ...] \
        [--secret-env CHAMBER_VLM_API_KEY] [--ledger FILE] [--max-api-calls 120] \
        [--out audit.json]

`--secret-env NAME` reads the secret from the environment and searches every file in
the job dirs for it; the value itself is never printed or written. `--ledger` is the
`$CHAMBER_VLM_REQUEST_LEDGER` file: its line count is the number of HTTP requests
actually sent (probes and retries included). Exits 1 on any leakage finding, on a
trial problem with `--strict`, or when the API-call budget is exceeded.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from chamber.agents.audit import audit_job, summarize
from chamber.agents.backends import RequestLedger


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("job_dirs", nargs="+", type=Path)
    parser.add_argument("--secret-env", action="append", default=[], metavar="NAME")
    parser.add_argument("--ledger", type=Path, default=None)
    parser.add_argument("--max-api-calls", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--strict", action="store_true", help="Fail on trial problems too.")
    args = parser.parse_args(argv)

    secrets = [os.environ.get(name) or "" for name in args.secret_env]
    missing = [n for n, v in zip(args.secret_env, secrets, strict=True) if not v]
    if missing:
        print(f"warning: secret env not set: {missing}", file=sys.stderr)
    jobs = [audit_job(d, secret_values=[s for s in secrets if s]) for d in args.job_dirs]
    summary = summarize(jobs)
    summary["secret_envs_checked"] = [n for n in args.secret_env if n not in missing]
    if args.ledger is not None:
        summary["ledger_requests"] = RequestLedger(args.ledger).count()
    used = summary.get("ledger_requests", summary["total_api_calls"])
    summary["max_api_calls"] = args.max_api_calls
    summary["within_budget"] = args.max_api_calls is None or used <= args.max_api_calls
    report = {"summary": summary, "jobs": jobs}
    text = json.dumps(report, indent=2, default=str)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    for job in jobs:
        for t in job["trials"]:
            print(
                f"{t['task']} | {t['agent']} | {t['model']} | turns={t['turns']} "
                f"api={t['api_calls']} tok={t['prompt_tokens']}/{t['completion_tokens']} "
                f"rewards={t['rewards']} leaks={len(t['leakage_findings'])} "
                f"problems={t['problems']} exc={t['exception']}"
            )
    print(json.dumps(summary, indent=2))
    failed = summary["total_leakage_findings"] > 0 or not summary["within_budget"]
    if args.strict and summary["trials_with_problems"]:
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
