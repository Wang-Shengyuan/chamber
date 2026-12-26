"""Turn a high-level Mind2Act episode into a low-level `mind2act.arx_x5.joint14/1` demo.

`Mind2ActWorldAdapter.finish()` writes `applied_actions.json` next to the signed episode
record: every 14-D joint row the world actually applied, including the rows `move_eef` and
`wait_steps` expanded into. Replaying those rows with `step_chunk` drives the same control
path, so a VLA / policy agent reproduces the episode on the `policy` track.

    python3 scripts/extract_mind2act_demo.py \\
        jobs/m2a-oracle-1/<trial>/artifacts/logs/artifacts \\
        examples/mind2act-pr1/solution/demo_actions.json

The demo is only written when the source record is a finished success (`metrics.success`);
pass `--secret-from-trial <trial dir>` to also check its HMAC signature.
"""

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("artifacts", type=Path, help="trial artifacts dir (episode_record.json)")
    parser.add_argument("out", type=Path, help="demo_actions.json to write")
    parser.add_argument("--secret-from-trial", type=Path, default=None)
    args = parser.parse_args(argv)

    record_path = args.artifacts / "episode_record.json"
    if args.secret_from_trial is not None:
        from chamber.runtime.signing import load_verified_record, read_trial_secret

        record, reason = load_verified_record(
            args.artifacts, secret=read_trial_secret(args.secret_from_trial)
        )
        if record is None:
            print(f"refusing: {reason}", file=sys.stderr)
            return 1
    else:
        record = json.loads(record_path.read_text())
    metrics = record.get("metrics", {})
    if not record.get("finished") or metrics.get("success") != 1.0:
        print(
            f"refusing: source episode is not a success ({metrics.get('success')})", file=sys.stderr
        )
        return 1
    applied = json.loads((args.artifacts / "applied_actions.json").read_text())
    actions = applied["actions"]
    if len(actions) != record["total_steps"]:
        print(f"refusing: {len(actions)} rows != {record['total_steps']} steps", file=sys.stderr)
        return 1
    demo = {
        "task": metrics.get("mind2act_task"),
        "instance": metrics.get("mind2act_instance"),
        "action_space": applied["action_space"],
        "source": "scripts/extract_mind2act_demo.py: the joint rows of the move_eef oracle "
        f"(track {record.get('track')!r}, tools {record.get('used_tools')}, "
        f"{metrics.get('mind2act_final_value'):.4f} ohm for "
        f"{metrics.get('mind2act_target_value')} ohm)",
        "actions": actions,
    }
    args.out.write_text(json.dumps(demo) + "\n")
    print(f"wrote {args.out}: {len(actions)} actions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
