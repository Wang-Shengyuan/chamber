"""Grade one DummyWorld episode from the record the world wrote at `finish`.

Runs in the separate verifier. Harbor copies the agent sandbox's
`/logs/artifacts` in, so the record is at `$CHAMBER_ARTIFACTS_DIR/episode_record.json`.
The agent can write that dir, so the record only counts when `episode_record.sig`
is a valid HMAC-SHA256 under the trial's `$CHAMBER_RECORD_SECRET` (which only the
world and this verifier hold). Writes `$CHAMBER_REWARD_PATH`
(`/logs/verifier/reward.json`). Stdlib only.
"""

import json
import os
import sys
from pathlib import Path

try:  # Chamber installed in the verifier (bwrap): use the shared implementation.
    from chamber.runtime.signing import load_verified_record
except ImportError:  # Minimal verifier image: the same check, stdlib only.
    import hashlib
    import hmac

    def _track_violation(record, expected_track, allowed_tools, tracks):
        track, used = record.get("track"), record.get("used_tools")
        used = [str(t) for t in used] if isinstance(used, list) else []
        if expected_track is not None:
            wanted = {expected_track} if isinstance(expected_track, str) else set(expected_track)
            if track not in wanted:
                return f"track {track!r} is not the expected {sorted(wanted)}"
        if allowed_tools is not None and set(used) - set(allowed_tools):
            return f"used tool(s) {sorted(set(used) - set(allowed_tools))} not allowed"
        declared = (tracks or {}).get(track) if isinstance(track, str) else None
        tools = declared.get("tools") if isinstance(declared, dict) else None
        if tools is not None and set(used) - set(tools):
            return f"used tool(s) {sorted(set(used) - set(tools))} not allowed on {track!r}"
        return None

    def load_verified_record(
        artifacts,
        *,
        secret=None,
        require_signature=True,
        expected_track=None,
        allowed_tools=None,
        tracks=None,
    ):
        secret = secret or os.environ.get("CHAMBER_RECORD_SECRET") or None
        path = Path(artifacts) / "episode_record.json"
        if not path.is_file():
            return None, "no episode_record.json: finish() was never called"
        raw = path.read_bytes()
        if require_signature:
            if not secret:
                return None, "no CHAMBER_RECORD_SECRET in the verifier: cannot authenticate"
            sig = Path(artifacts) / "episode_record.sig"
            if not sig.is_file():
                return None, "episode_record.sig missing: unsigned record rejected"
            digest = hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest()
            expected = b"hmac-sha256:" + digest.encode()
            if not hmac.compare_digest(sig.read_bytes().strip(), expected):
                return None, "episode_record.sig mismatch: tampered or signed with another key"
        try:
            record = json.loads(raw)
        except ValueError as exc:
            return None, f"episode_record.json is not valid JSON: {exc}"
        if not isinstance(record, dict):
            return None, "episode_record.json is not a JSON object"
        if tracks is None:
            try:
                tracks = json.loads(os.environ.get("CHAMBER_TRACKS") or "{}")
            except ValueError:
                tracks = {}
        violation = _track_violation(record, expected_track, allowed_tools, tracks)
        if violation is not None:
            return None, f"track violation: {violation}"
        return record, "ok"


ARTIFACTS = Path(os.environ.get("CHAMBER_ARTIFACTS_DIR", "/logs/artifacts"))
REWARD_PATH = Path(os.environ.get("CHAMBER_REWARD_PATH", "/logs/verifier/reward.json"))


def grade(artifacts: Path) -> tuple[dict[str, float], str]:
    record, reason = load_verified_record(artifacts)
    if record is None:
        return {"success": 0.0, "progress": 0.0}, reason
    metrics = record.get("metrics", {})
    if not record.get("finished"):
        return {"success": 0.0, "progress": 0.0}, "episode not finished"
    success = 1.0 if metrics.get("reached_goal") else 0.0
    progress = max(0.0, min(1.0, float(metrics.get("progress", 0.0))))
    note = (
        f"steps={record.get('total_steps')} final={metrics.get('final_position')} "
        f"goal={metrics.get('goal')} frames={len(record.get('frames_saved', []))}"
    )
    return {"success": success, "progress": progress}, note


def main() -> int:
    reward, note = grade(ARTIFACTS)
    REWARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    REWARD_PATH.write_text(json.dumps(reward) + "\n")
    print(f"reward={reward} ({note})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
