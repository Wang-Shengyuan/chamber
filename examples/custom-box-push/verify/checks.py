"""Grade a box-push episode from the record the world wrote at `finish` (stdlib only).

`success` is 1.0 when the box centre ended within `goal_tol` of the goal, as computed by the
task-local world (`world/world.py`) and recorded in `$CHAMBER_ARTIFACTS_DIR/episode_record.json`.
The record only counts when `episode_record.sig` is a valid HMAC-SHA256 under the trial's
`$CHAMBER_RECORD_SECRET`, which only the world and this verifier hold.
"""

import json
import os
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


def grade(artifacts: Path) -> tuple[float, str]:
    record, reason = load_verified_record(artifacts)
    if record is None:
        return 0.0, reason
    if not record.get("finished"):
        return 0.0, "episode not finished"
    metrics = record.get("metrics", {})
    success = 1.0 if metrics.get("success") == 1.0 else 0.0
    note = (
        f"steps={record.get('total_steps')} box={metrics.get('box_pos')} "
        f"distance={metrics.get('final_distance')}"
    )
    return success, note


if __name__ == "__main__":
    success, note = grade(ARTIFACTS)
    REWARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    REWARD_PATH.write_text(json.dumps({"success": success}) + "\n")
    print(f"success={success} ({note})")
