"""A warm Chamber rollout worker for one upstream EFE (Embodied First Exam) trajectory task.

Runs inside the task's own image, on EFE's own tooling, unchanged (`mw_tool.Session` for
MetaWorld+, `lmx_tool.Session` for LMX), built from the task's frozen instance
(`<tests>/instance.*`, the verifier's own copy). Chamber only adds the `chamber.rollout.wire`
pipe (`serve_worker`), so a `WarmWorldPool` drives it like any other worker::

    python -m chamber.rollout.workers.efe --kind mw|lmx --tests /tests

`chamber.rollout.external_efe` builds this command (in a `docker run -i` of the task's image,
with Chamber's package mounted read-only) for `chamber run -p <efe task> --mode rl`.

* `mw`: a warm reset is `Session.reset()`, EFE's own bit-exact return to the frozen start
  (what `replay()` does).
* `lmx`: EFE allows ONE simulator per process (LMX scenes do not rebuild bit-exactly
  twice in one process). The worker builds the Session once and forks a child per episode (a
  fork server): every episode starts from a byte-identical copy of the freshly built process,
  which is what `replay_fresh()` (a new process) gives the grader. Rendering is OSMesa
  (llvmpipe); `LP_NUM_THREADS=0` keeps it single-threaded so it survives the fork.

Observations: one RGB frame per camera, `proprio` (the tool's own `proprio()`), `state`
(end-effector, joints, the MuJoCo integration state vector and its sha256: the tool's own
`state_sha`). Step info carries `success` and `state_sha`; `verify()` is the tool's own
success check on the current state (what the EFE grader reads after its replay).

Runs on the image's Python (3.10 / 3.11) with numpy and the EFE tooling only (plus Chamber's
stdlib-only wire module); the EFE tooling is imported only when a world is built.
"""

import argparse
import contextlib
import ctypes
import os
import pickle
import signal
import socket
import struct
import sys
import time
from pathlib import Path

from chamber.rollout.wire import serve_worker

BOOT = time.monotonic()
KINDS = ("mw", "lmx")

MW_CAMERAS = ("front", "topview")
LMX_CAMERAS = ("agentview", "wrist")


def _instance(tests: Path, kind: str, seed: int) -> Path:
    name = "instance.npz" if kind == "mw" else "instance.json"
    seeded = tests / "seeds" / str(seed) / name
    return seeded if seed and seeded.is_file() else tests / name


class MwWorld:
    """MetaWorld+ through `mw_tool.Session` (warm reset: `Session.reset()`)."""

    def __init__(self, args: argparse.Namespace) -> None:
        import mw_tool

        self.t = mw_tool
        self.tests = Path(args.tests)
        self.cameras = tuple(args.cameras.split(",")) if args.cameras else MW_CAMERAS
        self.size = (args.width or 320, args.height or 240)
        self.render_every_step = args.render_steps
        self.sessions: dict[int, object] = {}
        self.s = self._session(0)
        self.prev = 0.0

    def _session(self, seed: int):
        path = _instance(self.tests, "mw", seed)
        if path not in self.sessions:
            self.sessions[path] = self.t.Session(path)
        return self.sessions[path]

    def _state(self) -> dict:
        s, t = self.s, self.t
        integ = t.integration(s.env)
        return {
            "eef_pos": s.env.tcp_center.copy(),
            "mocap_pos": s.env.data.mocap_pos[0].copy(),
            "qpos": s.env.data.qpos.copy(),
            "qvel": s.env.data.qvel.copy(),
            "integration": integ,
            "state_sha": s.state_sha(),
            "success": bool(s.info["success"]),
            "control_steps": len(s.actions),
        }

    def _obs(self, render: bool = True) -> dict:
        obs = {c: self.s.render(c, self.size) for c in self.cameras} if render else {}
        obs["proprio"] = self.s.proprio()
        obs["state"] = self._state()
        obs["step"] = len(self.s.actions)
        obs["done"] = len(self.s.actions) >= self.t.MAX_STEPS
        return obs

    def reset(self, seed, options):
        self.s = self._session(int(seed))
        r = self.s.reset()
        self.prev = float(r["reward"])
        obs = self._obs()
        obs.update(
            instruction=self.s.inst["text"],
            action_dim=self.t.N,
            action_low=-1.0,
            action_high=1.0,
            action_names=list(self.t.ACTION_NAMES),
            instance_sha=str(self.s.instance_sha),
        )
        return obs

    def _one(self, action) -> dict:
        r = self.s.step(action)
        return r

    def step(self, action):
        return self.step_chunk([action])

    def step_chunk(self, actions):
        n = 0
        r = None
        for a in actions:
            if len(self.s.actions) >= self.t.MAX_STEPS:
                break
            r = self._one(a)
            n += 1
        if r is None:
            raise ValueError("no action executed (episode at its step limit)")
        reward = float(r["reward"]) - self.prev
        self.prev = float(r["reward"])
        obs = self._obs()
        info = {
            "success": bool(r["success"]),
            "state_sha": obs["state"]["state_sha"],
            "control_steps": len(self.s.actions),
            "eef_pos": obs["state"]["eef_pos"].tolist(),
        }
        return {"observation": obs, "reward": reward, "done": obs["done"], "steps": n, "info": info}

    def verify(self):
        ok = bool(self.s.info["success"])
        return {
            "reward": float(ok),
            "success": ok,
            "breakdown": {
                "final_reward": float(self.s.reward),
                "control_steps": len(self.s.actions),
            },
        }

    def close(self):
        for s in self.sessions.values():
            with contextlib.suppress(Exception):
                s.close()


# --------------------------------------------------------------------------- LMX

_LEN = struct.Struct(">Q")


def _send(sock: socket.socket, obj) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(_LEN.pack(len(data)) + data)


def _recv(sock: socket.socket):
    head = _recvn(sock, _LEN.size)
    if head is None:
        return None
    body = _recvn(sock, _LEN.unpack(head)[0])
    return pickle.loads(body)


def _recvn(sock: socket.socket, n: int):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(n - len(buf), 1 << 20))
        if not chunk:
            return None
        buf += chunk
    return bytes(buf)


class LmxEpisode:
    """The per-episode side of the LMX worker (the forked child, on the built Session)."""

    def __init__(self, lmx_tool, session, cameras, size: int) -> None:
        import mujoco
        import numpy as np

        self.t, self.s, self.cameras, self.size = lmx_tool, session, cameras, size
        self.mj, self.np = mujoco, np
        self.prev_success = False

    def _integration(self):
        m, d = self.s.sim.model._model, self.s.sim.data._data
        a = self.np.empty(self.mj.mj_stateSize(m, self.mj.mjtState.mjSTATE_INTEGRATION))
        self.mj.mj_getState(m, d, a, self.mj.mjtState.mjSTATE_INTEGRATION)
        return a

    def obs(self, render: bool = True) -> dict:
        s = self.s
        st_eef = s.eef()
        robot = s.env.robots[0]
        obs = {c: s.render(c, self.size) for c in self.cameras} if render else {}
        obs["proprio"] = s.proprio()
        obs["state"] = {
            "eef_pos": st_eef["pos"],
            "eef_quat_wxyz": st_eef["quat_wxyz"],
            "qpos": s.sim.data.qpos.copy(),
            "joint_pos": s.sim.data.qpos[robot._ref_joint_pos_indexes].copy(),
            "gripper_qpos": s.sim.data.qpos[robot._ref_gripper_joint_pos_indexes].copy(),
            "integration": self._integration(),
            "state_sha": s.state_sha(),
            "success": bool(s.success),
            "event_fired": s.trigger_step is not None,
            "control_steps": len(s.actions),
        }
        obs["step"] = len(s.actions)
        obs["done"] = bool(s.done) or len(s.actions) >= s.max_steps
        return obs

    def reset_obs(self) -> dict:
        obs = self.obs()
        obs.update(
            instruction=self.s.instruction,
            action_dim=self.t.N,
            action_low=-1.0,
            action_high=1.0,
            action_names=list(self.t.ACTION_NAMES),
            instance_sha=str(self.s.inst.get("instance_sha")),
            initial_state_sha=self.s.initial_state_sha,
        )
        return obs

    def step_chunk(self, actions) -> dict:
        n = 0
        for a in actions:
            if self.s.done or len(self.s.actions) >= self.s.max_steps:
                break
            self.s.step(a)
            n += 1
        if n == 0:
            raise ValueError("no action executed (the episode is over)")
        obs = self.obs()
        reward = float(self.s.success) - float(self.prev_success)
        self.prev_success = bool(self.s.success)
        info = {
            "success": bool(self.s.success),
            "state_sha": obs["state"]["state_sha"],
            "control_steps": len(self.s.actions),
            "event_fired": obs["state"]["event_fired"],
            "eef_pos": obs["state"]["eef_pos"].tolist(),
        }
        return {"observation": obs, "reward": reward, "done": obs["done"], "steps": n, "info": info}

    def verify(self) -> dict:
        ok = bool(self.s.success)
        return {
            "reward": float(ok),
            "success": ok,
            "breakdown": {
                "control_steps": len(self.s.actions),
                "event_fired": float(self.s.trigger_step is not None),
            },
        }


def _die_with_parent() -> None:
    with contextlib.suppress(Exception):
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG


class LmxWorld:
    """LMX through `lmx_tool.Session`, built once; a forked child per episode."""

    def __init__(self, args: argparse.Namespace) -> None:
        import lmx_tool

        self.t = lmx_tool
        self.cameras = tuple(args.cameras.split(",")) if args.cameras else LMX_CAMERAS
        self.size = args.width or 256
        path = _instance(Path(args.tests), "lmx", 0)
        t0 = time.monotonic()
        # Raises RebuildMismatch if this host cannot rebuild the frozen start.
        self.s = lmx_tool.Session(path)
        self.build_sec = time.monotonic() - t0
        self.child: tuple[int, socket.socket] | None = None

    def _kill_child(self) -> None:
        if self.child is None:
            return
        pid, sock = self.child
        self.child = None
        with contextlib.suppress(Exception):
            _send(sock, ("exit", None))
        with contextlib.suppress(Exception):
            sock.close()
        with contextlib.suppress(Exception):
            os.kill(pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            os.waitpid(pid, 0)

    def _call(self, op: str, arg=None):
        if self.child is None:
            raise RuntimeError("no episode: reset() first")
        _, sock = self.child
        _send(sock, (op, arg))
        reply = _recv(sock)
        if reply is None:
            self._kill_child()
            raise RuntimeError("the episode process died")
        ok, value = reply
        if not ok:
            raise RuntimeError(value)
        return value

    def reset(self, seed, options):
        if int(seed) not in (0, int(self.s.case.get("policy_seed", 0))):
            raise ValueError("this worker serves the task's default frozen instance only (seed 0)")
        self._kill_child()
        parent, child = socket.socketpair()
        pid = os.fork()
        if pid == 0:  # the episode process: never touches the frame pipe (stdout) or stdin
            parent.close()
            _die_with_parent()
            code = 0
            try:
                ep = LmxEpisode(self.t, self.s, self.cameras, self.size)
                while True:
                    msg = _recv(child)
                    if msg is None or msg[0] == "exit":
                        break
                    op, arg = msg
                    try:
                        if op == "reset":
                            out = ep.reset_obs()
                        elif op == "step_chunk":
                            out = ep.step_chunk(arg)
                        elif op == "verify":
                            out = ep.verify()
                        else:
                            raise ValueError(f"unknown op {op!r}")
                        _send(child, (True, out))
                    except Exception as exc:  # noqa: BLE001 - reported to the parent
                        _send(child, (False, f"{type(exc).__name__}: {exc}"))
            except BaseException:  # noqa: BLE001
                code = 1
            finally:
                os._exit(code)
        child.close()
        self.child = (pid, parent)
        obs = self._call("reset")
        obs["build_sec"] = self.build_sec
        return obs

    def step(self, action):
        return self._call("step_chunk", [action])

    def step_chunk(self, actions):
        return self._call("step_chunk", list(actions))

    def verify(self):
        return self._call("verify")

    def close(self):
        self._kill_child()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--kind", choices=KINDS, required=True)
    ap.add_argument(
        "--tests", default="/tests", help="the task's tests/ dir (frozen instance + seeds)"
    )
    ap.add_argument("--cameras", default="")
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--render-steps", action="store_true")
    args = ap.parse_args(argv)
    world = MwWorld if args.kind == "mw" else LmxWorld
    caps = {
        "warm_reset": True,
        "step_chunk": True,
        "max_chunk": 1000,
        "vram_gb": 0.0,
        "efe_kind": args.kind,
    }
    return serve_worker(lambda: world(args), capabilities=caps, boot_started=BOOT)


__all__ = ["KINDS", "LmxWorld", "MwWorld", "main"]


if __name__ == "__main__":
    sys.exit(main())
