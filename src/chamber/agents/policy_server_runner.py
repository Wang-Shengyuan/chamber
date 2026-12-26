"""Chamber's built-in managed policy server (Mode 2, `chamber run --policy-model ...`).

    python -m chamber.agents.policy_server_runner --model replay:demo.json
    python /path/to/policy_server_runner.py --model torch:my_pkg.policy:make_policy

`ManagedPolicyHost` (`chamber.agents.policy_host`) starts this once per job on
the host (never inside a trial sandbox) with `CHAMBER_POLICY_HOST` /
`CHAMBER_POLICY_PORT` / `CHAMBER_POLICY_TOKEN` and `CUDA_VISIBLE_DEVICES`
restricted to the job's policy GPU lease. It speaks the `chamber.policy/1`
HTTP protocol of `HttpPolicyClient`:

* `GET /health` (no auth): `{"status": "ok", "backend": ..., "n_act": ...}`.
* `POST /act` (`Authorization: Bearer $CHAMBER_POLICY_TOKEN`): a
  `chamber.policy/1` infer body -> `{"actions": [[...], ...], "metadata": {...}}`.
* `POST /reset` (bearer): optional episode-reset hook, forwarded to the backend.

A missing or wrong token gets `401`. The file is stdlib-only (no Chamber or
third-party import at module level) so `--policy-python` can point at a
dedicated venv that only has the policy's own dependencies; the host then runs
it by file path instead of `-m`.

Backends (`--model <scheme>:<target>`):

* `replay:<file.json>`: deterministic action-chunk replay. The file is a demo
  (`{"actions": [[...], ...]}`) or a manifest
  `{"episodes": {"<instruction>": "<demo path>" | [[...], ...]}}` so one server
  can replay several tasks of a job; the request's `step` picks the chunk.
* `torch:<module:callable>` or `torch:</path/file.py:callable>`: calls the
  factory as `factory(device=..., **model_kwargs)` on the leased GPU. The
  returned object needs `act(body) -> {"actions": ...} | [[...]]` (or is
  callable) and may define `reset(body)` and `info() -> dict`.
* `hf:<repo_id>`: HuggingFace / LeRobot adapter (needs `lerobot` and
  `huggingface_hub` in the policy python). Honors `HF_HOME` and offline mode
  (`HF_HUB_OFFLINE=1` -> `local_files_only`).
"""

import argparse
import hmac
import importlib
import importlib.util
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

PROTOCOL_ID = "chamber.policy/1"
READY_MARK = "CHAMBER_POLICY_READY"


class BackendError(RuntimeError):
    """A model spec that cannot be loaded (bad scheme, missing deps, bad file)."""


class RequestError(ValueError):
    """A request the backend cannot serve (HTTP 422)."""


# --------------------------------------------------------------------------- backends


class ReplayBackend:
    name = "replay"

    def __init__(self, target: str, chunk: int = 10, **_: Any) -> None:
        path = Path(target).expanduser()
        if not path.is_file():
            raise BackendError(f"replay file not found: {path}")
        data = json.loads(path.read_text())
        self.chunk = int(chunk)
        if self.chunk < 1:
            raise BackendError("replay chunk must be >= 1")
        self.episodes: dict[str, list[list[float]]] = {}
        if isinstance(data, dict) and "episodes" in data:
            for instruction, entry in dict(data["episodes"]).items():
                if isinstance(entry, str):
                    demo = (path.parent / entry).expanduser()
                    entry = json.loads(demo.read_text())["actions"]
                self.episodes[str(instruction)] = [list(map(float, a)) for a in entry]
        elif isinstance(data, dict) and "actions" in data:
            self.episodes["*"] = [list(map(float, a)) for a in data["actions"]]
        else:
            raise BackendError(f"{path}: expected {{'actions': ...}} or {{'episodes': ...}}")
        if not self.episodes:
            raise BackendError(f"{path}: no episodes")

    def _actions(self, instruction: str) -> list[list[float]]:
        if "*" in self.episodes:
            return self.episodes["*"]
        if instruction in self.episodes:
            return self.episodes[instruction]
        norm = instruction.strip().lower()
        hits = [k for k in self.episodes if k.strip().lower() == norm]
        if len(hits) == 1:
            return self.episodes[hits[0]]
        raise RequestError(f"replay has no episode for instruction {instruction!r}")

    def act(self, body: dict[str, Any]) -> dict[str, Any]:
        actions = self._actions(str(body.get("instruction") or ""))
        step = int(body.get("step") or 0)
        return {
            "actions": actions[step : step + self.chunk],
            "metadata": {"backend": "replay", "step": step},
        }

    def reset(self, body: dict[str, Any]) -> None:
        return None

    def info(self) -> dict[str, Any]:
        return {"episodes": len(self.episodes), "chunk": self.chunk}


def _load_callable(target: str) -> Any:
    module_part, sep, attr = target.rpartition(":")
    if not sep or not module_part or not attr:
        raise BackendError(
            f"expected <module:callable> or </path/file.py:callable>, got {target!r}"
        )
    if module_part.endswith(".py"):
        path = Path(module_part).expanduser().resolve()
        if not path.is_file():
            raise BackendError(f"policy file not found: {path}")
        spec = importlib.util.spec_from_file_location(f"chamber_policy_{path.stem}", path)
        if spec is None or spec.loader is None:
            raise BackendError(f"cannot import {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    else:
        try:
            module = importlib.import_module(module_part)
        except ImportError as exc:
            raise BackendError(f"cannot import {module_part!r}: {exc}") from exc
    try:
        return getattr(module, attr)
    except AttributeError as exc:
        raise BackendError(f"{module_part!r} has no attribute {attr!r}") from exc


def _device() -> str:
    return "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1") else "cpu"


class TorchBackend:
    name = "torch"

    def __init__(self, target: str, **kwargs: Any) -> None:
        try:
            import torch
        except ImportError as exc:
            raise BackendError(
                "torch:<module:callable> needs PyTorch in the policy python; pass "
                "--policy-python /path/to/venv/bin/python"
            ) from exc
        self.torch = torch
        device = kwargs.pop("device", None) or _device()
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise BackendError(
                f"CUDA requested but torch {torch.__version__} sees no GPU "
                f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r})"
            )
        self.device = device
        factory = _load_callable(target)
        self.policy = factory(device=device, **kwargs)
        if not (hasattr(self.policy, "act") or callable(self.policy)):
            raise BackendError(f"{target}: the factory must return an object with act(body)")

    def act(self, body: dict[str, Any]) -> dict[str, Any]:
        fn = getattr(self.policy, "act", None) or self.policy
        with self.torch.inference_mode():
            out = fn(body)
        if isinstance(out, dict):
            return out
        if hasattr(out, "tolist"):
            out = out.tolist()
        return {"actions": out}

    def reset(self, body: dict[str, Any]) -> None:
        hook = getattr(self.policy, "reset", None)
        if callable(hook):
            hook(body)

    def info(self) -> dict[str, Any]:
        out: dict[str, Any] = {"device": self.device, "torch": self.torch.__version__}
        if self.device.startswith("cuda"):
            cuda = self.torch.cuda
            out |= {
                "cuda_device": cuda.get_device_name(0),
                "cuda_allocated_mb": round(cuda.memory_allocated(0) / 2**20, 1),
                "cuda_reserved_mb": round(cuda.memory_reserved(0) / 2**20, 1),
            }
        hook = getattr(self.policy, "info", None)
        if callable(hook):
            out["policy"] = hook()
        return out


class HFBackend:
    """HuggingFace / LeRobot pretrained policy (`hf:<repo_id>`)."""

    name = "hf"

    def __init__(self, target: str, **kwargs: Any) -> None:
        missing = [m for m in ("torch", "huggingface_hub", "lerobot") if not _importable(m)]
        if missing:
            raise BackendError(
                f"hf:{target} needs {', '.join(missing)} in the policy python "
                f"({sys.executable}). Install them in a dedicated venv and pass "
                "--policy-python, or wrap the model in torch:<module:callable>."
            )
        import torch
        from huggingface_hub import hf_hub_download

        offline = os.environ.get("HF_HUB_OFFLINE", "") in ("1", "true", "TRUE")
        try:
            cfg_path = hf_hub_download(target, "config.json", local_files_only=offline)
        except Exception as exc:  # noqa: BLE001 - network / cache errors
            raise BackendError(
                f"cannot fetch {target}/config.json (HF_HOME={os.environ.get('HF_HOME')!r}, "
                f"offline={offline}): {exc}"
            ) from exc
        policy_type = json.loads(Path(cfg_path).read_text()).get("type")
        if not policy_type:
            raise BackendError(f"{target}: config.json has no LeRobot policy 'type'")
        get_policy_class = _lerobot_policy_factory()
        self.device = kwargs.pop("device", None) or _device()
        self.torch = torch
        self.policy = get_policy_class(policy_type).from_pretrained(
            target, local_files_only=offline
        )
        self.policy.to(self.device).eval()
        self.repo_id = target
        self.policy_type = policy_type
        self.state_key = kwargs.get("state_key", "observation.state")
        self.image_keys = dict(kwargs.get("image_keys") or {})

    def _batch(self, body: dict[str, Any]) -> dict[str, Any]:
        torch = self.torch
        obs = body.get("observation") or {}
        batch: dict[str, Any] = {"task": [str(body.get("instruction") or "")]}
        state = obs.get("state")
        if state is not None:
            batch[self.state_key] = torch.tensor([state], dtype=torch.float32, device=self.device)
        images = obs.get("images") or {}
        for cam, key in self.image_keys.items():
            if cam in images:
                batch[key] = _png_tensor(torch, images[cam], self.device)
        return batch

    def act(self, body: dict[str, Any]) -> dict[str, Any]:
        with self.torch.inference_mode():
            action = self.policy.select_action(self._batch(body))
        return {"actions": action.reshape(-1, action.shape[-1]).float().cpu().tolist()}

    def reset(self, body: dict[str, Any]) -> None:
        self.policy.reset()

    def info(self) -> dict[str, Any]:
        return {"repo_id": self.repo_id, "type": self.policy_type, "device": self.device}


def _importable(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def _lerobot_policy_factory() -> Any:
    for path in ("lerobot.policies.factory", "lerobot.common.policies.factory"):
        try:
            return importlib.import_module(path).get_policy_class
        except (ImportError, AttributeError):
            continue
    raise BackendError("this lerobot version has no policies.factory.get_policy_class")


def _png_tensor(torch: Any, png_b64: str, device: str) -> Any:  # pragma: no cover - needs PIL
    import base64
    import io

    from PIL import Image

    img = Image.open(io.BytesIO(base64.b64decode(png_b64))).convert("RGB")
    t = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
    t = t.view(img.height, img.width, 3).permute(2, 0, 1).float() / 255.0
    return t.unsqueeze(0).to(device)


BACKENDS = {"replay": ReplayBackend, "torch": TorchBackend, "hf": HFBackend}


def load_backend(spec: str, kwargs: dict[str, Any] | None = None) -> Any:
    scheme, sep, target = spec.partition(":")
    if not sep or scheme not in BACKENDS or not target:
        raise BackendError(
            f"--policy-model must be replay:<file> | torch:<module:callable> | hf:<repo_id>, "
            f"got {spec!r}"
        )
    return BACKENDS[scheme](target, **dict(kwargs or {}))


# --------------------------------------------------------------------------- server


class PolicyHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, host: str, port: int, token: str, backend: Any) -> None:
        if not token:
            raise ValueError("a bearer token is required")
        self.token = token
        self.backend = backend
        self.lock = threading.Lock()
        self.counts = {"act": 0, "reset": 0, "unauthorized": 0, "errors": 0}
        self.started = time.time()
        super().__init__((host, port), _Handler)

    def authorized(self, header: str | None) -> bool:
        expected = f"Bearer {self.token}".encode()
        return hmac.compare_digest((header or "").encode(), expected)

    def health(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "status": "ok",
            "protocol": PROTOCOL_ID,
            "backend": getattr(self.backend, "name", type(self.backend).__name__),
            "pid": os.getpid(),
            "uptime_s": round(time.time() - self.started, 3),
            **{f"n_{k}": v for k, v in self.counts.items()},
        }
        info = getattr(self.backend, "info", None)
        if callable(info):
            try:
                with self.lock:
                    out["info"] = info()
            except Exception as exc:  # noqa: BLE001
                out["info"] = {"error": str(exc)}
        return out


class _Handler(BaseHTTPRequestHandler):
    server: PolicyHTTPServer
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        return None

    def _send(self, status: int, payload: Any) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.split("?", 1)[0] in ("/health", "/healthz"):
            self._send(200, self.server.health())
        else:
            self._send(404, {"error": f"no route {self.path}"})

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        route = self.path.split("?", 1)[0]
        if route not in ("/act", "/reset"):
            self._send(404, {"error": f"no route {self.path}"})
            return
        srv = self.server
        if not srv.authorized(self.headers.get("Authorization")):
            srv.counts["unauthorized"] += 1
            self._send(401, {"error": "missing or invalid bearer token"})
            return
        try:
            body = json.loads(raw or b"{}")
            if not isinstance(body, dict):
                raise RequestError("body must be a JSON object")
            with srv.lock:
                if route == "/reset":
                    srv.backend.reset(body)
                    srv.counts["reset"] += 1
                    reply: Any = {"ok": True}
                else:
                    reply = srv.backend.act(body)
                    srv.counts["act"] += 1
        except (RequestError, json.JSONDecodeError) as exc:
            srv.counts["errors"] += 1
            self._send(422, {"error": str(exc)})
            return
        except Exception as exc:  # noqa: BLE001 - surface model errors to the agent
            srv.counts["errors"] += 1
            self._send(500, {"error": f"{type(exc).__name__}: {exc}"})
            return
        self._send(200, reply)


def _watch_parent(parent_pid: int) -> None:
    """Exit if the Chamber host process dies (no orphaned GPU holder)."""

    def loop() -> None:
        while True:
            time.sleep(1.0)
            try:
                os.kill(parent_pid, 0)
            except ProcessLookupError:
                os._exit(3)
            except PermissionError:
                pass
            if os.getppid() != parent_pid:
                os._exit(3)

    threading.Thread(target=loop, name="parent-watch", daemon=True).start()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--model", required=True, help="replay:<f> | torch:<m:fn> | hf:<repo>")
    parser.add_argument("--model-kwargs", default="{}", help="JSON kwargs for the backend.")
    parser.add_argument("--host", default=os.environ.get("CHAMBER_POLICY_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("CHAMBER_POLICY_PORT", 0)))
    args = parser.parse_args(argv)
    token = os.environ.get("CHAMBER_POLICY_TOKEN", "")
    if not token:
        print("CHAMBER_POLICY_TOKEN is not set", file=sys.stderr)
        return 2
    parent = os.environ.get("CHAMBER_POLICY_PARENT_PID")
    if parent and parent.isdigit():
        _watch_parent(int(parent))
    started = time.perf_counter()
    try:
        backend = load_backend(args.model, json.loads(args.model_kwargs))
    except BackendError as exc:
        print(f"chamber policy server: {exc}", file=sys.stderr)
        return 2
    load_s = time.perf_counter() - started
    server = PolicyHTTPServer(args.host, args.port, token, backend)
    host, port = server.server_address[:2]
    print(
        f"{READY_MARK} backend={backend.name} host={host} port={port} load_s={load_s:.3f}",
        flush=True,
    )
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _on_sigterm(signum: int, frame: Any) -> None:
    raise KeyboardInterrupt


if __name__ == "__main__":
    import signal

    signal.signal(signal.SIGTERM, _on_sigterm)
    sys.exit(main())
