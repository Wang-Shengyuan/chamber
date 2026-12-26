#!/usr/bin/env python
"""Live `chamber.rollout` benchmarks on 5090b: Chamber vs. naive Harbor/EFE cold start.

Subcommands (run on 5090b, from a synced copy of `src/` and this script):

* `worker --engine {mujoco,isaac}`: a simulator worker process (`serve_worker`). This is
  the only engine-specific code; it runs inside each engine's own Python env.
* `exp1-mujoco`: Track A throughput, one RTX 5090. Naive = `eval` pool of 1 (cold
  subprocess boot per episode, sequential, unbatched policy). Chamber = `rl` pool of N
  warm VRAM-packed MuJoCo workers + one shared batched GPU policy + `step_chunk`.
* `exp1-isaac`: Track B, Isaac Sim 5.1: cold Kit boot per episode vs. one (and two packed)
  warm Kit workers serving `reset(seed)`.
* `exp2-grpo`: live GRPO (group_size 8) on MuJoCo reach with a CNN+MLP action-token
  policy trained on the GPU, hot `reload_weights()` after every update, zero simulator
  restarts; plus a short naive cold-start GRPO run for the wall-clock comparison.
* `report`: charts (`throughput_comparison.png`, `grpo_learning_curve.png`) and
  `summary.md` / `summary.json` from the raw JSON.

Every worker runs in a bubblewrap sandbox that exposes only its leased `/dev/nvidia{gpu}`
(so EGL / Vulkan can never touch another user's GPU) and dies with its parent.
"""

import argparse
import asyncio
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
SRC = HERE.parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

ROOT = Path(os.environ.get("BENCH_ROOT", "/mnt/workspace/chamber/scratch/rollout_bench"))
OUT = Path(os.environ.get("BENCH_OUT", ROOT / "out"))
MUJOCO_PY = "/mnt/workspace/chamber/envs/mujoco/bin/python"
ISAAC_PY = "/root/miniconda3/envs/RoboDojo/bin/python"
KIT_PREWARM = "/mnt/workspace/chamber/cache/isaacsim51-kit"
PRICE_PER_GPU_HOUR = 2.0  # CNY, RTX 5090 on-demand.

IMG = 64
N_PROPRIO = 6
N_BINS = 7
ACT_DIM = 2
PROPRIO_TOKEN0, IMG_TOKEN, N_IMG_TOKENS, ACTION_TOKEN0 = 100, 32000, 16, 1000
TURNS, CHUNK = 10, 4


# =========================================================================== workers


REACH_XML = f"""
<mujoco model="reach2d">
  <option timestep="0.005"/>
  <visual><global offwidth="{IMG}" offheight="{IMG}"/></visual>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
    <geom name="floor" type="plane" size="0.5 0.5 0.01" rgba="0.85 0.85 0.85 1" contype="0"
          conaffinity="0"/>
    <camera name="top" pos="0 0 0.95" xyaxes="1 0 0 0 1 0" fovy="45"/>
    <body name="agent" pos="0 0 0.02">
      <joint name="ax" type="slide" axis="1 0 0"/>
      <joint name="ay" type="slide" axis="0 1 0"/>
      <geom type="sphere" size="0.02" rgba="0.1 0.3 0.9 1" mass="0.1" contype="0" conaffinity="0"/>
    </body>
    <body name="target" mocap="true" pos="0.1 0.1 0.003">
      <geom type="cylinder" size="0.03 0.002" rgba="0.9 0.1 0.1 1" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <actuator>
    <velocity joint="ax" kv="4" ctrlrange="-0.3 0.3"/>
    <velocity joint="ay" kv="4" ctrlrange="-0.3 0.3"/>
  </actuator>
</mujoco>
"""
SUCCESS_DIST = 0.05
FRAME_SKIP = 10


def task_from_seed(seed: int) -> tuple[list[float], list[float]]:
    import random

    rng = random.Random(seed)
    start = [rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12)]
    ang, dist = rng.uniform(0, 2 * math.pi), rng.uniform(0.12, 0.25)
    goal = [start[0] + dist * math.cos(ang), start[1] + dist * math.sin(ang)]
    return start, goal


class MujocoReach:
    """2-D point-mass reach with an overhead 64x64 EGL camera (GPU-rendered)."""

    def __init__(self) -> None:
        import mujoco
        import numpy as np

        self.mj, self.np = mujoco, np
        self.model = mujoco.MjModel.from_xml_string(REACH_XML)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, IMG, IMG)
        self.goal = np.zeros(2)
        self.d0 = 1.0
        self.prev = 1.0

    def _dist(self) -> float:
        return float(self.np.linalg.norm(self.data.qpos[:2] - self.goal))

    def _obs(self) -> dict[str, Any]:
        np = self.np
        self.renderer.update_scene(self.data, camera="top")
        rgb = self.renderer.render()
        pos, vel = self.data.qpos[:2], self.data.qvel[:2]
        proprio = np.concatenate([pos / 0.4, vel / 0.3, (self.goal - pos) / 0.4]).astype(np.float32)
        return {"rgb": rgb, "proprio": np.clip(proprio, -1, 1)}

    def reset(self, seed: int, options: dict[str, Any]) -> dict[str, Any]:
        start, goal = task_from_seed(seed)
        self.mj.mj_resetData(self.model, self.data)
        self.data.qpos[:2] = start
        self.goal = self.np.asarray(goal)
        self.data.mocap_pos[0, :2] = goal
        self.mj.mj_forward(self.model, self.data)
        self.d0 = self.prev = self._dist()
        return self._obs()

    def step(self, action: list[float]) -> dict[str, Any]:
        return self.step_chunk([action])

    def step_chunk(self, actions: list[list[float]]) -> dict[str, Any]:
        for a in actions:
            self.data.ctrl[:2] = [0.3 * max(-1.0, min(1.0, float(x))) for x in a[:2]]
            for _ in range(FRAME_SKIP):
                self.mj.mj_step(self.model, self.data)
        d = self._dist()
        reward, self.prev = (self.prev - d) / self.d0, d
        return {"observation": self._obs(), "reward": reward, "done": False, "steps": len(actions)}

    def verify(self) -> dict[str, Any]:
        d = self._dist()
        progress = 1.0 - d / self.d0
        success = d < SUCCESS_DIST
        return {
            "reward": progress + float(success),
            "success": success,
            "breakdown": {"final_dist": d, "progress": progress, "success": float(success)},
        }

    def close(self) -> None:
        self.renderer.close()


class IsaacPush:
    """Isaac Sim 5.1 headless: drive a dynamic cube to a goal, 64x64 RTX camera frame."""

    def __init__(self, worker_id: str) -> None:
        root = ROOT / "kit" / worker_id
        shutil.rmtree(root, ignore_errors=True)
        if Path(KIT_PREWARM).is_dir():
            shutil.copytree(KIT_PREWARM, root, symlinks=True)
        root.mkdir(parents=True, exist_ok=True)
        for sub in ("optix", "cuda"):
            (root / sub).mkdir(exist_ok=True)
        os.environ.setdefault("OPTIX_CACHE_PATH", str(root / "optix"))
        os.environ.setdefault("CUDA_CACHE_PATH", str(root / "cuda"))
        sys.argv = [
            sys.argv[0],
            "--portable-root",
            str(root),
            "--/app/extensions/registryEnabled=0",
        ]
        from isaacsim import SimulationApp

        self.app = SimulationApp({"headless": True, "width": IMG, "height": IMG})
        import numpy as np
        import omni.replicator.core as rep
        from isaacsim.core.api import World
        from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
        from pxr import Gf, UsdGeom, UsdLux

        self.np, self.rep = np, rep
        self.world = World(stage_units_in_meters=1.0, physics_dt=1 / 60, rendering_dt=1 / 60)
        self.world.scene.add(
            FixedCuboid(
                prim_path="/World/Floor",
                name="floor",
                position=np.array([0, 0, -0.05]),
                scale=np.array([2.0, 2.0, 0.1]),
                color=np.array([0.6, 0.6, 0.62]),
            )
        )
        stage = self.world.stage
        UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(1000.0)
        self.cube = self.world.scene.add(
            DynamicCuboid(
                prim_path="/World/Cube",
                name="cube",
                position=np.array([0, 0, 0.05]),
                scale=np.array([0.08, 0.08, 0.08]),
                color=np.array([1.0, 0.1, 0.1]),
            )
        )
        cam = UsdGeom.Camera.Define(stage, "/World/Cam")
        xf = UsdGeom.Xformable(cam.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 1.6))
        rp = rep.create.render_product("/World/Cam", (IMG, IMG))
        self.annot = rep.AnnotatorRegistry.get_annotator("rgb")
        self.annot.attach([rp])
        self.world.reset()
        for _ in range(3):
            rep.orchestrator.step(rt_subframes=4, pause_timeline=False)
        self.goal = np.zeros(2)
        self.d0 = self.prev = 1.0

    def _pos(self) -> Any:
        return self.np.asarray(self.cube.get_world_pose()[0])[:2]

    def _obs(self) -> dict[str, Any]:
        np = self.np
        self.world.step(render=True)
        rgb = np.asarray(self.annot.get_data())
        rgb = rgb[..., :3].astype(np.uint8) if rgb.ndim == 3 else np.zeros((IMG, IMG, 3), np.uint8)
        pos = self._pos()
        vel = np.asarray(self.cube.get_linear_velocity())[:2]
        proprio = np.concatenate([pos / 0.4, vel / 0.5, (self.goal - pos) / 0.4]).astype(np.float32)
        return {"rgb": np.ascontiguousarray(rgb), "proprio": np.clip(proprio, -1, 1)}

    def reset(self, seed: int, options: dict[str, Any]) -> dict[str, Any]:
        np = self.np
        start, goal = task_from_seed(seed)
        self.cube.set_world_pose(np.array([start[0], start[1], 0.04]), np.array([1.0, 0, 0, 0]))
        self.cube.set_linear_velocity(np.zeros(3))
        self.cube.set_angular_velocity(np.zeros(3))
        self.goal = np.asarray(goal)
        obs = self._obs()
        self.d0 = self.prev = float(np.linalg.norm(self._pos() - self.goal))
        return obs

    def step(self, action: list[float]) -> dict[str, Any]:
        return self.step_chunk([action])

    def step_chunk(self, actions: list[list[float]]) -> dict[str, Any]:
        np = self.np
        for a in actions:
            v = [0.5 * max(-1.0, min(1.0, float(x))) for x in a[:2]]
            for _ in range(2):
                self.cube.set_linear_velocity(np.array([v[0], v[1], 0.0]))
                self.world.step(render=False)
        obs = self._obs()
        d = float(np.linalg.norm(self._pos() - self.goal))
        reward, self.prev = (self.prev - d) / self.d0, d
        return {"observation": obs, "reward": reward, "done": False, "steps": len(actions)}

    def verify(self) -> dict[str, Any]:
        d = float(self.np.linalg.norm(self._pos() - self.goal))
        progress = 1.0 - d / self.d0
        return {
            "reward": progress + float(d < 0.05),
            "success": d < 0.05,
            "breakdown": {"final_dist": d, "progress": progress},
        }

    def close(self) -> None:
        # Isaac's own close() can hang (isaac_spike_report trap 8): exit hard once the
        # pool has its reply; the kernel frees the GPU context.
        sys.stderr.flush()
        os._exit(0)


def worker_main(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    from chamber.rollout.wire import serve_worker

    if args.engine == "mujoco":
        os.environ.setdefault("MUJOCO_GL", "egl")
        caps = {"warm_reset": True, "step_chunk": True, "vram_gb": args.vram_gb}
        return serve_worker(MujocoReach, capabilities=caps, boot_started=t0)
    wid = os.environ.get("CHAMBER_WORKER_ID", f"isaac-{os.getpid()}")
    caps = {"warm_reset": True, "step_chunk": True, "vram_gb": args.vram_gb}
    return serve_worker(lambda: IsaacPush(wid), capabilities=caps, boot_started=t0)


# =========================================================================== driver side


def bwrap(gpu: str = "{gpu}") -> list[str]:
    """Expose one GPU device node (and the control nodes); the rest of the host stays."""
    nodes = ["/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools", "/dev/nvidia-modeset"]
    cmd = ["bwrap", "--unshare-user", "--uid", "0", "--gid", "0", "--bind", "/", "/"]
    cmd += ["--dev", "/dev", "--proc", "/proc", "--tmpfs", "/dev/shm"]
    for n in [*nodes, f"/dev/nvidia{gpu}"]:
        cmd += ["--dev-bind", n, n]
    if Path("/dev/dri").exists():
        cmd += ["--dev-bind", "/dev/dri", "/dev/dri"]
    return [*cmd, "--die-with-parent", "--new-session", "--"]


def worker_spec(engine: str, vram_gb: float) -> Any:
    from chamber.rollout.warm_pool import WorkerSpec

    py = MUJOCO_PY if engine == "mujoco" else ISAAC_PY
    env = {"CUDA_VISIBLE_DEVICES": "0", "PYTHONPATH": str(SRC), "PYTHONDONTWRITEBYTECODE": "1"}
    if engine == "mujoco":
        env |= {"MUJOCO_GL": "egl", "MUJOCO_EGL_DEVICE_ID": "0", "PYOPENGL_PLATFORM": "egl"}
    else:
        home = ROOT / "home"
        home.mkdir(parents=True, exist_ok=True)
        env |= {
            "OMNI_KIT_ACCEPT_EULA": "YES",
            "HOME": str(home),
            "VK_ICD_FILENAMES": "/etc/vulkan/icd.d/nvidia_icd.json",
            "CUDA_CACHE_MAXSIZE": "4294967296",
        }
    cmd = (*bwrap(), py, "-u", str(HERE), "worker", "--engine", engine, "--vram-gb", str(vram_gb))
    return WorkerSpec(name=engine, command=cmd, env=env, vram_gb=vram_gb, startup_timeout_s=600)


class VramSampler:
    """Polls `nvidia-smi` for one GPU (MiB) every `period_s` on a thread."""

    def __init__(self, gpu: int, period_s: float = 0.2) -> None:
        self.gpu, self.period_s = gpu, period_s
        self.samples: list[tuple[float, int]] = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def read(self) -> int:
        out = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                str(self.gpu),
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
        )
        return int(out.stdout.strip().splitlines()[0])

    def _run(self) -> None:
        while not self._stop.is_set():
            self.samples.append((time.time(), self.read()))
            self._stop.wait(self.period_s)

    def __enter__(self) -> "VramSampler":
        self.baseline = self.read()
        self._t.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._t.join()

    @property
    def peak(self) -> int:
        return max([m for _, m in self.samples] or [self.baseline])


def torch_policy(device: str, seed: int = 0) -> tuple[Any, Any]:
    """(network class instance, torch module). CNN on the frame + MLP on proprio tokens."""
    import torch
    from torch import nn

    torch.manual_seed(seed)

    class BinPolicy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv2d(3, 16, 5, stride=2),
                nn.ReLU(),
                nn.Conv2d(16, 32, 3, stride=2),
                nn.ReLU(),
                nn.Conv2d(32, 32, 3, stride=2),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
            )
            self.mlp = nn.Sequential(nn.Linear(N_PROPRIO, 64), nn.ReLU())
            self.head = nn.Sequential(
                nn.Linear(96, 128), nn.ReLU(), nn.Linear(128, ACT_DIM * N_BINS)
            )
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)  # Uniform over action bins: a random policy.

        def forward(self, rgb: Any, proprio_tokens: Any) -> Any:
            img = rgb.permute(0, 3, 1, 2).float() / 255.0
            prop = (proprio_tokens.float() - PROPRIO_TOKEN0) / 255.0 * 2.0 - 1.0
            z = torch.cat([self.cnn(img), self.mlp(prop)], dim=-1)
            return self.head(z).view(-1, ACT_DIM, N_BINS)

    return BinPolicy().to(device), torch


def tokenize_proprio(proprio: Any) -> list[int]:
    return [PROPRIO_TOKEN0 + int(round((float(v) + 1.0) / 2.0 * 255)) for v in proprio]


BIN_VALUES = [-1.0 + 2.0 * i / (N_BINS - 1) for i in range(N_BINS)]


class TorchPolicyServer:
    """`PolicyClient`: one shared GPU policy; action-bin tokens, real logprobs, hot reload."""

    def __init__(
        self, device: str, *, chunk: int = CHUNK, greedy: bool = False, seed: int = 0
    ) -> None:
        self.net, self.torch = torch_policy(device, seed)
        self.net.eval()
        self.device, self.chunk, self.greedy = device, chunk, greedy
        self._version = "v0"
        self.gen = self.torch.Generator(device=device).manual_seed(seed + 1)
        self.calls = 0

    @property
    def version(self) -> str:
        return self._version

    async def infer_batch(self, requests: Any, *, routing_key: str | None = None) -> list[Any]:
        from chamber.rollout.protocol import PolicyResponse

        torch = self.torch
        self.calls += 1
        rgb = torch.from_numpy(__import__("numpy").stack([r.observation["rgb"] for r in requests]))
        toks = [tokenize_proprio(r.observation["proprio"]) for r in requests]
        with torch.no_grad():
            logits = self.net(
                rgb.to(self.device, non_blocking=True), torch.tensor(toks, device=self.device)
            )
            logp = torch.log_softmax(logits, -1)
            if self.greedy:
                bins = logp.argmax(-1)
            else:
                bins = torch.multinomial(logp.exp().view(-1, N_BINS), 1, generator=self.gen).view(
                    -1, ACT_DIM
                )
            lp = logp.gather(-1, bins.unsqueeze(-1)).squeeze(-1)
        bins_l, lp_l = bins.cpu().tolist(), lp.cpu().tolist()
        out = []
        for tok, b, lps in zip(toks, bins_l, lp_l, strict=True):
            action = [BIN_VALUES[i] for i in b]
            out.append(
                PolicyResponse(
                    action=[action] * self.chunk,
                    response_ids=[ACTION_TOKEN0 + d * N_BINS + i for d, i in enumerate(b)],
                    logprobs=lps,
                    prompt_ids=[*tok, *([IMG_TOKEN] * N_IMG_TOKENS)],
                    policy_version=self._version,
                )
            )
        return out

    async def reload_weights(self, version: str, state_ref: Any) -> None:
        self.net.load_state_dict(state_ref)
        self.torch.cuda.synchronize()
        self._version = version


async def run_pool(
    label: str,
    engine: str,
    *,
    mode: str,
    lifecycle: str | None = None,
    size: int,
    episodes: int,
    gpu: int,
    vram_gb: float,
    max_batch: int,
    seed0: int = 0,
    log_dir: Path,
) -> dict[str, Any]:
    from chamber.gpu.pool import GpuPool
    from chamber.rollout.protocol import RolloutRequest
    from chamber.rollout.scheduler import AsyncRolloutPool, RolloutBenchmarkStats
    from chamber.rollout.warm_pool import WarmWorldPool, subprocess_worker_factory

    gpus = GpuPool.discover([gpu], headroom_gb=1.0, placement="pack")
    policy_lease = await gpus.acquire_job_lease(f"policy-{label}", 1, 1.0)
    pool = WarmWorldPool(
        worker_spec(engine, vram_gb),
        subprocess_worker_factory(log_dir=log_dir / label),
        gpus,
        mode=mode,
        size=size,
        lifecycle=lifecycle,
    )
    policy = TorchPolicyServer("cuda:0")
    reqs = [RolloutRequest(task_dir=engine, seed=seed0 + i) for i in range(episodes)]
    with VramSampler(gpu) as vram:
        t0 = time.monotonic()
        async with AsyncRolloutPool(
            pool,
            policy,
            max_turns=TURNS,
            max_batch=max_batch,
            max_wait_ms=2.0 if max_batch > 1 else 0.0,
        ) as rollout:
            boot_done = time.monotonic()
            trajs = await rollout.run(reqs)
            wall = time.monotonic() - t0
            steady = time.monotonic() - boot_done
            summary = rollout.summary()
            pids = sorted(
                int(s.worker.pid) for s in pool._live.values() if getattr(s.worker, "pid", None)
            )
    await gpus.release_job_lease(policy_lease)
    stats = RolloutBenchmarkStats.from_run(
        label,
        trajs,
        wall_sec=wall,
        mode=mode,
        gpu_count=1,
        pool_summary=summary["worlds"],
        peak_vram_gb=(vram.peak - vram.baseline) / 1024,
        price_per_gpu_hour=PRICE_PER_GPU_HOUR,
        extra={
            "engine_track": engine,
            "workers": size,
            "max_batch": max_batch,
            "steady_state_sec": round(steady, 3),
            "steady_episodes_per_gpu_hour": round(len(trajs) / steady * 3600, 1)
            if steady > 0
            else 0,
            "vram_baseline_mib": vram.baseline,
            "vram_peak_mib": vram.peak,
            "vram_peak_delta_mib": vram.peak - vram.baseline,
            "boot_secs": [round(b, 3) for b in pool.counters.boot_secs][:50],
            "batcher": summary["batcher"],
            "worlds": summary["worlds"],
            "live_worker_pids_at_end": pids,
            "errors": [t.error for t in trajs if t.error][:5],
        },
    )
    d = stats.to_dict()
    print(
        json.dumps(
            {
                k: d[k]
                for k in (
                    "label",
                    "episodes",
                    "failed_episodes",
                    "wall_sec",
                    "episodes_per_gpu_hour",
                    "steps_per_sec",
                    "boot_fraction",
                    "peak_vram_gb",
                    "estimated_cost_per_1k_episodes",
                )
            }
        ),
        flush=True,
    )
    return d


def pick_gpu(requested: int | None) -> int:
    rows = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
    ).stdout
    idle = []
    for line in rows.strip().splitlines():
        i, used, util = (int(x) for x in line.split(","))
        if used < 1024 and util < 5:
            idle.append(i)
    if requested is not None:
        if requested not in idle:
            raise SystemExit(f"GPU {requested} is not idle ({rows})")
        return requested
    if not idle:
        raise SystemExit(f"no idle GPU: {rows}")
    return idle[-1]


def save(name: str, data: Any) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(data, indent=1))


async def exp1_mujoco(args: argparse.Namespace) -> None:
    gpu, logs = pick_gpu(args.gpu), OUT / "logs"
    runs = [
        await run_pool(
            "naive_cold_sequential",
            "mujoco",
            mode="eval",
            size=1,
            episodes=args.naive_episodes,
            gpu=gpu,
            vram_gb=1.0,
            max_batch=1,
            log_dir=logs,
        ),
        await run_pool(
            "chamber_warm_1worker",
            "mujoco",
            mode="rl",
            size=1,
            episodes=args.episodes // 8,
            gpu=gpu,
            vram_gb=1.0,
            max_batch=1,
            log_dir=logs,
        ),
    ]
    for n in args.workers:
        runs.append(
            await run_pool(
                f"chamber_warm_packed_{n}",
                "mujoco",
                mode="rl",
                size=n,
                episodes=args.episodes,
                gpu=gpu,
                vram_gb=1.0,
                max_batch=64,
                log_dir=logs,
            )
        )
    save("exp1_mujoco.json", {"gpu": gpu, "runs": runs})


async def exp1_isaac(args: argparse.Namespace) -> None:
    gpu, logs = pick_gpu(args.gpu), OUT / "logs"
    runs = [
        await run_pool(
            "naive_cold_sequential",
            "isaac",
            mode="eval",
            size=1,
            episodes=args.naive_episodes,
            gpu=gpu,
            vram_gb=6.0,
            max_batch=1,
            log_dir=logs,
        )
    ]
    runs.append(
        await run_pool(
            "chamber_warm_1worker",
            "isaac",
            mode="rl",
            size=1,
            episodes=args.episodes,
            gpu=gpu,
            vram_gb=6.0,
            max_batch=1,
            log_dir=logs,
        )
    )
    if args.pack2:
        runs.append(
            await run_pool(
                "chamber_warm_packed_2",
                "isaac",
                mode="rl",
                size=2,
                episodes=args.episodes,
                gpu=gpu,
                vram_gb=6.0,
                max_batch=8,
                log_dir=logs,
            )
        )
    save("exp1_isaac.json", {"gpu": gpu, "runs": runs})
    shutil.rmtree(ROOT / "kit", ignore_errors=True)  # Per-worker Kit portable roots.


# --------------------------------------------------------------------------- GRPO


class GrpoTrainer:
    """Clipped-surrogate GRPO on action-bin tokens (episode + turn-level advantages)."""

    def __init__(
        self, device: str, *, lr: float, epochs: int, clip: float, ent: float, turn_coef: float
    ):
        self.net, self.torch = torch_policy(device, seed=0)
        self.device = device
        self.opt = self.torch.optim.Adam(self.net.parameters(), lr=lr)
        self.epochs, self.clip, self.ent, self.turn_coef = epochs, clip, ent, turn_coef

    def state(self) -> dict[str, Any]:
        return {k: v.detach().clone() for k, v in self.net.state_dict().items()}

    def update(self, trajs: list[Any]) -> dict[str, float]:
        import numpy as np

        from chamber.rollout.verl_adapter import compute_grpo_advantages, compute_turn_advantages

        torch = self.torch
        t0 = time.monotonic()
        ep_adv = compute_grpo_advantages(
            [t.episode_reward for t in trajs], [t.request.group_id for t in trajs]
        )
        turn_adv = compute_turn_advantages(trajs)
        rgb, prop, acts, old, adv = [], [], [], [], []
        for t, ea, ta in zip(trajs, ep_adv, turn_adv, strict=True):
            for k, turn in enumerate(t.turns):
                rgb.append(t.multi_modal_data[k]["rgb"])
                prop.append(turn.prompt_ids[:N_PROPRIO])
                acts.append([(tok - ACTION_TOKEN0) % N_BINS for tok in turn.response_ids])
                old.append(turn.logprobs)
                adv.append(ea + self.turn_coef * ta[k])
        rgb_t = torch.from_numpy(np.stack(rgb)).to(self.device)
        prop_t = torch.tensor(prop, device=self.device)
        acts_t = torch.tensor(acts, device=self.device)
        old_t = torch.tensor(old, device=self.device)
        adv_t = torch.tensor(adv, device=self.device, dtype=torch.float32).unsqueeze(-1)
        self.net.train()
        for _ in range(self.epochs):
            logp_all = torch.log_softmax(self.net(rgb_t, prop_t), -1)
            logp = logp_all.gather(-1, acts_t.unsqueeze(-1)).squeeze(-1)
            ratio = torch.exp(logp - old_t)
            surr = torch.min(
                ratio * adv_t, torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * adv_t
            )
            entropy = -(logp_all.exp() * logp_all).sum(-1).mean()
            loss = -surr.mean() - self.ent * entropy
            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.opt.step()
        self.net.eval()
        torch.cuda.synchronize()
        return {
            "loss": float(loss),
            "entropy": float(entropy),
            "train_sec": time.monotonic() - t0,
            "tokens": int(acts_t.numel()),
            "clip_frac": float(((ratio - 1).abs() > self.clip).float().mean()),
        }


async def grpo_run(
    label: str,
    *,
    lifecycle: str,
    size: int,
    steps: int,
    gpu: int,
    args: argparse.Namespace,
    prefetch: int,
) -> dict[str, Any]:
    from chamber.gpu.pool import GpuPool
    from chamber.rollout.protocol import GrpoGroupRequest
    from chamber.rollout.scheduler import AsyncRolloutPool
    from chamber.rollout.verl_adapter import GrpoStepRunner
    from chamber.rollout.warm_pool import WarmWorldPool, subprocess_worker_factory

    gpus = GpuPool.discover([gpu], headroom_gb=1.0, placement="pack")
    lease = await gpus.acquire_job_lease(f"policy-{label}", 1, 2.0)
    pool = WarmWorldPool(
        worker_spec("mujoco", 1.0),
        subprocess_worker_factory(log_dir=OUT / "logs" / label),
        gpus,
        mode="rl",
        size=size,
        lifecycle=lifecycle,
    )
    warm = lifecycle == "warm_reset"
    policy = TorchPolicyServer("cuda:0", seed=0)
    trainer = GrpoTrainer(
        "cuda:0",
        lr=args.lr,
        epochs=args.epochs,
        clip=args.clip,
        ent=args.ent,
        turn_coef=args.turn_coef,
    )
    policy.net.load_state_dict(trainer.state())
    curve: list[dict[str, Any]] = []
    group = lambda k: GrpoGroupRequest(task_dir="mujoco-reach", seed=10_000 + k, group_size=8)  # noqa: E731
    with VramSampler(gpu) as vram:
        t0 = time.monotonic()
        async with AsyncRolloutPool(
            pool, policy, max_turns=TURNS, max_batch=64, max_wait_ms=2.0, keep_images=True
        ) as rollout:
            boot = time.monotonic() - t0
            pids0 = sorted(s.worker.pid for s in pool._live.values()) if warm else []
            runner = GrpoStepRunner(rollout)
            inflight = [asyncio.create_task(runner.collect([group(k)])) for k in range(prefetch)]
            next_k = prefetch
            for step in range(steps):
                batch = await inflight.pop(0)
                if next_k < steps:
                    inflight.append(asyncio.create_task(runner.collect([group(next_k)])))
                    next_k += 1
                info = await asyncio.to_thread(trainer.update, batch.trajectories)
                reload_sec = await rollout.reload_weights(f"v{step + 1}", trainer.state())
                behaviour = sorted({int(v[1:]) for v in batch.policy_versions})
                curve.append(
                    {
                        "step": step + 1,
                        "wall_sec": round(time.monotonic() - t0, 3),
                        "mean_reward": round(batch.mean_reward, 4),
                        "success_rate": round(batch.success_rate, 4),
                        "mean_final_dist": round(
                            sum(t.reward_breakdown["final_dist"] for t in batch.trajectories)
                            / len(batch.samples),
                            4,
                        ),
                        "episodes": len(batch.samples),
                        "behaviour_versions": behaviour,
                        "staleness": step - min(behaviour) if behaviour else 0,
                        "reload_sec": round(reload_sec, 4),
                        **{k: round(v, 4) for k, v in info.items()},
                    }
                )
                print(json.dumps(curve[-1]), flush=True)
            pids1 = sorted(s.worker.pid for s in pool._live.values()) if warm else []
            summary = rollout.summary()
            wall = time.monotonic() - t0
    await gpus.release_job_lease(lease)
    return {
        "label": label,
        "lifecycle": lifecycle,
        "workers": size,
        "steps": steps,
        "wall_sec": round(wall, 3),
        "boot_sec": round(boot, 3),
        "curve": curve,
        "worlds": summary["worlds"],
        "batcher": summary["batcher"],
        "worker_pids_start": pids0,
        "worker_pids_end": pids1,
        "vram_baseline_mib": vram.baseline,
        "vram_peak_mib": vram.peak,
        "final_state": trainer.state() if warm else None,
    }


async def eval_policy(
    label: str, state: Any, *, gpu: int, episodes: int, size: int, greedy: bool = False
) -> dict[str, Any]:
    """Leaderboard-style `eval` mode: fresh isolated world per episode, frozen policy."""
    from chamber.gpu.pool import GpuPool
    from chamber.rollout.protocol import RolloutRequest
    from chamber.rollout.scheduler import AsyncRolloutPool
    from chamber.rollout.warm_pool import WarmWorldPool, subprocess_worker_factory

    gpus = GpuPool.discover([gpu], headroom_gb=1.0, placement="pack")
    pool = WarmWorldPool(
        worker_spec("mujoco", 1.0),
        subprocess_worker_factory(log_dir=OUT / "logs" / label),
        gpus,
        mode="eval",
        size=size,
    )
    policy = TorchPolicyServer("cuda:0", greedy=greedy, seed=7)
    if state is not None:
        policy.net.load_state_dict(state)
    t0 = time.monotonic()
    async with AsyncRolloutPool(pool, policy, max_turns=TURNS) as rollout:
        trajs = await rollout.run(
            [RolloutRequest("mujoco-reach", seed=90_000 + i) for i in range(episodes)]
        )
    ok = [t for t in trajs if t.error is None]
    return {
        "label": label,
        "episodes": len(ok),
        "wall_sec": round(time.monotonic() - t0, 3),
        "mean_reward": round(sum(t.episode_reward for t in ok) / len(ok), 4),
        "success_rate": round(sum(t.success for t in ok) / len(ok), 4),
        "mean_final_dist": round(sum(t.reward_breakdown["final_dist"] for t in ok) / len(ok), 4),
        "boots": pool.counters.boots,
    }


async def exp2_grpo(args: argparse.Namespace) -> None:
    gpu = pick_gpu(args.gpu)
    chamber = await grpo_run(
        "chamber_grpo",
        lifecycle="warm_reset",
        size=args.workers,
        steps=args.steps,
        gpu=gpu,
        args=args,
        prefetch=2,
    )
    state = chamber.pop("final_state")
    naive = await grpo_run(
        "naive_cold_grpo",
        lifecycle="cold_sandbox",
        size=1,
        steps=args.naive_steps,
        gpu=gpu,
        args=args,
        prefetch=1,
    )
    naive.pop("final_state")
    before = await eval_policy(
        "eval_initial_policy", None, gpu=gpu, episodes=args.eval_episodes, size=8
    )
    after = await eval_policy(
        "eval_trained_policy", state, gpu=gpu, episodes=args.eval_episodes, size=8
    )
    after_greedy = await eval_policy(
        "eval_trained_policy_greedy",
        state,
        gpu=gpu,
        episodes=args.eval_episodes,
        size=8,
        greedy=True,
    )
    per_step = naive["wall_sec"] / max(naive["steps"], 1)
    save(
        "exp2_grpo.json",
        {
            "gpu": gpu,
            "chamber": chamber,
            "naive": naive,
            "naive_projected_wall_sec": round(per_step * args.steps, 2),
            "eval_before": before,
            "eval_after": after,
            "eval_after_greedy": after_greedy,
        },
    )


# =========================================================================== report


def report(args: argparse.Namespace) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    out = Path(args.out)
    e_mj = json.loads((out / "exp1_mujoco.json").read_text())
    e_is = (
        json.loads((out / "exp1_isaac.json").read_text())
        if (out / "exp1_isaac.json").exists()
        else None
    )
    e2 = (
        json.loads((out / "exp2_grpo.json").read_text())
        if (out / "exp2_grpo.json").exists()
        else None
    )
    pretty = {
        "naive_cold_sequential": "Naive Harbor/EFE\n(cold boot / episode)",
        "chamber_warm_1worker": "Chamber warm\n1 worker",
    }

    def name(label: str) -> str:
        if label.startswith("chamber_warm_packed_"):
            return f"Chamber warm\n{label.rsplit('_', 1)[1]} packed + batched"
        return pretty.get(label, label)

    tracks = [("Track A: MuJoCo reach (EGL 64x64)", e_mj)] + (
        [("Track B: Isaac Sim 5.1", e_is)] if e_is else []
    )
    fig, axes = plt.subplots(2, len(tracks), figsize=(6.2 * len(tracks), 8.5), squeeze=False)
    colors = {
        "boot_fraction": "#d62728",
        "reset_fraction": "#ff7f0e",
        "sim_fraction": "#1f77b4",
        "policy_fraction": "#2ca02c",
        "verify_fraction": "#9467bd",
    }
    for col, (title, exp) in enumerate(tracks):
        runs = exp["runs"]
        labels = [name(r["label"]) for r in runs]
        eph = [r["episodes_per_gpu_hour"] for r in runs]
        ax = axes[0][col]
        bars = ax.bar(range(len(runs)), eph, color=["#7f7f7f"] + ["#1f77b4"] * (len(runs) - 1))
        ax.set_yscale("log")
        ax.set_xticks(range(len(runs)), labels, fontsize=8)
        ax.set_ylabel("Episodes / GPU-hour (log)")
        ax.set_title(f"{title}\nGPU {exp['gpu']}, RTX 5090, wall clock incl. boot")
        base = eph[0] or 1
        for b, r in zip(bars, runs, strict=True):
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() * 1.08,
                f"{r['episodes_per_gpu_hour']:,.0f}\n({r['episodes_per_gpu_hour'] / base:.0f}x)\n"
                f"¥{r['estimated_cost_per_1k_episodes']:.3g}/1k".replace("¥", "CNY "),
                ha="center",
                va="bottom",
                fontsize=7,
            )
        ax.set_ylim(top=max(eph) * 12)
        ax = axes[1][col]
        bottom = [0.0] * len(runs)
        for key, c in colors.items():
            vals = [r[key] * 100 for r in runs]
            ax.bar(
                range(len(runs)), vals, bottom=bottom, color=c, label=key.replace("_fraction", "")
            )
            bottom = [a + b for a, b in zip(bottom, vals, strict=True)]
        ax.set_xticks(range(len(runs)), labels, fontsize=8)
        ax.set_ylabel("% of aggregate worker time")
        ax.set_title("Time breakdown")
        ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out / f"throughput_comparison.{ext}", dpi=160)
    plt.close(fig)

    if e2:
        ch, nv = e2["chamber"], e2["naive"]
        steps = [c["step"] for c in ch["curve"]]
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
        ax = axes[0]
        ax.plot(steps, [c["mean_reward"] for c in ch["curve"]], "o-", label="mean episode reward")
        rewards = [c["mean_reward"] for c in ch["curve"]]
        smooth = [
            sum(rewards[max(0, i - 4) : i + 1]) / len(rewards[max(0, i - 4) : i + 1])
            for i in range(len(rewards))
        ]
        ax.plot(steps, smooth, "-", color="#08306b", lw=2.5, label="reward, 5-update moving mean")
        ax.plot(steps, [c["success_rate"] for c in ch["curve"]], "s--", label="success rate")
        ax.axhline(
            e2["eval_before"]["mean_reward"],
            color="gray",
            ls=":",
            label="eval: initial policy reward",
        )
        ax.axhline(
            e2["eval_after"]["mean_reward"],
            color="green",
            ls=":",
            label="eval: trained policy reward",
        )
        ax.set_xlabel("GRPO update (group of 8 episodes)")
        ax.set_title(
            f"Live GRPO on 5090b: {len(steps)} updates, {sum(c['episodes'] for c in ch['curve'])} "
            f"episodes, {ch['worlds']['restarts']} sim restarts"
        )
        ax.legend(fontsize=8)
        ax = axes[1]
        ax.plot(
            [c["wall_sec"] for c in ch["curve"]],
            [c["mean_reward"] for c in ch["curve"]],
            "o-",
            label=f"Chamber warm x{ch['workers']} (measured, {ch['wall_sec']:.0f}s)",
        )
        if nv["curve"]:
            per = nv["wall_sec"] / nv["steps"]
            ax.plot(
                [c["wall_sec"] for c in nv["curve"]],
                [c["mean_reward"] for c in nv["curve"]],
                "x-",
                color="#d62728",
                label=f"Naive cold-start (measured {nv['steps']} updates)",
            )
            ax.plot(
                [per * s for s in steps],
                [c["mean_reward"] for c in ch["curve"]],
                ":",
                color="#d62728",
                label=f"Naive cold-start, projected ({e2['naive_projected_wall_sec']:.0f}s)",
            )
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("wall-clock seconds (log)")
        ax.set_ylabel("mean episode reward")
        ax.set_title("Time to reward")
        ax.legend(fontsize=8)
        fig.tight_layout()
        for ext in ("png", "svg"):
            fig.savefig(out / f"grpo_learning_curve.{ext}", dpi=160)
        plt.close(fig)
    write_summary(out, e_mj, e_is, e2)


def write_summary(out: Path, e_mj: Any, e_is: Any, e2: Any) -> None:
    keys = (
        "label",
        "episodes",
        "failed_episodes",
        "wall_sec",
        "episodes_per_gpu_hour",
        "steps_per_sec",
        "boot_fraction",
        "reset_fraction",
        "sim_fraction",
        "policy_fraction",
        "verify_fraction",
        "worker_boots",
        "worker_restarts",
        "peak_vram_gb",
        "estimated_cost_per_1k_episodes",
        "success_rate",
        "mean_episode_reward",
    )
    summary: dict[str, Any] = {"price_per_gpu_hour_cny": PRICE_PER_GPU_HOUR}
    lines = ["# Chamber rollout benchmark on 5090b (live)", ""]
    for title, exp, tag in (
        ("Track A: MuJoCo reach", e_mj, "exp1_mujoco"),
        ("Track B: Isaac Sim 5.1", e_is, "exp1_isaac"),
    ):
        if not exp:
            continue
        rows = [
            {k: r[k] for k in keys}
            | {
                "vram_peak_delta_mib": r["extra"]["vram_peak_delta_mib"],
                "steady_episodes_per_gpu_hour": r["extra"]["steady_episodes_per_gpu_hour"],
                "boot_sec_mean": r["extra"]["worlds"]["boot_sec_mean"],
                "mean_batch": r["extra"]["batcher"]["mean_batch"],
            }
            for r in exp["runs"]
        ]
        summary[tag] = {"gpu": exp["gpu"], "runs": rows}
        base = rows[0]["episodes_per_gpu_hour"] or 1
        lines += [
            f"## {title} (GPU {exp['gpu']})",
            "",
            "| run | episodes | wall s | episodes/GPU-h | x naive | steady-state episodes/GPU-h "
            "| steps/s | boot % | sim % | policy % | boot s (mean) | mean batch "
            "| peak VRAM delta MiB | CNY / 1k episodes |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in rows:
            eph = r["episodes_per_gpu_hour"]
            cells = [
                r["label"],
                r["episodes"],
                f"{r['wall_sec']:.1f}",
                f"{eph:,.0f}",
                f"{eph / base:.1f}",
                f"{r['steps_per_sec']:,.0f}",
                f"{r['boot_fraction'] * 100:.1f}",
                f"{r['sim_fraction'] * 100:.1f}",
                f"{r['policy_fraction'] * 100:.1f}",
                f"{r['boot_sec_mean']:.2f}",
                f"{r['mean_batch']:.1f}",
                r["vram_peak_delta_mib"],
                f"{r['estimated_cost_per_1k_episodes']:.4g}",
            ]
            lines.append("| " + " | ".join(str(c) for c in cells) + " |")
        lines.append("")
    if e2:
        ch, nv = e2["chamber"], e2["naive"]
        first, last = ch["curve"][:3], ch["curve"][-3:]
        avg = lambda xs, k: sum(x[k] for x in xs) / len(xs)  # noqa: E731
        summary["exp2_grpo"] = {
            "gpu": e2["gpu"],
            "updates": ch["steps"],
            "episodes": sum(c["episodes"] for c in ch["curve"]),
            "chamber_wall_sec": ch["wall_sec"],
            "chamber_boot_sec": ch["boot_sec"],
            "naive_measured_updates": nv["steps"],
            "naive_measured_wall_sec": nv["wall_sec"],
            "naive_projected_wall_sec": e2["naive_projected_wall_sec"],
            "speedup_vs_naive": round(e2["naive_projected_wall_sec"] / ch["wall_sec"], 2),
            "sim_boots": ch["worlds"]["boots"],
            "sim_restarts": ch["worlds"]["restarts"],
            "weight_reloads": ch["batcher"]["reloads"],
            "reload_sec_total": ch["batcher"]["reload_sec"],
            "same_worker_pids_before_and_after": ch["worker_pids_start"] == ch["worker_pids_end"],
            "first3_mean_reward": round(avg(first, "mean_reward"), 4),
            "last3_mean_reward": round(avg(last, "mean_reward"), 4),
            "first3_success": round(avg(first, "success_rate"), 4),
            "last3_success": round(avg(last, "success_rate"), 4),
            "max_staleness": max(c["staleness"] for c in ch["curve"]),
            "eval_initial": e2["eval_before"],
            "eval_trained": e2["eval_after"],
            "eval_trained_greedy": e2["eval_after_greedy"],
            "curve": ch["curve"],
        }
        s = summary["exp2_grpo"]
        lines += [
            f"## Experiment 2: live GRPO (GPU {e2['gpu']}, group_size 8)",
            "",
            f"- updates: {s['updates']}, physics episodes: {s['episodes']}, Chamber wall: "
            f"{s['chamber_wall_sec']:.1f}s (incl. {s['chamber_boot_sec']:.1f}s warm-pool boot)",
            f"- train reward first 3 updates {s['first3_mean_reward']:.3f} -> last 3 "
            f"{s['last3_mean_reward']:.3f}; success {s['first3_success']:.2f} -> "
            f"{s['last3_success']:.2f}",
            *[
                f"- held-out eval ({label}; fresh `eval`-mode worlds, {ev['episodes']} seeds): "
                f"reward {s['eval_initial']['mean_reward']:.3f} -> {ev['mean_reward']:.3f}, "
                f"success {s['eval_initial']['success_rate']:.2f} -> {ev['success_rate']:.2f}, "
                f"final distance {s['eval_initial']['mean_final_dist']:.3f} m -> "
                f"{ev['mean_final_dist']:.3f} m"
                for label, ev in (
                    ("sampled", s["eval_trained"]),
                    ("greedy", s["eval_trained_greedy"]),
                )
            ],
            f"- simulator boots {s['sim_boots']}, restarts {s['sim_restarts']}, weight reloads "
            f"{s['weight_reloads']} ({s['reload_sec_total']:.3f}s total), same worker PIDs "
            f"before/after: {s['same_worker_pids_before_and_after']}, max policy staleness "
            f"{s['max_staleness']}",
            f"- naive cold-start GRPO: measured {s['naive_measured_updates']} updates in "
            f"{s['naive_measured_wall_sec']:.1f}s -> projected "
            f"{s['naive_projected_wall_sec']:.0f}s for {s['updates']} updates "
            f"({s['speedup_vs_naive']}x Chamber's wall clock)",
            "",
        ]
    lines += [
        "## Caveats",
        "",
        "- Episodes/GPU-hour and cost use wall clock *including* worker boot; steady-state "
        "excludes the one-time warm-pool boot. Cost = 1000 / (episodes/GPU-h) x CNY "
        f"{PRICE_PER_GPU_HOUR}/GPU-h.",
        "- The naive baseline is Chamber's own `eval` mode with 1 lane and batch 1: a fresh "
        "bubblewrap-sandboxed worker process per episode, sequential, unbatched. A real "
        "Harbor/EFE trial also starts a container and an agent, so its cold start is longer; "
        "the measured gap is a lower bound.",
        "- Steps are control steps (MuJoCo: 10 physics substeps each, Isaac: 2 PhysX steps); "
        "one camera frame (64x64) is rendered per turn of 4 control steps (`step_chunk`).",
        "- Peak VRAM delta is `nvidia-smi` used memory (sampled every 0.2 s) minus the reading "
        "after the driver's CUDA context and policy were already resident.",
        "- The GRPO policy is a small CNN+MLP emitting 2 action-bin tokens per turn (7 bins); "
        "the task is a 2-D point-mass reach, chosen so 200 episodes give a visible learning "
        "signal. The naive GRPO wall clock is projected from 2 measured cold-start updates.",
        "",
    ]
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "summary.md").write_text("\n".join(lines))


# =========================================================================== main


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--engine", choices=["mujoco", "isaac"], required=True)
    w.add_argument("--vram-gb", type=float, default=0.0)
    a = sub.add_parser("exp1-mujoco")
    a.add_argument("--gpu", type=int)
    a.add_argument("--naive-episodes", type=int, default=24)
    a.add_argument("--episodes", type=int, default=512)
    a.add_argument("--workers", type=int, nargs="+", default=[8, 16])
    b = sub.add_parser("exp1-isaac")
    b.add_argument("--gpu", type=int)
    b.add_argument("--naive-episodes", type=int, default=3)
    b.add_argument("--episodes", type=int, default=20)
    b.add_argument("--pack2", action="store_true")
    g = sub.add_parser("exp2-grpo")
    g.add_argument("--gpu", type=int)
    g.add_argument("--workers", type=int, default=16)
    g.add_argument("--steps", type=int, default=25)
    g.add_argument("--naive-steps", type=int, default=2)
    g.add_argument("--eval-episodes", type=int, default=64)
    g.add_argument("--lr", type=float, default=1e-2)
    g.add_argument("--epochs", type=int, default=4)
    g.add_argument("--ent", type=float, default=0.0)
    g.add_argument("--clip", type=float, default=0.2)
    g.add_argument("--eval-greedy", action="store_true")
    g.add_argument("--turn-coef", type=float, default=1.0)
    r = sub.add_parser("report")
    r.add_argument("--out", default=str(OUT))
    args = p.parse_args()
    if args.cmd == "worker":
        return worker_main(args)
    if args.cmd == "report":
        report(args)
        return 0
    fn = {"exp1-mujoco": exp1_mujoco, "exp1-isaac": exp1_isaac, "exp2-grpo": exp2_grpo}[args.cmd]
    asyncio.run(fn(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
