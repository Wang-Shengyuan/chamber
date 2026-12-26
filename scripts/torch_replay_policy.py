"""A real PyTorch policy for Mode 2 live tests (`--policy-model torch:<this file>:make_policy`).

    chamber run examples/libero-spatial-0 --agent policy --gpu-ids 0 \\
        --policy-model torch:scripts/torch_replay_policy.py:make_policy \\
        --policy-python /mnt/workspace/chamber/envs/maniskill3/bin/python \\
        --policy-model-arg demo=$PWD/tests/fixtures/replay/demo_actions.json \\
        --policy-vram-gb 4.0

Every `act()` runs an `nn.Module` forward pass on the leased CUDA device: an MLP
encodes the flattened proprio vector and predicts a residual for each action
of the chunk. The executed action is `demo[step:step+chunk] + gate * residual`
with `gate = 0` by default, so the episode outcome is the replayed demo's and
the GPU work is real. `weights_mb` allocates that much extra parameter memory
on the device (to exercise VRAM accounting while a simulation shares the GPU).
It is a GPU-hosting smoke test, not a learned policy.
"""

import json
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn


def _flatten(value: Any) -> list[float]:
    if isinstance(value, bool):
        return [float(value)]
    if isinstance(value, int | float):
        return [float(value)]
    if isinstance(value, dict):
        return [x for k in sorted(value) for x in _flatten(value[k])]
    if isinstance(value, list | tuple):
        return [x for v in value for x in _flatten(v)]
    return []


class TorchReplayPolicy(nn.Module):
    def __init__(
        self,
        device: str,
        demo: str,
        chunk: int = 10,
        hidden: int = 1024,
        in_dim: int = 64,
        weights_mb: float = 1024.0,
        gate: float = 0.0,
    ) -> None:
        super().__init__()
        self.actions = json.loads(Path(demo).read_text())["actions"]
        self.dim = len(self.actions[0])
        self.chunk = int(chunk)
        self.in_dim = int(in_dim)
        self.encoder = nn.Sequential(
            nn.Linear(self.in_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU()
        )
        self.head = nn.Linear(hidden, self.chunk * self.dim)
        n = int(weights_mb * 2**20 / 4)
        self.ballast = nn.Parameter(torch.zeros(n), requires_grad=False)
        self.gate = float(gate)
        self.device_name = device
        self.to(device).eval()
        self.n_forward = 0
        self.forward_ms: list[float] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.head(self.encoder(x))).view(-1, self.chunk, self.dim)

    def act(self, body: dict[str, Any]) -> dict[str, Any]:
        step = int(body.get("step") or 0)
        feats = _flatten((body.get("observation") or {}).get("proprio"))[: self.in_dim]
        feats += [0.0] * (self.in_dim - len(feats))
        started = time.perf_counter()
        x = torch.tensor([feats], dtype=torch.float32, device=self.device_name)
        residual = self(x)[0]
        if self.device_name.startswith("cuda"):
            torch.cuda.synchronize()
        ms = (time.perf_counter() - started) * 1000
        self.n_forward += 1
        self.forward_ms.append(ms)
        demo = self.actions[step : step + self.chunk]
        res = residual[: len(demo)].cpu().tolist()
        actions = [[a + self.gate * r for a, r in zip(row, rr, strict=True)]
                   for row, rr in zip(demo, res, strict=True)]  # fmt: skip
        return {
            "actions": actions,
            "metadata": {"device": str(x.device), "forward_ms": round(ms, 3), "step": step},
        }

    def reset(self, body: dict[str, Any]) -> None:
        return None

    def info(self) -> dict[str, Any]:
        n = len(self.forward_ms)
        return {
            "n_forward": self.n_forward,
            "mean_forward_ms": round(sum(self.forward_ms) / n, 3) if n else None,
            "params_mb": round(sum(p.numel() * 4 for p in self.parameters()) / 2**20, 1),
        }


def make_policy(device: str, demo: str, **kwargs: Any) -> TorchReplayPolicy:
    return TorchReplayPolicy(device, demo, **{k: float(v) if k in {"weights_mb", "gate"} else v
                                              for k, v in kwargs.items()})  # fmt: skip
