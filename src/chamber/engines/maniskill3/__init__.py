"""`maniskill3@3.0`: ManiSkill3 (SAPIEN 3: PhysX physics, Vulkan rendering) worlds.

* `entrypoint`: `python -m chamber.engines.maniskill3.entrypoint` picks the Vulkan
  ICD (NVIDIA on the leased GPU, lavapipe without one), loads the adapter and
  serves it from a single simulation thread.

* `native`: `ManiSkill3NativeWorld`, the chamber/0.4 native world (the manifest's
  `default_adapter`): any declarative task on a native SAPIEN 3 scene, no pack.

The chamber/0.2 / 0.3 adapter (`ManiSkill3WorldAdapter`) lives in the `chamber_maniskill3`
pack; `chamber.engines.maniskill3.adapter:ManiSkill3WorldAdapter` resolves through the
pack's `pack.toml [legacy_adapters]`. Nothing here imports Harbor, ManiSkill3 or SAPIEN at module
import time.
"""
