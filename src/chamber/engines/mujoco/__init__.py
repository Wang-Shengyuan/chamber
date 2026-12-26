"""`mujoco@3.2`: one reusable MuJoCo engine; benchmarks plug in a world entry.

* `entrypoint`: `python -m chamber.engines.mujoco.entrypoint` picks a headless
  GL backend, loads the adapter named by `CHAMBER_WORLD_CONFIG` and serves it.
* `native`: `MujocoNativeWorld`, the chamber/0.4 native world (the manifest's
  `default_adapter`): any declarative task (`world/scene.yaml` + optional MJCF), no pack.
* `base`: compatibility names (`MujocoWorldAdapter` is `chamber.sdk.VectorControlWorld`).

Runtime packs resolve legacy adapter names through
`pack.toml [legacy_adapters]`. Nothing here imports Harbor; engine venvs install Chamber
with `--no-deps`.
"""
