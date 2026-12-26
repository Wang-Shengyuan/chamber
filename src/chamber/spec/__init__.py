"""`chamber.spec`: Chamber's contract layer (layer 0: stdlib + pydantic, never Harbor).

* `chamber.spec.wire`: the host <-> sandbox constants (addresses, env names, paths) and
  `WorldPreset` (the world_main knobs).
* `chamber.spec.schema`: the `[metadata.chamber]` models (`ChamberMeta`).
* `chamber.spec.runtime_spec`: the backend-neutral `RuntimeSpec` IR, its lowering from
  `TaskSettings` + `ChamberMeta` + `EngineProfile`, and `engine_lock` hashing.
* `chamber.spec.conventions`: action-space / proprio-layout convention IDs.
* `chamber.spec.entry`: `world.entry` parsing and adapter-class loading.
* `chamber.spec.packs`: runtime-pack discovery, content hashes, legacy adapter strings.
* `chamber.spec.engines`: the engine-manifest registry (built-in, `chamber.engines`
  entry points, `$CHAMBER_ENGINE_PATH`).

Importable in engine venvs and OCI rootfs images without Harbor; depends on no other
Chamber subpackage (enforced by `tests/unit/test_layering.py`).
"""


# Keep stdlib-only worker imports lightweight.
def __getattr__(name: str):
    if name in __all__:
        from chamber.spec import resolve

        return getattr(resolve, name)
    raise AttributeError(name)


__all__ = [
    "AdapterWorld",
    "BuildTask",
    "EngineWorld",
    "ExternalEFE",
    "ResolvedTask",
    "resolve_task",
]
