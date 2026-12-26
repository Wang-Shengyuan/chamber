"""Train a VLM on Chamber worlds with SkyRL, skycap capturing each rollout's exact tokens.

The Chamber twin of SkyRL's ``examples/train_integrations/harbor_skycap/entrypoints/
main_harbor_skycap.py`` (SkyRL b3253fc). Two changes: the generator is
``ChamberSkycapGenerator`` (warm Chamber simulator workers instead of Harbor trials), and
the dataset is ``ChamberTaskDataset`` (``prepare_chamber_dataset.py``). SkyRL's trainer,
its FSDP / vLLM backends and the skycap servers run unmodified.

The default configuration follows ``main_harbor_skycap.py``. With remote workers,
``chamber.skycap_port`` binds a harness listener on the Ray head. Set
``chamber.skycap_public_base_url`` to its origin as seen by those workers.
The upstream entry point imports ``main_harbor``
and so Harbor (SkyRL pins ``harbor==0.14``, Chamber needs ``>=0.30``), while everything
this entrypoint needs from SkyRL itself
(``skyrl.integration.harbor_skycap.{servers,record_index,compose}``) is Harbor-free.

    cd $SKYRL_DIR && uv run --isolated --extra fsdp --extra skycap --with-editable $CHAMBER_DIR \\
        python $CHAMBER_DIR/examples/rl_skyrl/main_chamber_skycap.py \\
        data.train_data="['$HOME/data/chamber/libero-spatial/train.parquet']" \\
        trainer.policy.model.path=Qwen/Qwen3.5-9B \\
        generator.inference_engine.served_model_name=policy \\
        generator.step_wise_trajectories=true generator.merge_stepwise_output=false \\
        skycap.include_images=true chamber.sim_gpus="[4,5,6,7]" ...

``chamber.*`` keys are ``ChamberSkycapConfig`` fields (``max_turns``, ``chunk``,
``max_history_images``, ``sim_gpus``, ``workers``, ``physics``, ``sandbox``, ...).
"""

# SkyRL's config parser takes `typing` annotations (`Optional`, `Dict`), as SkyRL's own do.
# ruff: noqa: UP006, UP035, UP045

import asyncio
import os
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import ray
from loguru import logger
from skycap.exposure import load_exposure
from skycap.paths import BUILTIN_RULES, load_rule
from skyrl.integration.harbor.masking import TIMEOUT_MASK_INSTANCE_FRACTION
from skyrl.integration.harbor_skycap.record_index import RecordLog, SkycapRecordIndex
from skyrl.integration.harbor_skycap.servers import (
    SkycapServerActor,
    SkycapServers,
    exposure_for,
    start_servers,
)
from skyrl.train.config import GeneratorConfig, SkyRLTrainConfig
from skyrl.train.entrypoints.main_base import BasePPOExp
from skyrl.train.generators.base import GeneratorInterface
from skyrl.train.utils import validate_cfg
from skyrl.train.utils.rate_limiter import RateLimiterConfig
from skyrl.train.utils.utils import initialize_ray

from chamber.gpu.pool import GpuDiscoveryError, GpuPool
from chamber.rollout.skyrl_adapter import (
    ChamberSkycapConfig,
    ChamberSkycapGenerator,
    ChamberTaskDataset,
)
from chamber.rollout.task_env import load_task_launch
from chamber.rollout.warm_pool import (
    MultiTaskWorldPool,
    WarmWorldPool,
    WorkerSpec,
    subprocess_worker_factory,
)

# --------------------------------------------------------------------------- config
# `ExposureConfig`, `SkycapWandbConfig`, `SkycapConfig`: as in main_harbor_skycap.py.


@dataclass
class ExposureConfig:
    type: str = "none"
    """How agents inside a remote sandbox reach skycap (``none``, ``cloudflare``,
    ``external_host`` or ``"pkg.module:Class"``). Chamber's model calls come from this
    cluster, so ``none`` is the norm."""
    kwargs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SkycapWandbConfig:
    enabled: bool = True
    """Index each step's skycap records in W&B when ``trainer.logger`` is wandb."""
    phases: List[str] = field(default_factory=lambda: ["train"])


@dataclass
class SkycapConfig:
    num_servers: int = 1
    num_cpus_per_server: float = 2.0
    placement_strategy: str = "SPREAD"
    record_dir: Optional[str] = None
    record_mirror: Optional[str] = None
    record_mirror_config: Dict[str, Any] = field(default_factory=dict)
    wandb: SkycapWandbConfig = field(default_factory=SkycapWandbConfig)
    ttl: float = 3600.0
    renderer_pool_size: int = 8
    use_raw_content: bool = True
    """Answer with the completion's own text as ``content`` (a thinking model's reasoning
    inline): the generator replays ``content``, so every turn extends the captured tokens."""
    train_paths: str = "all"
    exposure: ExposureConfig = field(default_factory=ExposureConfig)
    include_images: bool = False
    """The model takes images: skycap renders them with the model's processor and each row
    carries its path's ``pixel_values`` and ``image_grid_thw`` to training."""
    require_api_key: Optional[bool] = None
    check_first_batch: bool = True


@dataclass
class ChamberGeneratorConfig(GeneratorConfig):
    """SkyRL's ``GeneratorConfig`` plus the Harbor generator's rate limit and timeout masking
    (``HarborGeneratorConfig``, which ``compose`` reads), without importing Harbor."""

    rate_limit: RateLimiterConfig = field(default_factory=RateLimiterConfig)
    timeout_mask_instance_fraction: float = TIMEOUT_MASK_INSTANCE_FRACTION


@dataclass
class ChamberSkycapSkyRLConfig(SkyRLTrainConfig):
    generator: ChamberGeneratorConfig = field(default_factory=ChamberGeneratorConfig)
    skycap: SkycapConfig = field(default_factory=SkycapConfig)
    chamber: Dict[str, Any] = field(default_factory=dict)
    """``ChamberSkycapConfig`` fields (``chamber.max_turns=10``, ``chamber.sim_gpus=[4,5,6,7]``)."""


# --------------------------------------------------------------------------- skycap servers
# `start_skycap`, `_require_api_key`, `_exposure`: as in main_harbor_skycap.py.


def start_skycap(cfg: Any, engine_url: str) -> SkycapServers:
    """skycap servers in token mode, in front of SkyRL's router."""
    ie = cfg.generator.inference_engine
    sampling = cfg.generator.sampling_params
    engine_init = dict(ie.engine_init_kwargs or {})
    train_paths = cfg.skycap.train_paths
    load_rule(train_paths)
    settings = {
        "upstream_url": engine_url,
        "tokenizer": cfg.trainer.policy.model.path,
        "renderer_pool_size": cfg.skycap.renderer_pool_size,
        "model": ie.served_model_name,
        "max_model_len": engine_init.get("max_model_len") or cfg.trainer.algorithm.max_seq_len,
        "sampling_overrides": {
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "top_k": sampling.top_k,
            "min_p": sampling.min_p,
        },
        "sampling_mask": ie.enable_return_sample_support_set,
        "use_raw_content": cfg.skycap.use_raw_content,
        "chat_template_kwargs": dict(cfg.generator.chat_template_kwargs or {}) or None,
        "require_api_key": _require_api_key(cfg),
        "path_rules": {} if train_paths in BUILTIN_RULES else {train_paths: train_paths},
        "record_mirror": cfg.skycap.record_mirror,
        "record_mirror_config": dict(cfg.skycap.record_mirror_config or {}) or None,
        "processor_kwargs": engine_init.get("mm_processor_kwargs") or None,
    }
    chamber = ChamberSkycapConfig.from_mapping(cfg.chamber)
    if chamber.skycap_port is not None:
        return start_forwarded_skycap(cfg, settings, chamber.skycap_port)
    return start_servers(
        settings,
        num_servers=cfg.skycap.num_servers,
        num_cpus_per_server=cfg.skycap.num_cpus_per_server,
        placement_strategy=cfg.skycap.placement_strategy,
        record_dir=cfg.skycap.record_dir or os.path.join(cfg.trainer.export_path, "skycap"),
        ttl=cfg.skycap.ttl,
        exposure=_exposure(cfg),
        exposure_kwargs=dict(cfg.skycap.exposure.kwargs),
        sample_support_logprobs=cfg.trainer.algorithm.enable_score_centering,
    )


def start_forwarded_skycap(cfg: Any, settings: dict, port: int) -> SkycapServers:
    """Pin the harness-only listener to the Ray head that owns the reverse tunnel."""
    from ray.util.placement_group import placement_group, remove_placement_group
    from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

    if cfg.skycap.num_servers != 1 or cfg.skycap.exposure.type != "none":
        raise ValueError("chamber.skycap_port needs one server and no other exposure")
    cpus = cfg.skycap.num_cpus_per_server
    pg = placement_group([{"CPU": cpus, "node:__internal_head__": 0.001}])
    actor = None
    try:
        ray.get(pg.ready(), timeout=120)
        actor = SkycapServerActor.options(
            num_cpus=cpus,
            scheduling_strategy=PlacementGroupSchedulingStrategy(placement_group=pg),
        ).remote(
            settings,
            cfg.skycap.record_dir or os.path.join(cfg.trainer.export_path, "skycap"),
            cfg.skycap.ttl,
            ("external_host", {"host": "127.0.0.1", "port": port}),
            cfg.trainer.algorithm.enable_score_centering,
        )
        return SkycapServers(actors=[actor], urls=[ray.get(actor.start.remote())], pg=pg)
    except BaseException:
        if actor is not None:
            ray.kill(actor)
        remove_placement_group(pg)
        raise


def _require_api_key(cfg: Any) -> bool:
    required = cfg.skycap.require_api_key
    if required is not None:
        return bool(required)
    return cfg.skycap.exposure.type != "none" or bool(cfg.chamber.get("skycap_port"))


def _exposure(cfg: Any) -> Optional[str]:
    kind = cfg.skycap.exposure.type
    if kind == "none":
        if cfg.skycap.exposure.kwargs:
            raise ValueError("skycap.exposure.kwargs is set but skycap.exposure.type is none")
        return None
    name, kwargs = exposure_for(kind, dict(cfg.skycap.exposure.kwargs), 0)
    load_exposure(name, **kwargs)
    return kind


# --------------------------------------------------------------------------- warm worlds


class SkyRLChamberSkycapGenerator(ChamberSkycapGenerator, GeneratorInterface):
    """``ChamberSkycapGenerator`` as a SkyRL ``GeneratorInterface`` (``generate_to_ray`` too)."""

    def chamber_metrics(self, episodes):
        # Request IDs and worker IDs stay in per-trajectory annotations.
        metrics = super().chamber_metrics(episodes)
        workers = [e.worker for e in episodes if e.worker is not None]
        if workers:
            metrics["chamber/remote_cold_boots"] = sum(w["cold_boot"] for w in workers)
            metrics["chamber/remote_reuses"] = sum(w["reused"] for w in workers)
        return metrics


def dataset_tasks(cfg: Any) -> List[str]:
    """Every task dir the train and eval datasets name, in first-seen order."""
    files = list(cfg.data.train_data or []) + list(cfg.data.val_data or [])
    seen: Dict[str, None] = {}
    for row in ChamberTaskDataset(files):
        seen.setdefault(row["env_extras"]["extra_info"].get("task_dir") or row["prompt"])
    if not seen:
        raise ValueError(f"no Chamber task in data.train_data / data.val_data: {files}")
    return list(seen)


def build_worlds(cfg: Any, chamber: ChamberSkycapConfig) -> Any:
    """Warm worlds for the dataset's world tasks, packed onto ``chamber.sim_gpus``.

    The pool sees only the simulator GPUs (SkyRL's vLLM + FSDP own the others), so it packs
    them with no policy reservation. Without a GPU the workers run on CPU. ``kind="build"``
    tasks need no world (each episode is a fresh mini-swe-agent workspace): None when the
    datasets hold build tasks only."""
    if chamber.remote_rollout_urls:
        return None
    tasks = [t for t in dataset_tasks(cfg) if load_task_launch(t).kind != "build"]
    if not tasks:
        logger.info("Chamber: build tasks only; no warm world to boot")
        return None
    try:
        gpus = GpuPool.discover(list(chamber.sim_gpus) if chamber.sim_gpus else None)
    except GpuDiscoveryError:
        gpus = GpuPool([])
    specs = [
        WorkerSpec.from_task(
            task,
            sandbox=chamber.sandbox,
            physics=chamber.physics,
            stop_on_success=chamber.stop_on_success,
            allow_shared_proc=chamber.allow_shared_proc,
        )
        for task in tasks
    ]
    if chamber.harness != "direct":
        # Agent sessions can independently rewind or replay their world.
        from dataclasses import replace

        specs = [replace(s, max_envs=1) for s in specs]
    log_dir = os.path.join(cfg.trainer.log_path or tempfile.gettempdir(), "chamber-workers")
    factory = subprocess_worker_factory(log_dir=log_dir)
    sizing = {"target_vram_utilization": chamber.target_vram_utilization}
    if len(specs) == 1:
        worlds: Any = WarmWorldPool.auto_size(
            specs[0],
            factory,
            gpus,
            max_workers=chamber.workers,
            calibrate_vram=chamber.calibrate_vram,
            **sizing,
        )
    else:
        worlds = MultiTaskWorldPool.auto_size(
            specs, factory, gpus, max_workers_per_task=chamber.workers, **sizing
        )
    logger.info(f"Chamber warm worlds: {worlds.summary()}")
    return worlds


# --------------------------------------------------------------------------- experiment


class ChamberSkycapExp(BasePPOExp):
    skycap: Optional[SkycapServers] = None
    generator: Optional[SkyRLChamberSkycapGenerator] = None
    records: Optional[RecordLog] = None

    def get_train_dataset(self):
        dataset = ChamberTaskDataset(self.cfg.data.train_data)
        if getattr(self.cfg.trainer, "prefetch_next_batch", False):
            if not self.cfg.chamber.get("remote_rollout_urls"):
                raise ValueError("prefetch requires remote_rollout_urls")
            dataset.validate_prefetch()
        assert len(dataset) >= self.cfg.trainer.train_batch_size, (
            f"dataset should be at least as large as `train_batch_size` "
            f"{self.cfg.trainer.train_batch_size}, got size {len(dataset)}"
        )
        return dataset

    def get_eval_dataset(self):
        if self.cfg.trainer.eval_interval > 0 and self.cfg.data.val_data:
            return ChamberTaskDataset(self.cfg.data.val_data)
        return None

    def get_generator(self, cfg, tokenizer, inference_engine_client):
        if self.skycap is None:
            self.skycap = start_skycap(cfg, inference_engine_client.get_endpoint_url())
        if self.records is None and cfg.skycap.wandb.enabled and cfg.trainer.logger == "wandb":
            self.records = RecordLog()
        chamber = ChamberSkycapConfig.from_mapping(dict(cfg.chamber or {}))
        self.generator = SkyRLChamberSkycapGenerator(
            generator_cfg=cfg.generator,
            chamber_cfg=chamber,
            capture_urls=self.skycap.urls,
            worlds=build_worlds(cfg, chamber),
            inference_engine_client=inference_engine_client,
            train_paths=cfg.skycap.train_paths,
            records=self.records,
            include_images=cfg.skycap.include_images,
            check_first_batch=cfg.skycap.check_first_batch,
        )
        return self.generator

    def get_trainer(self, *args, **kwargs):
        trainer = super().get_trainer(*args, **kwargs)
        if self.records is not None:
            trainer.add_callback(SkycapRecordIndex(self.records, self.cfg.skycap.wandb.phases))
        return trainer

    def run(self):
        try:
            super().run()
        finally:
            if self.skycap is not None:
                logger.info("stopping skycap, writing the trajectories still in memory")
                self.skycap.stop()
            # Older SkyRL releases and failures before train() need the fallback.
            if self.generator is not None:
                asyncio.run(self.generator.close())


@ray.remote(num_cpus=1)
def skyrl_entrypoint(cfg):
    ChamberSkycapExp(cfg).run()


def main() -> None:
    cfg = ChamberSkycapSkyRLConfig.from_cli_overrides(sys.argv[1:])
    ChamberSkycapConfig.from_mapping(dict(cfg.chamber or {}))  # Fail on a bad key before Ray.
    validate_cfg(cfg)
    _exposure(cfg)
    if cfg.trainer.algorithm.max_seq_len is None:
        raise ValueError("trainer.algorithm.max_seq_len must be set for Chamber training")
    initialize_ray(cfg)
    ray.get(skyrl_entrypoint.remote(cfg))


if __name__ == "__main__":
    main()
