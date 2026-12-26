"""`chamber.rollout.workers`: warm worlds served by an external benchmark's own tooling.

The rollout core (`chamber.rollout.*`) never names an engine; a worker here wraps one
external benchmark's simulator tooling, unchanged, behind the `chamber.rollout.wire` pipe
(`serve_worker`), so `WarmWorldPool` drives it like any Chamber task worker:

* `efe`: upstream EFE (Embodied First Exam) trajectory tasks
  (`python -m chamber.rollout.workers.efe`, launched by `chamber.rollout.external_efe`).

Nothing is imported here: a worker runs on the benchmark image's own Python.
"""
