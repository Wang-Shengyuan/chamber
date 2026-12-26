"""`chamber.authoring`: host-side task authoring helpers shared by the CLI and generators.

* `templates`: the `chamber init` scaffolds (`task_files`, `*_v04`) and the
  verifier snippets generated tasks embed (`VERIFIED_RECORD_LOADER`, `CHECKS_PY`, ...).

`chamber.cli` and `chamber.generate` both import from here; neither imports the other.
"""
