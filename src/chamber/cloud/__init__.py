"""Cloud GPU clients and remote hosts for Chamber.

* `chamber.cloud.autodl` - zero-dependency AutoDL Container Instance Pro client
  and local instance ledger for `chamber cloud autodl`.
* `chamber.cloud.blsc` - zero-dependency client for the Beijing Supercomputing
  Center AI Cloud (BLSC / Paratera) OpenAPI 3.0 (`ai.blsc.cn`).
* `chamber.cloud.blsc_host` - `BlscEcsHost`: one PostPaid GPU ECS VM per job that
  runs the job with `--env docker`, pulls the results back and is always deleted.
"""
