"""Cloud hosts for `chamber run`: remote machines that run Chamber's own sandbox backends.

* `chamber.cloud.blsc` - zero-dependency client for the Beijing Supercomputing
  Center AI Cloud (BLSC / Paratera) OpenAPI 3.0 (`ai.blsc.cn`).
* `chamber.cloud.blsc_host` - `BlscEcsHost`: one PostPaid GPU ECS VM per job that
  runs the job with `--env docker`, pulls the results back and is always deleted.
"""
