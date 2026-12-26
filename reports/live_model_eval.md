# M6.5 live real-model closed-loop evaluation (5090b, bwrap)

Endpoint `https://api.edgecloudapp.com/v2/llm`; key sourced from `/root/.chamber_vlm_secret`
on 5090b only. Full data: `reports/live_model_eval.json`. Job dirs: `5090b:/mnt/workspace/chamber/jobs/m65/`.

**Budget: 75 HTTP requests sent out of a 120 cap** (3 probe + 72 agent; counted by the
cross-process request ledger, retries included; no retries occurred). **Leakage: 0 findings**
across 11 trials. The auditor also searched every file in the job dirs for the live key value
and found 0 hits.

## Step A: capability probe (1 request per model, PNG `image_url` + 1 tool)

| model | result |
|---|---|
| gpt-6-astra | 400 on chat/completions: function tools with reasoning are not supported there. A second 400 (`reasoning_effort=none` not allowed) cost 1 more request. Works via the Responses API (`/responses`), which `OpenAICompatibleVLMBackend(api="responses")` now supports |
| kimi-k3 | 400: only `temperature=1` is allowed. Works with `temperature=1` |
| deepseek-v4.1-flash | OK: called the tool and named the PNG colour correctly (green) |

## Step B: vision + tools on `dummy-reach` (max_turns=10, max_images_in_context=4)

| model | success | turns / API calls | tokens in/out |
|---|---|---|---|
| gpt-6-astra | 1.0 | 5 / 5 | 5 506 / 110 |
| deepseek-v4.1-flash | 1.0 | 6 / 6 | 13 198 / 1 038 |
| kimi-k3 | 1.0 | 5 / 5 | 7 645 / 749 |

All three models solved it from pixels with the optimal 4 moves plus `world_finish` (DeepSeek also called `world_observe` once).

## Step C: gpt-6-astra on real embodied engines (max_turns=8, max_images_in_context=4)

| task (engine) | success | sim steps | turns / calls | tokens in/out |
|---|---|---|---|---|
| libero-spatial-0 (MuJoCo/LIBERO, 7-D) | 0.0 | 151 | 8 / 8 | 19 784 / 590 |
| metaworld-reach (MuJoCo/Meta-World, 4-D) | **1.0** (first success at step 34) | 71 | 8 / 8 | 15 941 / 719 |
| maniskill3-pick-cube (SAPIEN, 4-D) | 0.0 | 33 | 8 / 8 | 19 680 / 594 |

Every trial had 0 tool or schema errors. Each one delivered 18 valid 256x256 PNG frames, kept at most 4 images in context, and wrote a signed `episode_record.json` that re-verified under the trial secret. All three runs hit `max_turns`, and the agent's safety net then called `world_finish`.

## Step D: `ChamberBuildAgent` on Blender `kind = "build"` tasks (max_turns=10)

| task | model | success | turns / calls | tokens in/out |
|---|---|---|---|---|
| blender-bracket-build | gpt-6-astra | **1.0** (all 7 sub-scores 1.0) | 5 / 5 | 11 655 / 2 059 |
| blender-bracket-build | deepseek-v4.1-flash | **1.0** | 10 / 10 (no `finish`) | 51 319 / 11 643 |
| blender-scene-stack | gpt-6-astra | **1.0** (all 9 sub-scores 1.0) | 6 / 6 | 17 055 / 2 417 |
| blender-scene-stack | deepseek-v4.1-flash | 0.0 (`dims_score` 0, all others 1.0) | 10 / 10 (no `finish`) | 62 731 / 12 010 |

A separate verifier with its own Blender graded and rendered each set of deliverables. The agent never had access to it.

## Caveats

* Each configuration ran once (n=1), so these numbers are a smoke-level baseline, not a benchmark score.
* The single gpt-6-astra call that failed (the `reasoning_effort=none` 400) is kept as its own trial in `x-astra-chat-400`. It accounts for the 1 "trial with problems".
* bwrap is dev-only. A release run needs `--env docker`.
