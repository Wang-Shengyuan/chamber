#!/usr/bin/env bash
# LIBERO through skycap on one 8x RTX 5090 node: Qwen3.5-9B sees the robot's cameras, acts
# in warm Chamber simulator workers, and every rollout's exact tokens and images are captured
# for GRPO.
#
#   SKYRL_DIR=~/SkyRL bash examples/rl_skyrl/run_libero_qwen35_8gpu.sh [extra key=value overrides]
#   HARNESS=mini-swe-agent SKYRL_DIR=~/SkyRL bash examples/rl_skyrl/run_libero_qwen35_8gpu.sh
#
# Two tracks share the same warm worlds (HARNESS):
#   direct          VLA / direct visuomotor: the VLM replies with the next action (chunk)
#                   each turn (run_skycap_episode). The default.
#   mini-swe-agent  VLM physical coding (code-as-policy): upstream mini-swe-agent
#                   $HARNESS_VERSION, installed once per job into a temp dir (never
#                   vendored), writes and runs Python against each episode's warm world
#                   through a per-episode loopback bridge (chamber_session); every model
#                   call is captured by skycap, the reward is the worker's own verify().
#
# GPU split (disaggregated):
#   GPUs 0-3  SkyRL: FSDP policy + 4 vLLM engines, colocated (CUDA_VISIBLE_DEVICES for Ray)
#   GPUs 4-7  Chamber: warm LIBERO workers, VRAM-packed by WarmWorldPool.auto_size (host
#             indices from nvidia-smi, so CUDA_VISIBLE_DEVICES above does not hide them)
#
# SkyRL's padding-free microbatches take no VLM vision inputs, so
# trainer.remove_microbatch_padding=false. Chamber's workers find a task's store assets
# (LIBERO's MJCF scenes) through $CHAMBER_ASSETS_DIR or $CHAMBER_ASSET_<NAME>.
#
# Knobs (env):
#   MODEL, SERVED_MODEL_NAME   policy (default Qwen/Qwen3.5-9B, served as its basename)
#   TASKS                      Chamber task or suite dirs, space-separated
#                              (default benchmarks/libero-spatial/spatial-0)
#   DATASET, REGISTRY          registered name[@version] and optional registry path or URL
#   MAX_TASKS                  limit distinct tasks before expanding seeds
#   TRAIN_SEEDS, VAL_SEEDS     initial states per task (default 64, 8)
#   NUM_PROMPTS, GROUP_SIZE    tasks x seeds per step and samples per prompt (default 8 x 8)
#   MAX_TURNS, CHUNK           model calls per episode, actions per call (default 10, 8)
#   MAX_HISTORY_IMAGES         newest user turns that keep their camera frames (default 4)
#   SIM_GPUS                   Chamber's GPUs (default [4,5,6,7]); POLICY_GPUS SkyRL's (0,1,2,3)
#   WORKERS                    cap on warm workers (default: as many as fit at 85% VRAM)
#   PHYSICS                    auto | native | reference (default auto: the engine venv's
#                              physics when $CHAMBER_ENGINE_VENV_<SLUG> is set)
#   MAX_MODEL_LEN              context length (default 32768)
#   MAX_CONCURRENCY            rollouts in flight (default 64)
#   EPOCHS, LR                 default 20, 1e-6
#   FORMAT_PENALTY             reward -= FORMAT_PENALTY * malformed replies / model calls
#                              (default 0: the verified reward only)
#   MAX_STEPS                  stop after this many GRPO steps (default: all epochs)
#   GPU_MEMORY_UTILIZATION     vLLM's share of each policy GPU (default 0.6)
#   ENGINE_INIT_KWARGS         extra vLLM engine kwargs, space-separated key=value
#                              (default mm_device_do_normalize=false: vLLM 0.35 otherwise
#                              normalizes Qwen3.5's images twice). On RTX 5090 (sm_120) add
#                              mm_encoder_attn_backend=TORCH_SDPA attention_backend=FLASHINFER
#   RUN_DIR                    run directory (default $RUN_ROOT/<experiment>, RUN_ROOT
#                              default /tmp/chamber-skyrl/runs)
#   HARNESS                    direct | mini-swe-agent (default direct, see above)
#   HARNESS_VERSION            mini-swe-agent version (default 2.4.6)
#   HARNESS_BIN                a pre-installed `mini` to use instead (default: on PATH at
#                              HARNESS_VERSION, else installed per job; set
#                              CHAMBER_HARNESS_CACHE_DIR to keep that install across jobs)
#   EPISODE_TIMEOUT_S          hard wall-clock limit of a mini-swe-agent episode (default 300)
#   SKYRL_PYTHON               a pre-provisioned SkyRL interpreter (fsdp + skycap extras):
#                              use its installed Chamber, falling back to this checkout
set -euo pipefail

CHAMBER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -z "${SKYRL_PYTHON:-}" ]]; then
  : "${SKYRL_DIR:?set SKYRL_DIR to a SkyRL checkout (with skycap), or SKYRL_PYTHON}"
fi

MODEL="${MODEL:-Qwen/Qwen3.5-9B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-$(basename "$MODEL")}"
TRAIN_SEEDS="${TRAIN_SEEDS:-64}"
VAL_SEEDS="${VAL_SEEDS:-8}"
NUM_PROMPTS="${NUM_PROMPTS:-8}"
GROUP_SIZE="${GROUP_SIZE:-8}"
MAX_TURNS="${MAX_TURNS:-10}"
CHUNK="${CHUNK:-8}"
MAX_HISTORY_IMAGES="${MAX_HISTORY_IMAGES:-4}"
MAX_TOKENS="${MAX_TOKENS:-1024}"
SIM_GPUS="${SIM_GPUS:-[4,5,6,7]}"
POLICY_GPUS="${POLICY_GPUS:-0,1,2,3}"
NUM_GPUS="${NUM_GPUS:-4}"
NUM_ENGINES="${NUM_ENGINES:-4}"
WORKERS="${WORKERS:-null}"
PHYSICS="${PHYSICS:-auto}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-64}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.6}"
EPOCHS="${EPOCHS:-20}"
MAX_STEPS="${MAX_STEPS:-null}"
FORMAT_PENALTY="${FORMAT_PENALTY:-0.0}"
HARNESS="${HARNESS:-direct}"
HARNESS_VERSION="${HARNESS_VERSION:-2.4.6}"
HARNESS_BIN="${HARNESS_BIN:-null}"
EPISODE_TIMEOUT_S="${EPISODE_TIMEOUT_S:-300}"
case "$HARNESS" in
  direct | mini-swe-agent) ;;
  *) echo "HARNESS must be direct or mini-swe-agent, got $HARNESS" >&2; exit 2 ;;
esac
ENGINE_INIT_KWARGS="${ENGINE_INIT_KWARGS-mm_device_do_normalize=false}"
LR="${LR:-1.0e-6}"
LOGGER="${LOGGER:-$([[ -n "${WANDB_API_KEY:-}" ]] && echo wandb || echo console)}"

EXPERIMENT="chamber-libero-$(od -An -N4 -tx1 /dev/urandom | tr -d ' \n')"
RUN_DIR="${RUN_DIR:-${RUN_ROOT:-/tmp/chamber-skyrl/runs}/$EXPERIMENT}"
DATA_DIR="$RUN_DIR/data"
mkdir -p "$RUN_DIR"

#-----------------------
# Data: one row per (task, seed)
#-----------------------
if [[ -n "${SKYRL_PYTHON:-}" ]]; then
  PREP=("$SKYRL_PYTHON")
  if ! "$SKYRL_PYTHON" -c 'import importlib.util, sys; sys.exit(importlib.util.find_spec("chamber") is None)'; then
    export PYTHONPATH="$CHAMBER_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
  fi
else
  PREP=(uv run python)
fi
INPUTS=()
if [[ -n "${TASKS:-}" || -z "${DATASET:-}" ]]; then
  read -r -a dirs <<< "${TASKS:-benchmarks/libero-spatial/spatial-0}"
  INPUTS+=(--tasks "${dirs[@]}")
fi
[[ -z "${DATASET:-}" ]] || INPUTS+=(--dataset "$DATASET")
[[ -z "${REGISTRY:-}" ]] || INPUTS+=(--registry "$REGISTRY")
[[ -z "${MAX_TASKS:-}" ]] || INPUTS+=(--max-tasks "$MAX_TASKS")
(cd "$CHAMBER_DIR" && "${PREP[@]}" examples/rl_skyrl/prepare_chamber_dataset.py \
  "${INPUTS[@]}" --train-seeds "$TRAIN_SEEDS" --val-seeds "$VAL_SEEDS" \
  --output_dir "$DATA_DIR" --format jsonl)

# A fresh local Ray cluster that sees only the policy GPUs.
export RAY_ADDRESS=local
export CUDA_VISIBLE_DEVICES="$POLICY_GPUS"
echo "==> $EXPERIMENT in $RUN_DIR (policy GPUs $POLICY_GPUS, Chamber GPUs $SIM_GPUS, harness $HARNESS)"

# Extra vLLM engine kwargs, one override each (generator.inference_engine.engine_init_kwargs.k=v).
ENGINE_KWARGS=()
for kv in $ENGINE_INIT_KWARGS; do
  ENGINE_KWARGS+=("generator.inference_engine.engine_init_kwargs.$kv")
done

if [[ -n "${SKYRL_PYTHON:-}" ]]; then
  LAUNCH=("$SKYRL_PYTHON")
else
  cd "$SKYRL_DIR"
  LAUNCH=(uv run --isolated --extra fsdp --extra skycap --with-editable "$CHAMBER_DIR" python)
fi

"${LAUNCH[@]}" "$CHAMBER_DIR/examples/rl_skyrl/main_chamber_skycap.py" \
  data.train_data="['$DATA_DIR/train.jsonl']" \
  data.val_data="['$DATA_DIR/validation.jsonl']" \
  trainer.policy.model.path="$MODEL" \
  generator.inference_engine.served_model_name="$SERVED_MODEL_NAME" \
  trainer.project_name=chamber-skycap-libero \
  trainer.run_name="$EXPERIMENT" \
  trainer.logger="$LOGGER" \
  trainer.export_path="$RUN_DIR/exports" \
  trainer.ckpt_path="$RUN_DIR/ckpts" \
  trainer.log_path="$RUN_DIR/logs" \
  trainer.ckpt_interval=-1 \
  trainer.hf_save_interval=-1 \
  trainer.resume_mode=none \
  chamber.max_turns="$MAX_TURNS" \
  chamber.chunk="$CHUNK" \
  chamber.max_history_images="$MAX_HISTORY_IMAGES" \
  chamber.max_tokens="$MAX_TOKENS" \
  chamber.temperature=1.0 \
  chamber.sim_gpus="$SIM_GPUS" \
  chamber.workers="$WORKERS" \
  chamber.physics="$PHYSICS" \
  chamber.stop_on_success=true \
  chamber.format_penalty="$FORMAT_PENALTY" \
  chamber.harness="$HARNESS" \
  chamber.harness_version="'$HARNESS_VERSION'" \
  chamber.harness_bin="$HARNESS_BIN" \
  chamber.episode_timeout_s="$EPISODE_TIMEOUT_S" \
  skycap.include_images=true \
  skycap.use_raw_content=true \
  skycap.record_dir="$RUN_DIR/skycap" \
  skycap.train_paths=all \
  generator.merge_stepwise_output=false \
  generator.step_wise_trajectories=true \
  generator.apply_overlong_filtering=true \
  generator.batched=false \
  generator.rate_limit.enabled=true \
  generator.rate_limit.max_concurrency="$MAX_CONCURRENCY" \
  generator.n_samples_per_prompt="$GROUP_SIZE" \
  generator.sampling_params.temperature=1.0 \
  generator.inference_engine.backend=vllm \
  generator.inference_engine.run_engines_locally=true \
  generator.inference_engine.num_engines="$NUM_ENGINES" \
  generator.inference_engine.tensor_parallel_size=1 \
  generator.inference_engine.gpu_memory_utilization="$GPU_MEMORY_UTILIZATION" \
  generator.inference_engine.weight_sync_backend=nccl \
  generator.inference_engine.engine_init_kwargs.max_model_len="$MAX_MODEL_LEN" \
  generator.inference_engine.engine_init_kwargs.max_num_seqs=256 \
  ${ENGINE_KWARGS[@]+"${ENGINE_KWARGS[@]}"} \
  trainer.epochs="$EPOCHS" \
  trainer.max_training_steps="$MAX_STEPS" \
  trainer.train_batch_size="$NUM_PROMPTS" \
  trainer.policy_mini_batch_size="$NUM_PROMPTS" \
  trainer.micro_forward_batch_size_per_gpu=1 \
  trainer.micro_train_batch_size_per_gpu=1 \
  trainer.eval_before_train=false \
  trainer.eval_interval=-1 \
  trainer.update_epochs_per_batch=1 \
  trainer.algorithm.advantage_estimator=grpo \
  trainer.algorithm.loss_reduction=token_mean \
  trainer.algorithm.grpo_norm_by_std=false \
  trainer.algorithm.use_kl_loss=false \
  trainer.algorithm.max_seq_len="$MAX_MODEL_LEN" \
  trainer.policy.optimizer_config.lr="$LR" \
  trainer.strategy=fsdp \
  trainer.remove_microbatch_padding=false \
  trainer.placement.colocate_all=true \
  trainer.placement.policy_num_gpus_per_node="$NUM_GPUS" \
  trainer.placement.ref_num_gpus_per_node="$NUM_GPUS" \
  "$@" 2>&1 | tee "$RUN_DIR/run.log"

echo
echo "==> done: $EXPERIMENT"
echo "    skycap records:  $RUN_DIR/skycap"
echo "    Chamber workers: $RUN_DIR/logs/chamber-workers"
