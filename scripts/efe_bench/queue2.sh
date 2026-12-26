#!/bin/bash
# Layer 2 queue: Qwen/Qwen3.5-2B served on 5090b, reached on the VM at 127.0.0.1:18080 (SSH reverse tunnel).
# (Harbor rejects `hosted_vllm/<org>/<model>` names with two slashes, so terminus-2 uses LiteLLM`s openai/ route.)
cd /opt/efe_bench
R=/opt/efe_bench/results; H=/opt/efe_bench/efe-venv/bin/harbor; PY=/opt/chamber-run/src/.venv/bin/python
export OPENAI_API_KEY="$(cat /dev/shm/openai_key)" HOSTED_VLLM_API_KEY="$(cat /dev/shm/openai_key)"
export OPENAI_BASE_URL=http://127.0.0.1:18080/v1
MW=/opt/efe_bench/tasks/metaworldplus-assembly-i00-privileged
LMX=/opt/efe_bench/tasks/libero-max-goal-akita-black-bowl-in-wooden-cabinet-top-target-relocation-i00-privileged
for kind in ${KINDS:-mw lmx}; do
  T=$MW; [ $kind = lmx ] && T=$LMX
  [ -n "$SKIP_CHAMBER" ] || bash bin/timed.sh chamber_qwen_${kind} $R/layer2 -- $PY bin/bench_driver.py layer2 --kind $kind --out $R/layer2/chamber_$kind --episodes 16 --workers 8 --base-url $OPENAI_BASE_URL
  label=efe_qwen_terminus2_${kind}
  bash bin/timed.sh $label $R/layer2 -- $H run -e docker -p $T -a terminus-2 -m openai/Qwen/Qwen3.5-2B \
    --ak api_base=$OPENAI_BASE_URL --ak max_turns=6 --ak temperature=0 \
    --ak 'model_info={"max_input_tokens":16384,"max_output_tokens":4096,"input_cost_per_token":0,"output_cost_per_token":0}' \
    --agent-timeout-multiplier 0.1 -k ${HK:-4} -n 4 -o $R/harbor/jobs --job-name $label -y -q
  /opt/efe_bench/efe-venv/bin/python bin/harbor_summary.py $R/harbor/jobs/$label --out $R/layer2/harbor_$label.json > /dev/null
done
echo QUEUE2-DONE
