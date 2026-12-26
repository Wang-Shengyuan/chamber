#!/bin/bash
# Layer 1 queue (sequential, nothing else running): Harbor oracle serial + concurrent, then Chamber warm pool.
cd /opt/efe_bench
R=/opt/efe_bench/results; H=/opt/efe_bench/efe-venv/bin/harbor; PY=/opt/chamber-run/src/.venv/bin/python
MW=/opt/efe_bench/tasks/metaworldplus-assembly-i00-privileged
LMX=/opt/efe_bench/tasks/libero-max-goal-akita-black-bowl-in-wooden-cabinet-top-target-relocation-i00-privileged
hr() { label=$1; task=$2; k=$3; n=$4
  bash bin/timed.sh $label $R/layer1 -- $H run -e docker -p $task -a oracle -k $k -n $n -o $R/harbor/jobs --job-name $label -y -q
  /opt/efe_bench/efe-venv/bin/python bin/harbor_summary.py $R/harbor/jobs/$label --wall-sec $(python3 -c "import json;print(json.load(open('$R/layer1/$label.wall'))['wall_sec'])") --out $R/layer1/harbor_$label.json > /dev/null; }
for kind in ${KINDS:-mw lmx}; do
  T=$MW; [ $kind = lmx ] && T=$LMX
  [ $kind = lmx ] && $H run -e docker -p $T -a oracle -k 1 -n 1 -o $R/harbor/jobs --job-name warmup_lmx -y -q > logs/harbor_warmup_lmx.log 2>&1
  hr efe_${kind}_serial_k4 $T 4 1
  hr efe_${kind}_n8_k16 $T 16 8
  bash bin/timed.sh chamber_${kind}_w8 $R/layer1 -- $PY bin/bench_driver.py layer1 --kind $kind --out $R/layer1/chamber_$kind --episodes 16 --workers 8
done
echo QUEUE1-DONE
