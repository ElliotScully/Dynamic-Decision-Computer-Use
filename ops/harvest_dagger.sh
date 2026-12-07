#!/bin/bash
# DAgger round <N> with model <merged dir>: harvest on 4 A10 shards, then download and merge.
#   bash ops/harvest_dagger.sh 1 checkpoints/merged/sft-f-venus [<name>, default r<N>]
set -u
cd "$(dirname "$0")/.."
N=$1; M=$2; D=${3:-r$1}; SHARDS=4
source ops/gpu_slot.sh
L=runs/evals/dagger-$D; mkdir -p $L
for i in $(seq 0 $((SHARDS-1))); do
  gpu_slot
  uv run modal run modal_app.py::script --name harvest_dagger.py --browser --gpu A10 \
    --args "--model-id $M --round $N --name $D --shard $i --shards $SHARDS --workers 6" > $L/shard$i.log 2>&1 &
  sleep 20
done
wait
mkdir -p data/dagger/$D
for i in $(seq 0 $((SHARDS-1))); do
  uv run modal volume get --force ddcu data/dagger/$D/traces_$i.jsonl data/dagger/$D/ > /dev/null 2>&1
  uv run modal volume get --force ddcu data/dagger/$D/stats_$i.json data/dagger/$D/ > /dev/null 2>&1
done
cat data/dagger/$D/traces_[0-9]*.jsonl > data/dagger/$D/traces_train.jsonl
wc -l data/dagger/$D/traces_train.jsonl; cat data/dagger/$D/stats_*.json
grep -h -E "Traceback|Error" $L/*.log | sort | uniq -c | head
