#!/usr/bin/env bash
set -e
set -o pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../../.." && pwd)"
cd "$repo_root"

if [ "$#" -gt 1 ]; then
    echo "Usage: bash $0 [expected-head]" >&2
    exit 2
fi

expected_head="${1:-0df5389b2b4fde7ff1fb038282323a403363c9eb}"
actual_head="$(git rev-parse HEAD)"
if [ "$actual_head" != "$expected_head" ]; then
    echo "Expected HEAD $expected_head, found $actual_head" >&2
    exit 1
fi

checkpoint=train_logs/physmani/diffusion_multitask-C120-B18-lr1e-4-2-H3-DT100/epoch_99999.pth
test -f "$checkpoint"
test -f instructions/rmt/rmt_instructions_v5_rldyna19task_genvel_withstr.pkl
test -f tasks/18_peract_tasks_location_bounds.json
test -d data/rmt/physmani_bench/test/beat_the_rotating_buzz/variation0/episodes

run_dir="eval_logs/r4_policy_smoke_$(date +%Y%m%d_%H%M%S)_${actual_head:0:7}"
if [ -e "$run_dir" ]; then
    echo "Run directory already exists: $run_dir" >&2
    exit 1
fi
mkdir -p "$run_dir"
printf '%s\n' "$actual_head" > "$run_dir/head.txt"
git status --short > "$run_dir/git_status.txt"
echo "RUN_DIR=$repo_root/$run_dir"

policy_pid=
world_pid=
cleanup() {
    if [ -n "$policy_pid" ]; then
        kill -- "-$policy_pid" 2>/dev/null || true
        wait "$policy_pid" 2>/dev/null || true
    fi
    if [ -n "$world_pid" ]; then
        kill -- "-$world_pid" 2>/dev/null || true
        wait "$world_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

setsid bash scripts/exp/physmani_eval/eval_sim_3dafdprf_policy_server.sh \
    0 127.0.0.1 19765 > "$run_dir/policy.log" 2>&1 &
policy_pid=$!

setsid bash scripts/exp/physmani_eval/eval_sim_3dafdprf_world_server.sh \
    0 127.0.0.1 19865 > "$run_dir/world.log" 2>&1 &
world_pid=$!

ready=0
for ((i = 0; i < 120; i++)); do
    if grep -q 'server listening' "$run_dir/policy.log" &&
       grep -q 'server listening' "$run_dir/world.log"; then
        ready=1
        break
    fi
    if ! kill -0 "$policy_pid" 2>/dev/null ||
       ! kill -0 "$world_pid" 2>/dev/null; then
        break
    fi
    sleep 1
done

if [ "$ready" -ne 1 ]; then
    echo "Server startup failed; inspect $run_dir/policy.log and $run_dir/world.log" >&2
    tail -n 20 "$run_dir/policy.log" >&2
    tail -n 20 "$run_dir/world.log" >&2
    exit 1
fi

source /opt/conda/etc/profile.d/conda.sh
conda activate 3d_diffuser_actor
export PYTHONPATH="$repo_root:$repo_root/../RLBench:$repo_root/../PyRep:${PYTHONPATH:-}"
export PHYSMANI_PROJECT_ROOT="$repo_root"
export CUDA_VISIBLE_DEVICES=0

# One variation and zero requested demos yield one episode in RLBenchEnv.
set +e
timeout -k 20s 900s xvfb-run -a python -u \
    online_evaluation_rlbench/evaluate_policy.py \
    --tasks beat_the_rotating_buzz \
    --checkpoint "$checkpoint" \
    --diffusion_timesteps 100 \
    --fps_subsampling_factor 5 \
    --lang_enhanced 0 \
    --relative_action 0 \
    --num_history 3 \
    --num_future_frames 10 \
    --test_model foresight_diffuser_actor_v6 \
    --cameras front,8,16,36 \
    --verbose 1 \
    --action_dim 8 \
    --collision_checking 0 \
    --predict_trajectory 1 \
    --embedding_dim 120 \
    --rotation_parametrization 6D \
    --single_task_gripper_loc_bounds 1 \
    --data_dir ./data/rmt/physmani_bench/test \
    --num_episodes 0 \
    --output_file "$run_dir/result.json" \
    --use_instruction 1 \
    --instructions instructions/rmt/rmt_instructions_v5_rldyna19task_genvel_withstr.pkl \
    --variations 0 \
    --max_tries 5 \
    --max_steps 20 \
    --seed 0 \
    --gripper_loc_bounds_file tasks/18_peract_tasks_location_bounds.json \
    --gripper_loc_bounds_buffer 0.08 \
    --quaternion_format xyzw \
    --interpolation_length 2 \
    --dense_interpolation 1 \
    --vis_save_dir "$run_dir/vis_evaluation" \
    --bool_future_info 1 \
    --bool_use_ground_truth_action 0 \
    --bool_expert_actioner 0 \
    --denoise_model rectified_flow \
    --num_inference_steps 10 \
    --bool_policy_server 1 \
    --bool_world_server 1 \
    --policy_server_port 19765 \
    --world_server_port 19865 \
    --bool_use_gating_and_adapter 0 \
    2>&1 | tee "$run_dir/client.log"
client_status=${PIPESTATUS[0]}
set -e

echo "CLIENT_EXIT=$client_status" | tee "$run_dir/status.txt"
if [ "$client_status" -ne 0 ]; then
    echo "SMOKE FAILED; logs: $repo_root/$run_dir" >&2
    exit "$client_status"
fi

python - "$run_dir/result.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as result_file:
    result = json.load(result_file)
if list(result) != ['beat_the_rotating_buzz']:
    raise SystemExit(f'Unexpected result tasks: {list(result)}')
PY

metric_count="$(find "$run_dir/vis_evaluation" -name metric_dict.json -type f | wc -l)"
if [ "$metric_count" -ne 1 ]; then
    echo "Expected one episode metric, found $metric_count" >&2
    exit 1
fi

echo "SMOKE COMPLETED: one episode metric and result.json in $repo_root/$run_dir"
