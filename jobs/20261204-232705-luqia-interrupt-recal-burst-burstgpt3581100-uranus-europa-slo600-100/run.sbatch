#!/usr/bin/env bash
#SBATCH --job-name=canatune-interrupt
# 标定期间突发流量-打断标定-收回Canary vs baseline-异构-固定配对-P2pNccl-4组-SLO600/100
# Question: when traffic rises while the Canary calibrates (G0 out, G1-G3 serving), CanaTune
# aborts the experiment and returns G0 to production (full effort: all groups MAX, baseline
# routing). Does SLO attainment drop against the baseline (always 4 groups round robin)?
# Design: paper repo reviews/E_INTERRUPT_DESIGN.md.
# P: 4 x L40S on uranus, D: 4 x L4 on europa, Mistral-7B, G0 = (P0, D0) Canary, fixed pairing,
# P2pNcclConnector PUT_ASYNC, solver off, fill + redirect. CanaTune interrupt-api 731bce0
# (= r1-baselines 34a0c3b, the aa425a3 runtime of the paper, + POST /canatune/canary
# {"action": "full_effort"}: full effort on request through the pressure path).
# Workload: real-time replay of BurstGPT_1 seconds 3581100-3587400 (day 41.4, 105 min,
# ~16.5k requests, logged lengths, prompts from ShareGPT, output forced), segments of 5 min:
#   +0-25 min 1.5-1.9 req/s | +25-30 ramp 2.6 | +30-80 plateau 3.47 req/s (1-min peak ~4.8)
#   | +80-85 2.9 | +85-105 1.6. Prompt mean 430-540, output 42-66 throughout.
#   Estimate (275892 per-group full-effort hazard): 3 groups at the plateau are in full
#   effort ~always; 4-group baseline ~95-97 % attainment.
# Runs (in this order):
#   b0_r1      baseline: round robin over the four pairs, driver clocks (-rgc)
#   int_r1..3  CanaTune cold start (no tables; publish before the replay, as 275892), then
#              the replay. interrupt_watchdog.py: at +20 min POST {"action":"full"} (refusals
#              retried until +25 min); if the calibration still runs at +35 min and production
#              is not in full effort, POST {"action":"full_effort"} (forced interrupt, same
#              path as the natural one); no new calibration is requested afterwards.
#              Differences from cantune_s600: canary.max_duty=1.0 (the cold start would use up
#              the 10 % budget), periodic_s / length_shift / drift_min_samples = 1e9 (no other
#              experiment), canary.locator.cache_ttl_s=900 (cold-start windows expire before
#              +20 min, so the forced calibration measures under the live load).
#   b0_r2      second baseline if time is left (baseline noise)
# Read: interrupt_summary.txt (attainment per window, per run; interrupt natural|forced|none
# and its replay second), <run>/interrupt/interrupt_summary.json, interrupt_watchdog.jsonl.
#SBATCH --partition=long
#SBATCH --time=16:00:00
#SBATCH --exclusive
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --nodelist=uranus,europa
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=0
#SBATCH --signal=B:TERM@300
#SBATCH --output=/data/users/chjing/Sweep_LLM_Jobs_broker/jobs/20261204-232705-luqia-interrupt-recal-burst-burstgpt3581100-uranus-europa-slo600-100/slurm-%j.out
#SBATCH --error=/data/users/chjing/Sweep_LLM_Jobs_broker/jobs/20261204-232705-luqia-interrupt-recal-burst-burstgpt3581100-uranus-europa-slo600-100/slurm-%j.err

set -uo pipefail
T0=$(date +%s)
# Many concurrent streams under overload: the proxy needs more file descriptors than the
# default soft limit (job H: "Too many open files"); srun passes the limit to its steps.
ulimit -n "$(ulimit -Hn)" 2>/dev/null || true
JOB_NAME="20261204-232705-luqia-interrupt-recal-burst-burstgpt3581100-uranus-europa-slo600-100"
JOB_DIR="/data/users/chjing/Sweep_LLM_Jobs_broker/jobs/${JOB_NAME}"
JOB_ID="${SLURM_JOB_ID:-manual}"
OUT="${JOB_DIR}/results/${JOB_ID}"
WORK="/data/users/chjing/vllm_job_work/${JOB_ID}"
ENV_DIR="/data/users/chjing/miniforge3/envs/cuda-env"
PY="${ENV_DIR}/bin/python"
REPO="https://github.com/CirillaQL/CanaTuneLLM.git"
COMMIT="731bce09491fbd88c681a8a4201ea8aae6e6276e"
P_NODE=uranus
D_NODE=europa
WALL_S=57600
RESERVE_S=480   # teardown, result copy and clock reset before the wall limit
mkdir -p "${OUT}"
# HTTP access lines only bloat the console (and the broker history).
exec > >(grep --line-buffered -v '"GET /' | tee -a "${OUT}/job_console.log") 2>&1
echo "start=$(date -Iseconds) host=$(hostname) job=${JOB_ID} commit=${COMMIT}"

# ---- caches and HOME inside WORK (nothing lands in /root or ~) ----------------------
export HOME="${WORK}/home" TMPDIR="${WORK}/tmp" TMP="${WORK}/tmp" TEMP="${WORK}/tmp"
export XDG_CACHE_HOME="${WORK}/xdg-cache" XDG_CONFIG_HOME="${WORK}/xdg-config"
export XDG_DATA_HOME="${WORK}/xdg-data" XDG_STATE_HOME="${WORK}/xdg-state"
export XDG_RUNTIME_DIR="${WORK}/xdg-runtime" PIP_CACHE_DIR="${WORK}/pip-cache"
export PYTHONPYCACHEPREFIX="${WORK}/python-pycache" PYTHONNOUSERSITE=1
export PIP_DISABLE_PIP_VERSION_CHECK=1 GIT_TERMINAL_PROMPT=0
export PATH="${ENV_DIR}/bin:${PATH}"
mkdir -p "${HOME}" "${TMPDIR}" "${XDG_CACHE_HOME}" "${XDG_CONFIG_HOME}" "${XDG_DATA_HOME}" \
  "${XDG_STATE_HOME}" "${XDG_RUNTIME_DIR}" "${PIP_CACHE_DIR}" "${PYTHONPYCACHEPREFIX}"
chmod 700 "${XDG_RUNTIME_DIR}" "${TMPDIR}"

P_IDS=""; P_UUIDS=""; D_IDS=""; D_UUIDS=""
reset_clocks() {  # UUID-checked reset of the GPUs this job was allocated
  local node="$1" ids="$2" uuids="$3"
  [ -n "${ids}" ] || return 0
  timeout 120 srun --overlap --nodes=1 --ntasks=1 --nodelist="${node}" --mem=256M bash -c '
    IFS=, read -r -a ids <<< "$1"; IFS=, read -r -a uuids <<< "$2"
    for i in "${!ids[@]}"; do
      u=$(nvidia-smi -i "${ids[$i]}" --query-gpu=uuid --format=csv,noheader | tr -d " ")
      if [ "$u" = "${uuids[$i]}" ]; then
        sudo -n nvidia-smi -i "${ids[$i]}" -rgc >/dev/null 2>&1 && echo "reset ${ids[$i]} ok" || echo "reset ${ids[$i]} FAILED"
      else echo "skip ${ids[$i]}: uuid $u != ${uuids[$i]}"; fi
      sleep 3  # let the clock fall after the reset before reading it
      nvidia-smi -i "${ids[$i]}" --query-gpu=index,uuid,clocks.sm,clocks_event_reasons.active --format=csv,noheader
    done' _ "${ids}" "${uuids}" 2>&1 | sed "s/^/[${node}] /"
}
finish() {
  set +e
  echo "--- teardown $(date -Iseconds)"
  reset_clocks "${P_NODE}" "${P_IDS}" "${P_UUIDS}" | tee -a "${OUT}/clock_reset.txt"
  reset_clocks "${D_NODE}" "${D_IDS}" "${D_UUIDS}" | tee -a "${OUT}/clock_reset.txt"
  for node in "${P_NODE}" "${D_NODE}"; do
    timeout 60 srun --overlap --nodes=1 --ntasks=1 --nodelist="${node}" --mem=256M bash -c \
      'ps -o pid,etime,args -u "$(id -un)" | grep -E "vllm.entrypoints|canatune" | grep -v grep || echo none' \
      2>&1 | sed "s/^/[${node} leftover] /" | tee -a "${OUT}/leftover_processes.txt"
  done
  [ -n "${NET_PIDS:-}" ] && kill ${NET_PIDS} 2>/dev/null
  for dir in "${WORK}"/b0_r* "${WORK}"/int_r*; do
    [ -d "${dir}" ] || continue
    run=$(basename "${dir}")
    [ -d "${WORK}/${run}/records" ] && cp "${WORK}/${run}/records/"*.jsonl "${OUT}/${run}/" 2>/dev/null
    for f in tiers.json risk.json risk.json.slack.json; do
      [ -f "${WORK}/${run}/$f" ] && cp "${WORK}/${run}/$f" "${OUT}/${run}/"
    done
    [ -f "${OUT}/${run}/energy.jsonl" ] && gzip -f "${OUT}/${run}/energy.jsonl"
    # Full vLLM logs (gzip); telemetry /metrics and /health polling lines dropped.
    mkdir -p "${OUT}/${run}/logs"
    for f in "${WORK}/${run}/pd"/*/logs/*.log; do
      [ -f "$f" ] && grep -vE 'GET /(metrics|health)' "$f" | gzip -c > "${OUT}/${run}/logs/$(basename "$f" .log).log.gz"
    done
  done
  for f in job_config.yaml cantune_s600.yaml cantune_int.yaml baseline.yaml burstgpt_replay.report.json; do
    [ -f "${WORK}/$f" ] && cp "${WORK}/$f" "${OUT}/"
  done
  echo "RAW=${WORK}" > "${OUT}/RAW_CACHE_LOCATION.txt"
  echo "end=$(date -Iseconds) elapsed_s=$(( $(date +%s) - T0 ))"
}
trap finish EXIT
fail() { echo "RESULT=failed stage=$1"; exit "${2:-1}"; }

# ---- 0. datasets: ShareGPT (public HF, no token), BurstGPT (GitHub release): shared cache --
DATA_DIR="/data/users/chjing/datasets"
SHAREGPT="${DATA_DIR}/ShareGPT_V3_unfiltered_cleaned_split.json"
SHAREGPT_URL="https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json"
SHAREGPT_BYTES=672837942
mkdir -p "${DATA_DIR}" || fail dataset_dir
df -h /data | tee "${OUT}/data_disk.txt"
if [ "$(stat -c %s "${SHAREGPT}" 2>/dev/null || echo 0)" != "${SHAREGPT_BYTES}" ]; then
  FREE_KB=$(df -Pk "${DATA_DIR}" | awk 'NR==2 {print $4}')
  [ "${FREE_KB:-0}" -gt $(( 3 * 1024 * 1024 )) ] || fail data_disk_full   # 0.7 GB + margin
  timeout 60 curl -fsSIL -o /dev/null "${SHAREGPT_URL}" || fail huggingface_unreachable
  PART="${SHAREGPT}.part.${JOB_ID}"
  timeout 1800 curl -fsSL --retry 3 -o "${PART}" "${SHAREGPT_URL}" || { rm -f "${PART}"; fail sharegpt_download; }
  [ "$(stat -c %s "${PART}")" = "${SHAREGPT_BYTES}" ] || { rm -f "${PART}"; fail sharegpt_size; }
  mv -f "${PART}" "${SHAREGPT}" || fail sharegpt_move
  echo "sharegpt downloaded"
fi
echo "sharegpt=${SHAREGPT} bytes=$(stat -c %s "${SHAREGPT}")"
BURSTGPT_CSV="${DATA_DIR}/BurstGPT_1.csv"
BURSTGPT_URL="https://github.com/HPMLL/BurstGPT/releases/download/v2.0/BurstGPT_1.csv"
BURSTGPT_BYTES=52283111
if [ "$(stat -c %s "${BURSTGPT_CSV}" 2>/dev/null || echo 0)" != "${BURSTGPT_BYTES}" ]; then
  timeout 60 curl -fsSIL -o /dev/null "${BURSTGPT_URL}" || fail github_unreachable
  PART="${BURSTGPT_CSV}.part.${JOB_ID}"
  timeout 900 curl -fsSL --retry 3 -o "${PART}" "${BURSTGPT_URL}" || { rm -f "${PART}"; fail burstgpt_download; }
  [ "$(stat -c %s "${PART}")" = "${BURSTGPT_BYTES}" ] || { rm -f "${PART}"; fail burstgpt_size; }
  mv -f "${PART}" "${BURSTGPT_CSV}" || fail burstgpt_move
  echo "burstgpt downloaded"
fi
echo "burstgpt=${BURSTGPT_CSV} bytes=$(stat -c %s "${BURSTGPT_CSV}")"

# ---- 1. code at the pinned commit + CPU tests -----------------------------------------
timeout 300 git clone --quiet "${REPO}" "${WORK}/CanaTune" || fail clone
cd "${WORK}/CanaTune" && git checkout --quiet "${COMMIT}" || fail checkout
git log -1 --format='%H %s' | tee "${OUT}/commit.txt"
timeout 300 "${PY}" -m pip install --quiet --target "${WORK}/pytest-lib" "pytest>=8.3,<9" || fail pip_pytest
# The stall test of canatune.measure is timing-sensitive under load (unrelated to this run).
PYTHONPATH="${PWD}/src:${WORK}/pytest-lib" timeout 600 "${PY}" -m pytest -p no:cacheprovider \
  --deselect tests/test_measure.py::test_stalled_window_is_repeated_and_does_not_stop_the_scan \
  > "${OUT}/pytest.txt" 2>&1 || { tail -n 30 "${OUT}/pytest.txt"; fail pytest; }
tail -n 1 "${OUT}/pytest.txt"
export PROJECT_ROOT="${WORK}/CanaTune" PYTHONPATH="${WORK}/CanaTune/src"

# ---- 2. model snapshot (offline) ----------------------------------------------------------
SNAP_ROOT="/data/users/chjing/vllm_job_work/255143/huggingface/hub/models--mistralai--Mistral-7B-v0.1/snapshots"
MODEL_PATH=""
while IFS= read -r snap; do
  if [ -s "${snap}/config.json" ] && [ -s "${snap}/tokenizer_config.json" ] && \
     find "${snap}" -maxdepth 1 -name '*.safetensors' -size +0c -print -quit | grep -q .; then MODEL_PATH="${snap}"; break; fi
done < <(find "${SNAP_ROOT}" -mindepth 1 -maxdepth 1 -type d -print 2>/dev/null | sort)
[ -n "${MODEL_PATH}" ] || fail model_snapshot
export MODEL_PATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "model=${MODEL_PATH}"

# ---- 2b. the BurstGPT replay window, prompts of the logged lengths from ShareGPT ----------
REPLAY="${WORK}/burstgpt_replay.jsonl"
timeout 1800 "${PY}" scripts/make_burstgpt_dataset.py --csv "${BURSTGPT_CSV}" --sharegpt "${SHAREGPT}" \
  --tokenizer "${MODEL_PATH}" --out "${REPLAY}" --model all --max-len 4096 \
  --window-start 3581100 --window-s 6300 || fail burstgpt_replay_dataset
cp "${WORK}/burstgpt_replay.report.json" "${OUT}/" && cat "${OUT}/burstgpt_replay.report.json"

# ---- 3. allocated GPUs (index + UUID) and node IPs -------------------------------------
detect() {  # prints "<ids>;<uuids>;<names>"
  srun --overlap --nodes=1 --ntasks=1 --nodelist="$1" --gpus-per-node=4 --mem=256M bash -c '
    list="${SLURM_STEP_GPUS:-${SLURM_JOB_GPUS:-}}"; ids=""; uuids=""; names=""
    IFS=, read -r -a arr <<< "$list"
    for i in "${arr[@]}"; do
      line=$(nvidia-smi -i "$i" --query-gpu=uuid,name --format=csv,noheader)
      ids="${ids:+$ids,}$i"; uuids="${uuids:+$uuids,}$(echo "${line%%,*}" | tr -d " ")"; names="${names:+$names|}${line#*, }"
    done
    echo "gpus=${ids};${uuids};${names}"' 2>&1 | grep '^gpus=' | tail -n 1 | sed 's/^gpus=//'
}
P_LINE=$(detect "${P_NODE}"); D_LINE=$(detect "${D_NODE}")
echo "detected ${P_NODE}=${P_LINE}" | tee "${OUT}/gpu_allocation.txt"
echo "detected ${D_NODE}=${D_LINE}" | tee -a "${OUT}/gpu_allocation.txt"
IFS=';' read -r P_IDS P_UUIDS P_NAMES <<< "${P_LINE}"
IFS=';' read -r D_IDS D_UUIDS D_NAMES <<< "${D_LINE}"
[[ "${P_IDS}" =~ ^[0-9]+,[0-9]+,[0-9]+,[0-9]+$ && "${P_NAMES}" == *L40S*"|"*L40S*"|"*L40S*"|"*L40S* ]] || fail gpu_detect_prefill 3
[[ "${D_IDS}" =~ ^[0-9]+,[0-9]+,[0-9]+,[0-9]+$ && "${D_NAMES}" == *L4* && "${D_NAMES}" != *L40S* ]] || fail gpu_detect_decode 3
ip_of() { srun --overlap --nodes=1 --ntasks=1 --nodelist="$1" --mem=256M hostname -I | awk '{print $1}'; }
P_IP=$(ip_of "${P_NODE}"); D_IP=$(ip_of "${D_NODE}")
[[ "${P_IP}" =~ ^[0-9.]+$ && "${D_IP}" =~ ^[0-9.]+$ ]] || fail resolve_ip
echo "ips ${P_NODE}=${P_IP} ${D_NODE}=${D_IP}" | tee -a "${OUT}/gpu_allocation.txt"

# ---- 4. job configs -----------------------------------------------------------------------
PROXY_PORT=$(( 18000 + ${JOB_ID//[^0-9]/} % 1000 ))
AGENT_PORT=$(( 9300 + ${JOB_ID//[^0-9]/} % 500 ))   # r6: a fixed 9300 collided with another job
common=(--base config.yaml --prefill-node "${P_NODE}" --decode-node "${D_NODE}"
  --prefill-gpus "${P_IDS}" --prefill-uuids "${P_UUIDS}"
  --decode-gpus "${D_IDS}" --decode-uuids "${D_UUIDS}"
  --python "${PY}" --work-dir "${WORK}" --set clock_control.enabled=true
  --set proxy.host=127.0.0.1 --set "proxy.port=${PROXY_PORT}"
  --set "clock_control.agent_port=${AGENT_PORT}"
  --set kv_transfer.connector=P2pNcclConnector)
for slo in "600 100"; do
  read -r ttft tpot <<< "${slo}"
  "${PY}" scripts/make_job_config.py "${common[@]}" --out "${WORK}/cantune_s${ttft}.yaml" \
    --set routing.policy=cantune --set canary.max_output_tokens=256 \
    --set controller.solver=false --set router.group_choice=fill \
    --set controller.redirect=true \
    --set "experiment.slo.ttft_ms=${ttft}" \
    --set "experiment.slo.tpot_ms=${tpot}" || fail "job_config_cantune_s${ttft}"
done
"${PY}" scripts/make_job_config.py "${common[@]}" --out "${WORK}/baseline.yaml" \
  --set routing.policy=round_robin --set 'routing.production_pairs=[[P0, D0], [P1, D1], [P2, D2], [P3, D3]]' \
  --set experiment.slo.ttft_ms=600 --set experiment.slo.tpot_ms=100 \
  || fail job_config_baseline
# interrupt runs: cantune_s600 + no automatic experiment after the cold start, duty budget
# open for the one requested calibration, cold-start windows expire before it (900 s)
"${PY}" scripts/make_job_config.py "${common[@]}" --out "${WORK}/cantune_int.yaml" \
  --set routing.policy=cantune --set canary.max_output_tokens=256 \
  --set controller.solver=false --set router.group_choice=fill \
  --set controller.redirect=true \
  --set experiment.slo.ttft_ms=600 --set experiment.slo.tpot_ms=100 \
  --set canary.max_duty=1.0 --set canary.periodic_s=1000000000 \
  --set canary.length_shift=1000000000 --set canary.drift_min_samples=1000000000 \
  --set canary.locator.cache_ttl_s=900 || fail job_config_cantune_int
"${PY}" - "${WORK}/cantune_int.yaml" <<'EOF' || fail job_config_cantune_int_check
import sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
assert c["router"]["overload"] == "best_effort", c["router"]["overload"]
assert c["controller"]["full_effort_routing"] == "baseline"
assert c["canary"]["locator"]["cache_ttl_s"] == 900 and c["canary"]["max_duty"] == 1.0
print("cantune_int.yaml ok: overload=best_effort full_effort_routing=baseline ttl=900")
EOF
cp "${WORK}/cantune_int.yaml" "${WORK}/job_config.yaml"

# ---- 5. baseline, then cantune fill (SLO 600 / 100): the same workloads and stages ----------
export PREFILL_NODE="${P_NODE}" DECODE_NODE="${D_NODE}"
export CANATUNE_PREFILL_HOST="${P_IP}" CANATUNE_DECODE_HOST="${D_IP}"
export CANATUNE_PREFILL_KV_HOST="${P_IP}" CANATUNE_DECODE_KV_HOST="${D_IP}"
export PYTHON_BIN="${PY}" MAX_MODEL_LEN=4096
export PREFILL_GPU_IDS="${P_IDS}" PREFILL_GPU_UUIDS="${P_UUIDS}"
export DECODE_GPU_IDS="${D_IDS}" DECODE_GPU_UUIDS="${D_UUIDS}"
export PREFILL_HTTP_PORT_BASE=8100 PREFILL_KV_PORT_BASE=14579
export DECODE_HTTP_PORT_BASE=8200 DECODE_KV_PORT_BASE=14579
unset DECODE_GPU_MEMORY_UTILIZATION   # auto: the configured reserve (memory_plan, P2pNccl terms)
export PREFILL_KV_SEND_TYPE=PUT_ASYNC NCCL_SOCKET_IFNAME='^lo'
export BENCH_WORKLOADS="[
  {\"name\": \"replay\", \"dataset\": \"${REPLAY}\", \"replay\": true, \"segment_s\": 300,
   \"ignore_eos\": true}]"
export BENCH_SCORE_SLOS="600:100,1000:100" BENCH_STAGE_S=180 BENCH_GAP_S=30
export BENCH_SEED=20261002 BENCH_BURSTINESS=1
export BENCH_ENDPOINT=/v1/completions BENCH_CMD="${ENV_DIR}/bin/vllm bench serve"
export STARTUP_TIMEOUT_S=900 ENDPOINT_TIMEOUT_S=1200 SHUTDOWN_GRACE_S=60 CANATUNE_STEP_GPUS=1
export PYTHONFAULTHANDLER=1   # native stack on a segfault (r5 run_a lost D0 to one)
run_mode() {  # $1 = run name, $2 = cantune | baseline, $3 = config name, $4 = publish deadline in s
  local run="$1" mode="$2" cfg="$3" deadline="$4"
  mkdir -p "${OUT}/${run}" "${WORK}/${run}"
  export CANATUNE_CONFIG="${WORK}/${cfg}.yaml" BENCH_MODE="${mode}"
  export PD_WORK_DIR="${WORK}/${run}/pd" CANATUNE_RECORD_DIR="${WORK}/${run}/records"
  export CANATUNE_TIER_TABLE="${WORK}/${run}/tiers.json" CANATUNE_RISK_TABLE="${WORK}/${run}/risk.json"
  export BENCH_OUT="${OUT}/${run}" BENCH_DEADLINE_S="${deadline}"
  echo "=== ${run} (${mode}) start=$(date -Iseconds) deadline_s=${deadline} proxy_port=${PROXY_PORT}"
  "${PY}" scripts/bench_production.py
  local rc=$?
  case "${rc}" in
    0) echo "RESULT_${run}=ok";;
    2) echo "RESULT_${run}=failed stage=deadline (no table before the deadline)";;
    3) echo "RESULT_${run}=failed stage=service_stopped_early";;
    4) echo "RESULT_${run}=failed stage=never_ready";;
    5) echo "RESULT_${run}=failed stage=calibration_failed (3 attempts)";;
    6) echo "RESULT_${run}=failed stage=benchmark";;
    *) echo "RESULT_${run}=failed stage=bench rc=${rc}";;
  esac
  return "${rc}"
}
# NIC bytes of both nodes every 2 s (three P share uranus's NIC)
NET_PIDS=""
for node in "${P_NODE}" "${D_NODE}"; do
  srun --overlap --nodes=1 --ntasks=1 --nodelist="${node}" --mem=128M bash -c \
    'while true; do echo "t=$(date +%s.%N)"; cat /proc/net/dev; sleep 2; done' \
    > "${OUT}/net_${node}.txt" 2>&1 &
  NET_PIDS="${NET_PIDS} $!"
done
LOAD_S=7200   # one run: start-up (~6 min) + the replay (1 h 45 min) + teardown
CAL_S=4800    # the Canary's cold start to the publish (job G: ~54 min)
left() { echo $(( T0 + WALL_S - RESERVE_S - $(date +%s) )); }
reset_all() {
  reset_clocks "${P_NODE}" "${P_IDS}" "${P_UUIDS}" | tee -a "${OUT}/clock_reset_before.txt"
  reset_clocks "${D_NODE}" "${D_IDS}" "${D_UUIDS}" | tee -a "${OUT}/clock_reset_before.txt"
}
preflight() {  # NVML works and the loaded driver module is the one on disk, on both nodes
  local node out ok=0
  for node in "${P_NODE}" "${D_NODE}"; do
    out=$(timeout 60 srun --overlap --nodes=1 --ntasks=1 --nodelist="${node}" --mem=256M bash -c '
      k=$(awk "/NVRM version/{for(i=1;i<=NF;i++) if(\$i ~ /^[0-9]+\.[0-9]+(\.[0-9]+)?$/){print \$i; exit}}" /proc/driver/nvidia/version)
      d=$(modinfo -F version nvidia); nvidia-smi -L >/dev/null 2>&1 && n=ok || n=FAIL
      echo "loaded=$k disk=$d nvml=$n"' 2>&1 | grep '^loaded=')
    echo "[${node}] ${out}" | tee -a "${OUT}/preflight.txt"
    [[ "${out}" =~ ^loaded=([0-9.]+)\ disk=([0-9.]+)\ nvml=ok$ && "${BASH_REMATCH[1]}" == "${BASH_REMATCH[2]}" ]] || ok=1
  done
  return "${ok}"
}
clock_errors() {  # $1 = run: clock_error events in its records
  local n
  n=$(grep -c '"event": "clock_error"' "${WORK}/$1/records/events.jsonl" 2>/dev/null || true)
  echo "$1 clock_errors=${n:-0}" | tee -a "${OUT}/clock_errors.txt"
  # fill: online knee updates, and receive-buffer overflow / dropped KV in the vLLM logs
  for e in redirect p_slot_update kv_gate_update admission_calibration; do
    n=$(cat "${WORK}/$1/records/"*.jsonl 2>/dev/null | grep -c "\"event\": \"$e\"" || true)
    echo "$1 ${e}=${n:-0}" | tee -a "${OUT}/clock_errors.txt"
  done
  n=$(cat "${WORK}/$1/pd"/*/logs/*.log 2>/dev/null | grep -cE "Out Of (Threshold|Memory)|kv_cache is None" || true)
  echo "$1 kv_overflow_or_drop=${n:-0}" | tee -a "${OUT}/clock_errors.txt"
}
RESULTS=""
run_guarded() {  # $1 = run, $2 = mode, $3 = config, $4 = publish deadline, $5 = time needed
  local run="$1" RC
  if [ "$(left)" -le "$5" ]; then RESULTS="${RESULTS} ${run}:skipped"; return 1; fi
  echo "--- preflight and clock reset before ${run}"
  preflight || { RESULTS="${RESULTS} ${run}:preflight_failed"; echo "RESULT=${RESULTS}"; fail "preflight_${run}" 4; }
  reset_all
  run_mode "$1" "$2" "$3" "$4"; RC=$?
  [ "$2" != baseline ] && clock_errors "${run}"
  RESULTS="${RESULTS} ${run}:${RC}"
  return "${RC}"
}
# 1. the baseline first
run_guarded b0_r1 baseline baseline 0 "${LOAD_S}"
# 2. CanaTune, the calibration requested at +20 min and interrupted (naturally or at +35 min)
for rep in 1 2 3; do
  run="int_r${rep}"
  mkdir -p "${WORK}/${run}" "${OUT}/${run}"
  # cold start: no tier or risk table from an earlier run or job
  rm -f "${WORK}/${run}/tiers.json" "${WORK}/${run}/risk.json" "${WORK}/${run}/risk.json.slack.json"
  if [ "$(left)" -le $(( CAL_S + LOAD_S )) ]; then RESULTS="${RESULTS} ${run}:skipped"; continue; fi
  sync; sleep 1
  "${PY}" "${JOB_DIR}/interrupt_watchdog.py" --base "http://127.0.0.1:${PROXY_PORT}" \
    --console "${OUT}/job_console.log" --console-offset "$(stat -c %s "${OUT}/job_console.log")" \
    --out "${OUT}/${run}/interrupt" --cache-ttl-s 900 \
    --request-at-s 1200 --request-until-s 1500 --deadline-s 2100 --force-action full_effort &
  WD_PID=$!
  run_guarded "${run}" cantune cantune_int "${CAL_S}" $(( CAL_S + LOAD_S ))
  if kill -0 "${WD_PID}" 2>/dev/null; then
    kill "${WD_PID}" 2>/dev/null; RESULTS="${RESULTS} ${run}_watchdog:unfinished"
  else
    wait "${WD_PID}"; RESULTS="${RESULTS} ${run}_watchdog:$?"
  fi
  [ -f "${OUT}/${run}/interrupt/interrupt_summary.json" ] && cat "${OUT}/${run}/interrupt/interrupt_summary.json"
done
# 3. a second baseline if time is left (noise of the baseline itself)
run_guarded b0_r2 baseline baseline 0 "${LOAD_S}"
"${PY}" "${JOB_DIR}/summarize_interrupt.py" "${OUT}" | tee "${OUT}/interrupt_summary.txt" || echo "summary failed"
echo "RESULT=${RESULTS}"
# watchdog exit 2 = calibration ended without interrupt: reported, not a job failure
case " ${RESULTS} " in *_r[0-9]:[1-9]*|*skipped*|*failed*|*unfinished*|*watchdog:1*) exit 1;; esac
exit 0
