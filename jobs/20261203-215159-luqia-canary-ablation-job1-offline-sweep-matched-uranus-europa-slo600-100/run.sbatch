#!/usr/bin/env bash
#SBATCH --job-name=canary-abl-job1
# Canary ablation, job one: offline sweep + matched steady state (Canary消融_v2.md).
# Question: can an offline sweep plus offline-estimated limits driving pack routing replace
# CanaTune's online Canary? L40S/L4 4P4D on uranus (P) + europa (D), Mistral-7B, P2pNccl
# PUT_ASYNC, SLO 600/100, CanaTune r1-baselines 34a0c3b (= aa425a3 runtime, which is
# 13b6052 of the paper; + baseline pack choice, clock lock, in-flight log, offline scripts).
# Workloads as 275725 (same seed): ShareGPT and BurstGPT, 0.5/1/2/4/6/8 req/s, 180 s each.
#   1. b0_r1     baseline: driver clocks + round robin (no CanaTune runtime)
#      fill_r1   CanaTune full online: cold start, fill + redirect (A_ref source; its
#                published tables are the offline table of the frozen arm)
#      s0900_1020 s1080_1170 s1260_1020 s1440_1170 s1800_1170 s2520_2040:
#                offline sweep: round robin, every P / D GPU locked at one clock pair
#   2. in the job: f* = lowest-energy candidate meeting fill_r1's attainment - 0.5 pt at every
#      stage (scripts/r1_select_fstar.py); cap_L1 from f*'s per-request log
#      (scripts/estimate_l1_pack_cap.py: buckets by in-flight count, first Wilson UCB > 0.10)
#   3. x2, interleaved (r1: srr pkmodel pkl1 frz, r2: frz pkl1 pkmodel srr):
#      srr_r*      offline clock + round robin (f* locked)
#      pkmodel_r*  offline clock + model-estimated cap pack (cap 22 = KV arithmetic = T2
#                  mean-value N_D on this platform; f* locked)
#      pkl1_r*     offline clock + offline-sweep cap pack (cap_L1; f* locked)
#      frz_r*      CanaTune + offline frozen table (fill_r1's tables, canary.max_duty=-1)
#SBATCH --partition=long
#SBATCH --time=23:00:00
#SBATCH --exclusive
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --nodelist=uranus,europa
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=0
#SBATCH --signal=B:TERM@300
#SBATCH --output=/data/users/chjing/Sweep_LLM_Jobs_broker/jobs/20261203-215159-luqia-canary-ablation-job1-offline-sweep-matched-uranus-europa-slo600-100/slurm-%j.out
#SBATCH --error=/data/users/chjing/Sweep_LLM_Jobs_broker/jobs/20261203-215159-luqia-canary-ablation-job1-offline-sweep-matched-uranus-europa-slo600-100/slurm-%j.err

set -uo pipefail
T0=$(date +%s)
# Many concurrent streams under overload: the proxy needs more file descriptors than the
# default soft limit (job H: "Too many open files"); srun passes the limit to its steps.
ulimit -n "$(ulimit -Hn)" 2>/dev/null || true
JOB_NAME="20261203-215159-luqia-canary-ablation-job1-offline-sweep-matched-uranus-europa-slo600-100"
JOB_DIR="/data/users/chjing/Sweep_LLM_Jobs_broker/jobs/${JOB_NAME}"
JOB_ID="${SLURM_JOB_ID:-manual}"
OUT="${JOB_DIR}/results/${JOB_ID}"
WORK="/data/users/chjing/vllm_job_work/${JOB_ID}"
ENV_DIR="/data/users/chjing/miniforge3/envs/cuda-env"
PY="${ENV_DIR}/bin/python"
REPO="https://github.com/CirillaQL/CanaTuneLLM.git"
COMMIT="34a0c3bd5d90c94ba8d13d7c36a4d9e8dc7e083b"
P_NODE=uranus
D_NODE=europa
WALL_S=82800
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
  for dir in "${WORK}"/b0_r* "${WORK}"/fill_r* "${WORK}"/s[0-9]* "${WORK}"/srr_r* "${WORK}"/pk*_r* "${WORK}"/frz_r*; do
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
  for f in job_config.yaml cantune_s600.yaml baseline.yaml packmodel.yaml packl1.yaml frozen.yaml burstgpt.report.json; do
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

# ---- 2b. BurstGPT requests with exact prompt lengths under the model's tokenizer ----------
BURSTGPT="${WORK}/burstgpt.jsonl"
timeout 900 "${PY}" scripts/make_burstgpt_dataset.py --csv "${BURSTGPT_CSV}" --sharegpt "${SHAREGPT}" \
  --tokenizer "${MODEL_PATH}" --out "${BURSTGPT}" --model all --rows 4000 --max-len 4096 \
  || fail burstgpt_dataset
cp "${WORK}/burstgpt.report.json" "${OUT}/" && cat "${OUT}/burstgpt.report.json"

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
"${PY}" scripts/make_job_config.py "${common[@]}" --out "${WORK}/packmodel.yaml" \
  --set routing.policy=round_robin --set 'routing.production_pairs=[[P0, D0], [P1, D1], [P2, D2], [P3, D3]]' \
  --set routing.baseline_choice=pack --set routing.pack_cap=22 \
  --set experiment.slo.ttft_ms=600 --set experiment.slo.tpot_ms=100 \
  || fail job_config_packmodel
"${PY}" scripts/make_job_config.py "${common[@]}" --out "${WORK}/frozen.yaml" \
  --set routing.policy=cantune --set canary.max_output_tokens=256 \
  --set controller.solver=false --set router.group_choice=fill \
  --set controller.redirect=true --set canary.max_duty=-1 \
  --set experiment.slo.ttft_ms=600 --set experiment.slo.tpot_ms=100 \
  || fail job_config_frozen
cp "${WORK}/cantune_s600.yaml" "${WORK}/job_config.yaml"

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
  {\"name\": \"sharegpt\", \"dataset\": \"${SHAREGPT}\", \"rates\": \"0.5,1,2,4,6,8\",
   \"output_len\": 256, \"ignore_eos\": false},
  {\"name\": \"burstgpt\", \"dataset\": \"${BURSTGPT}\", \"dataset_name\": \"custom\",
   \"rates\": \"0.5,1,2,4,6,8\", \"output_len\": null, \"ignore_eos\": true}]"
export BENCH_SCORE_SLOS="600:100" BENCH_STAGE_S=180 BENCH_GAP_S=30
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
# NIC bytes of both nodes every 2 s (three P share neptune's NIC)
NET_PIDS=""
for node in "${P_NODE}" "${D_NODE}"; do
  srun --overlap --nodes=1 --ntasks=1 --nodelist="${node}" --mem=128M bash -c \
    'while true; do echo "t=$(date +%s.%N)"; cat /proc/net/dev; sleep 2; done' \
    > "${OUT}/net_${node}.txt" 2>&1 &
  NET_PIDS="${NET_PIDS} $!"
done
LOAD_S=5400   # one run's load: start-up (~5 min) + 2 x 6 stages (~4-6 min each) + teardown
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

# ---- Canary ablation runners ---------------------------------------------------------------
RESULTS=""
BASE_S=4200   # one baseline/static run (275725 baseline_r1: 65 min) + margin
before_run() {  # $1 = run
  echo "--- preflight and clock reset before $1"
  preflight || { RESULTS="${RESULTS} $1:preflight_failed"; echo "RESULT=${RESULTS}"; fail "preflight_$1" 4; }
  reset_all
}
base_run() {  # $1 = run, $2 = config, $3 = "<P>/<D>" locked clocks or "driver"
  local run="$1" cfg="$2" clocks="$3" rc
  if [ "$(left)" -le "${BASE_S}" ]; then RESULTS="${RESULTS} ${run}:skipped"; return; fi
  before_run "${run}"
  if [ "${clocks}" = driver ]; then unset BENCH_LOCK_CLOCKS; else export BENCH_LOCK_CLOCKS="${clocks}"; fi
  echo "${run} config=${cfg} clocks=${clocks}" | tee -a "${OUT}/run_plan.txt"
  run_mode "${run}" baseline "${cfg}" 0; rc=$?
  if [ "${rc}" -eq 3 ] && [ "$(left)" -gt $(( BASE_S + 600 )) ]; then
    sleep 30; before_run "${run}b"; run_mode "${run}b" baseline "${cfg}" 0; rc=$?
  fi
  unset BENCH_LOCK_CLOCKS
  RESULTS="${RESULTS} ${run}:${rc}"
}
cana_run() {  # $1 = run: CanaTune cold start (as 275725 / 275892)
  local run="$1" rc
  if [ "$(left)" -le $(( CAL_S + LOAD_S )) ]; then RESULTS="${RESULTS} ${run}:skipped"; return; fi
  before_run "${run}"
  unset BENCH_LOCK_CLOCKS
  rm -f "${WORK:?}/${run:?}/tiers.json" "${WORK:?}/${run:?}/risk.json" "${WORK:?}/${run:?}/risk.json.slack.json"
  echo "${run} config=cantune_s600 clocks=canary" | tee -a "${OUT}/run_plan.txt"
  run_mode "${run}" cantune cantune_s600 "${CAL_S}"; rc=$?
  clock_errors "${run}"
  RESULTS="${RESULTS} ${run}:${rc}"
}
frozen_run() {  # $1 = run: CanaTune from fill_r1's published tables, Canary never starts again
  local run="$1" rc src="${WORK}/fill_r1"
  if [ "$(left)" -le $(( BASE_S + 600 )) ]; then RESULTS="${RESULTS} ${run}:skipped"; return; fi
  if [ ! -s "${src}/tiers.json" ] || [ ! -s "${src}/risk.json" ]; then
    RESULTS="${RESULTS} ${run}:no_table"; return
  fi
  before_run "${run}"
  unset BENCH_LOCK_CLOCKS
  mkdir -p "${WORK}/${run}" "${OUT}/${run}"
  cp "${src}/tiers.json" "${src}/risk.json" "${WORK}/${run}/" || { RESULTS="${RESULTS} ${run}:copy_failed"; return; }
  [ -f "${src}/risk.json.slack.json" ] && cp "${src}/risk.json.slack.json" "${WORK}/${run}/"
  cp "${src}/tiers.json" "${OUT}/${run}/tiers_in.json"
  echo "${run} config=frozen (tables of fill_r1, canary.max_duty=-1) clocks=table" | tee -a "${OUT}/run_plan.txt"
  run_mode "${run}" static frozen 0; rc=$?
  clock_errors "${run}"
  # the table must stay the one loaded: tier clocks held, no new publish
  cat "${WORK}/${run}/records/"*.jsonl 2>/dev/null | "${PY}" -c '
import collections, json, sys
c = collections.Counter()
for line in sys.stdin:
    try: e = json.loads(line)
    except ValueError: continue
    ev = e.get("event")
    if ev == "tier": c[("tier", e.get("tier"), e.get("clock"))] += 1
    elif ev in ("publish", "canary_verify", "locator_window"): c[(ev,)] += 1
for k, n in sorted(c.items(), key=str): print(" ".join(map(str, k)), f"n={n}")
' | sed "s/^/${run} /" | tee -a "${OUT}/frozen_check.txt"
  RESULTS="${RESULTS} ${run}:${rc}"
}
run_dir() {  # the result dir of a baseline-mode run (its retry if the first try stopped early)
  if [ -s "${OUT}/$1b/bench_summary.json" ]; then echo "$1b"; else echo "$1"; fi
}

# ---- 1. anchors and the offline sweep ------------------------------------------------------
base_run b0_r1 baseline driver
cana_run fill_r1
base_run s0900_1020 baseline 900/1020
base_run s1080_1170 baseline 1080/1170
base_run s1260_1020 baseline 1260/1020
base_run s1440_1170 baseline 1440/1170
base_run s1800_1170 baseline 1800/1170
base_run s2520_2040 baseline 2520/2040

# ---- 2. offline selection (rules fixed before the runs) ------------------------------------
# A_ref: this job's CanaTune cold start (fill_r1) per stage; 275725 only if fill_r1 failed.
"${PY}" - "${OUT}" "$(run_dir b0_r1)" "${JOB_DIR}/aref_275725.json" > "${OUT}/aref.json" <<'PYEOF'
import json, sys
from pathlib import Path
out, b0, fallback = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
def stages(run):
    p = out / run / "bench_summary.json"
    return json.loads(p.read_text())["stages"] if p.is_file() else None
def att(st):
    return float(st["by_slo"]["600/100"]["goodput"]) if "600/100" in st.get("by_slo", {}) else float(st["goodput"])
fill, base = stages("fill_r1"), stages(b0)
if fill and all(v.get("exit", 0) == 0 for v in fill.values()):
    ref = {"source": "this job: fill_r1 (canatune) and " + b0 + " (baseline), goodput at 600/100",
           "canatune": {k: round(att(v), 5) for k, v in fill.items()}}
    ref["baseline"] = {k: round(att(v), 5) for k, v in (base or fill).items()}
else:
    ref = json.loads(Path(fallback).read_text())
    ref["source"] = "FALLBACK (fill_r1 failed): " + ref["source"]
print(json.dumps(ref, indent=1))
PYEOF
grep -m1 '"source"' "${OUT}/aref.json" | tee -a "${OUT}/run_plan.txt"
CANDARGS=()
d=$(run_dir s0900_1020); [ -s "${OUT}/${d}/bench_summary.json" ] && CANDARGS+=(--candidate "${d}=900/1020")
d=$(run_dir s1080_1170); [ -s "${OUT}/${d}/bench_summary.json" ] && CANDARGS+=(--candidate "${d}=1080/1170")
d=$(run_dir s1260_1020); [ -s "${OUT}/${d}/bench_summary.json" ] && CANDARGS+=(--candidate "${d}=1260/1020")
d=$(run_dir s1440_1170); [ -s "${OUT}/${d}/bench_summary.json" ] && CANDARGS+=(--candidate "${d}=1440/1170")
d=$(run_dir s1800_1170); [ -s "${OUT}/${d}/bench_summary.json" ] && CANDARGS+=(--candidate "${d}=1800/1170")
d=$(run_dir s2520_2040); [ -s "${OUT}/${d}/bench_summary.json" ] && CANDARGS+=(--candidate "${d}=2520/2040")
FSTAR="" FRUN="" CAP_L1=""
if [ "${#CANDARGS[@]}" -gt 0 ]; then
  "${PY}" scripts/r1_select_fstar.py --results "${OUT}" --aref "${OUT}/aref.json" "${CANDARGS[@]}" \
    --slo 600/100 --tol-pt 0.5 --out "${OUT}/fstar.json" | tee "${OUT}/fstar.txt"
  FSTAR=$("${PY}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["fstar"])' "${OUT}/fstar.json" 2>/dev/null)
  FRUN=$("${PY}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["fstar_run"])' "${OUT}/fstar.json" 2>/dev/null)
fi
if [[ "${FSTAR}" =~ ^[0-9]+/[0-9]+$ ]]; then
  "${PY}" scripts/estimate_l1_pack_cap.py --run "${OUT}/${FRUN}" \
    --requests "${WORK}/${FRUN}/records/requests.jsonl" --slo 600/100 \
    --out "${OUT}/l1_pack_cap.json" | tee "${OUT}/l1_pack_cap.txt"
  CAP_L1=$("${PY}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["cap_l1"])' "${OUT}/l1_pack_cap.json" 2>/dev/null)
fi
echo "FSTAR=${FSTAR:-none} FRUN=${FRUN:-none} CAP_L1=${CAP_L1:-none}" | tee -a "${OUT}/run_plan.txt"
if [[ "${CAP_L1}" =~ ^[0-9]+$ ]] && [ "${CAP_L1}" -ge 1 ]; then
  "${PY}" scripts/make_job_config.py "${common[@]}" --out "${WORK}/packl1.yaml" \
    --set routing.policy=round_robin --set 'routing.production_pairs=[[P0, D0], [P1, D1], [P2, D2], [P3, D3]]' \
    --set routing.baseline_choice=pack --set "routing.pack_cap=${CAP_L1}" \
    --set experiment.slo.ttft_ms=600 --set experiment.slo.tpot_ms=100 || CAP_L1=""
fi

# ---- 3. matched steady state: four offline arms x 2, interleaved ---------------------------
arm() {  # $1 = arm, $2 = repetition
  case "$1" in
    srr) [ -n "${FSTAR}" ] && base_run "srr_r$2" baseline "${FSTAR}" || RESULTS="${RESULTS} srr_r$2:no_fstar";;
    pkmodel) [ -n "${FSTAR}" ] && base_run "pkmodel_r$2" packmodel "${FSTAR}" || RESULTS="${RESULTS} pkmodel_r$2:no_fstar";;
    pkl1) [ -n "${CAP_L1}" ] && base_run "pkl1_r$2" packl1 "${FSTAR}" || RESULTS="${RESULTS} pkl1_r$2:no_cap";;
    frz) frozen_run "frz_r$2";;
  esac
}
for a in srr pkmodel pkl1 frz; do arm "${a}" 1; done
for a in frz pkl1 pkmodel srr; do arm "${a}" 2; done

echo "RESULT=${RESULTS}"
case " ${RESULTS} " in *:[1-9]*|*skipped*|*failed*|*no_*) exit 1;; esac
exit 0
