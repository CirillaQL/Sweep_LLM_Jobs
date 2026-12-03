#!/usr/bin/env bash
#SBATCH --job-name=cancel-r1-l1-l3
#SBATCH --partition=short
#SBATCH --time=00:05:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --nodelist=ganymede
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --output=/data/users/chjing/Sweep_LLM_Jobs_broker/jobs/20261203-214325-luqia-cancel-r1-l1-l3-ganymede/slurm-%j.out
# Cancel R1 L1 (312498) and L3 (312499), both pending; replaced by the Canary ablation
# plan v2 (job one on uranus+europa). Each id is cancelled only if its Slurm name (= the
# broker's job directory) matches. Also prints partition time limits (read-only).
set -uo pipefail
OUT="/data/users/chjing/Sweep_LLM_Jobs_broker/jobs/20261203-214325-luqia-cancel-r1-l1-l3-ganymede/results/${SLURM_JOB_ID:-manual}"
mkdir -p "${OUT}"
exec > >(tee -a "${OUT}/cancel.log") 2>&1
echo "start=$(date -Iseconds) host=$(hostname)"
declare -A EXPECT=(
  [312498]=20261203-123629-luqia-r1-l1-static-clock-selection-4groups-slo600-100
  [312499]=20261203-123629-luqia-r1-l3-static-pack-replay-uranus-europa-4groups-slo600-100
)
echo "--- before"; squeue -u "$(id -un)" -o '%i %j %T %R' 2>&1 || true
rc=0
for id in "${!EXPECT[@]}"; do
  name=$(squeue -h -j "${id}" -o '%j' 2>&1)
  if [[ "${name}" == "${EXPECT[$id]}" ]]; then scancel "${id}"; echo "scancel ${id} rc=$?"
  else echo "${id}: name '${name}' does not match: not cancelling"; rc=1; fi
done
sleep 5
echo "--- after"; squeue -u "$(id -un)" -o '%i %j %T %R' 2>&1 || true
for id in "${!EXPECT[@]}"; do scontrol show job "${id}" 2>&1 | grep -o 'JobState=[^ ]*' | sed "s/^/${id} /"; done
echo "--- partitions"; sinfo -o '%P %l %D %a' 2>&1; scontrol show partition long 2>&1 | grep -E 'MaxTime|DefaultTime'
echo "end=$(date -Iseconds)"; exit ${rc}
