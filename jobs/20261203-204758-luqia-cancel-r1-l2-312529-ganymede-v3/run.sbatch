#!/usr/bin/env bash
#SBATCH --job-name=cancel-r1-l2
#SBATCH --partition=short
#SBATCH --time=00:05:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --nodelist=ganymede
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --output=/data/users/chjing/Sweep_LLM_Jobs_broker/jobs/20261203-204758-luqia-cancel-r1-l2-312529-ganymede-v3/slurm-%j.out

# v3: cancel R1 L2 (Slurm 312529). The broker names jobs after their directory, so the
# check expects 20261203-123629-luqia-r1-l2-static-pack-poisson-x3-4groups-slo600-100
# (v2 313873 matched the #SBATCH name and did nothing). Only 312529 is touched.
set -uo pipefail
TARGET=312529
EXPECT=20261203-123629-luqia-r1-l2-static-pack-poisson-x3-4groups-slo600-100
OUT="/data/users/chjing/Sweep_LLM_Jobs_broker/jobs/20261203-204758-luqia-cancel-r1-l2-312529-ganymede-v3/results/${SLURM_JOB_ID:-manual}"
mkdir -p "${OUT}"
exec > >(tee -a "${OUT}/cancel.log") 2>&1
echo "start=$(date -Iseconds) host=$(hostname) user=$(id -un)"
echo "--- before"; squeue -u "$(id -un)" -o '%i %j %T %R' 2>&1 || true
name=$(squeue -h -j "${TARGET}" -o '%j' 2>&1)
echo "name='${name}'"
if [[ "${name}" == "${EXPECT}" ]]; then
  scancel "${TARGET}"; echo "scancel rc=$?"
  sleep 5
else
  echo "no name match: not cancelling"; exit 1
fi
echo "--- after"; squeue -u "$(id -un)" -o '%i %j %T %R' 2>&1 || true
scontrol show job "${TARGET}" 2>&1 | grep -o 'JobState=[^ ]*' || true
echo "end=$(date -Iseconds)"
