#!/usr/bin/env bash
#SBATCH --job-name=cancel-r1-l2
#SBATCH --partition=short
#SBATCH --time=00:05:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --nodelist=ganymede
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --output=/data/users/chjing/Sweep_LLM_Jobs_broker/jobs/20261203-204411-luqia-cancel-r1-l2-312529-ganymede/slurm-%j.out

# Cancel R1 L2 (Slurm 312529, r1-l2-pois, pending behind L1 on neptune+ganymede).
# L2 is replaced by the offline-limits design (reviews/R1B_OFFLINE_LIMITS_DESIGN.md).
# Only 312529 is touched, and only if its name is r1-l2-pois. L1 (312498) and L3
# (312499) stay queued. CPU only: no GPU, no clock changes.
set -uo pipefail
TARGET=312529
EXPECT=r1-l2-pois
echo "start=$(date -Iseconds) host=$(hostname) user=$(id -un)"
echo "--- before"; squeue -u "$(id -un)" -o '%i %j %T %R' || true
name=$(squeue -h -j "${TARGET}" -o '%j' 2>/dev/null)
if [[ "${name}" != "${EXPECT}" ]]; then
  echo "job ${TARGET} has name '${name}' (expected ${EXPECT}) or is gone: not cancelling"
  exit 1
fi
scancel "${TARGET}" && echo "scancel ${TARGET} ok"
sleep 5
echo "--- after"; squeue -u "$(id -un)" -o '%i %j %T %R' || true
sacct -j "${TARGET}" -X -o JobID,JobName,State -n || true
echo "end=$(date -Iseconds)"
