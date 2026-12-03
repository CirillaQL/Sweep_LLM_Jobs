#!/usr/bin/env bash
#SBATCH --job-name=cancel-r1-l2
#SBATCH --partition=short
#SBATCH --time=00:05:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --nodelist=ganymede
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --output=/data/users/chjing/Sweep_LLM_Jobs_broker/jobs/20261203-204602-luqia-cancel-r1-l2-312529-ganymede-v2/slurm-%j.out

# v2 of the cancel job (v1 313869 exited 1 after 1 s, log not synced: the name check
# probably failed). Cancel R1 L2 (Slurm 312529, r1-l2-pois). Log goes to results/ so the
# broker syncs it. The job name is read with squeue, scontrol and sacct; 312529 is
# cancelled only if one of them reports r1-l2-pois. CPU only, nothing else touched.
set -uo pipefail
TARGET=312529
EXPECT=r1-l2-pois
OUT="/data/users/chjing/Sweep_LLM_Jobs_broker/jobs/20261203-204602-luqia-cancel-r1-l2-312529-ganymede-v2/results/${SLURM_JOB_ID:-manual}"
mkdir -p "${OUT}"
exec > >(tee -a "${OUT}/cancel.log") 2>&1
echo "start=$(date -Iseconds) host=$(hostname) user=$(id -un)"
for c in squeue scontrol sacct scancel; do echo "$c: $(command -v $c || echo MISSING)"; done
echo "--- before"; squeue -u "$(id -un)" -o '%i %j %T %R' 2>&1 || true
n1=$(squeue -h -j "${TARGET}" -o '%j' 2>&1)
n2=$(scontrol show job "${TARGET}" 2>&1 | grep -o 'JobName=[^ ]*' | cut -d= -f2)
n3=$(sacct -n -X -j "${TARGET}" -o JobName%40 2>&1 | tr -d ' ')
st=$(sacct -n -X -j "${TARGET}" -o State%20 2>&1 | tr -d ' ')
echo "names: squeue='${n1}' scontrol='${n2}' sacct='${n3}' state='${st}'"
if [[ "${n1}" == "${EXPECT}" || "${n2}" == "${EXPECT}" || "${n3}" == "${EXPECT}" ]]; then
  scancel "${TARGET}"; echo "scancel rc=$?"
  sleep 5
else
  echo "no name match: not cancelling"
fi
echo "--- after"; squeue -u "$(id -un)" -o '%i %j %T %R' 2>&1 || true
sacct -n -X -j "${TARGET}" -o JobID,JobName%20,State 2>&1 || true
echo "end=$(date -Iseconds)"
