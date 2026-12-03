#!/usr/bin/env bash
#SBATCH --job-name=node-status
#SBATCH --partition=short
#SBATCH --time=00:05:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --nodelist=ganymede
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --output=/data/users/chjing/Sweep_LLM_Jobs_broker/jobs/20261203-212919-luqia-node-status-ganymede/slurm-%j.out
# Read-only: node and queue state (why neptune is unavailable). Touches nothing.
set -uo pipefail
OUT="/data/users/chjing/Sweep_LLM_Jobs_broker/jobs/20261203-212919-luqia-node-status-ganymede/results/${SLURM_JOB_ID:-manual}"
mkdir -p "${OUT}"
exec > >(tee -a "${OUT}/status.txt") 2>&1
date -Iseconds
sinfo -N -o '%N %P %T %E %H %G' 2>&1
for n in neptune ganymede uranus europa; do echo "=== $n"; scontrol show node "$n" 2>&1 | grep -E 'State=|Reason=|AllocTRES|CfgTRES'; done
echo "=== queue"; squeue -o '%i %u %j %T %M %l %R' 2>&1 | head -40
echo "=== reservations"; scontrol show reservation 2>&1 | head -30
