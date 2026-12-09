#!/bin/bash -l
#SBATCH --job-name=q4_placement_2gpu
#SBATCH --account=cs471
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=2
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out

# Q4: placement of hot experts under fixed routing. One copy per expert in every policy:
# spread-hot (hot experts dealt evenly), none (contiguous), concentrated-hot (hot experts
# all on GPU 0), and eplb-1.0 as the balanced reference. alpha 0 is the control.
# Submit from the repo root: sbatch jobs/q4_placement_2gpu.sbatch

source jobs/env.sh
export OMP_NUM_THREADS=1   
echo "OMP_NUM_THREADS=$OMP_NUM_THREADS"

nvidia-smi topo -m

# correctness check of the new placements first
for BALANCE in spread-hot concentrated-hot; do
    torchrun --standalone --nproc_per_node=2 -m moe_bench.benchmark \
        --balance "$BALANCE" --alphas 0,1.5 --batch-sizes 1,64,1024 --warmup 1 --steps 3 --verify \
        --output "results/q4_smoke_2gpu_${BALANCE}_${SLURM_JOB_ID}.csv" || exit 1
done

BATCHES=1,4,16,64,256,1024,4096,16384,65536,131072

for SEED in 471 472 473; do
    for BALANCE in spread-hot none concentrated-hot eplb-1.0; do
        torchrun --standalone --nproc_per_node=2 -m moe_bench.benchmark \
            --seed "$SEED" --balance "$BALANCE" --alphas 0,1,1.5 --batch-sizes "$BATCHES" \
            --output "results/q4_2gpu_${BALANCE}_seed${SEED}_${SLURM_JOB_ID}.csv"
    done
done