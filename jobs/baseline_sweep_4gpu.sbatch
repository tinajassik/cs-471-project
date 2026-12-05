#!/bin/bash -l
#SBATCH --job-name=baseline_sweep_4gpu
#SBATCH --account=cs471
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-node=4
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out

# Q1 on 4 GPUs: the baseline_sweep.sbatch skew sweep (No Load Balance) with one CPU
# thread per process, which removes the dispatch stalls the 8-thread 4-GPU runs had.
# Batch 131072 matches the tokens per GPU of batch 65536 on 2 GPUs.
# Submit from the repo root: sbatch jobs/baseline_sweep_4gpu.sbatch

source jobs/env.sh
export OMP_NUM_THREADS=1   # set here too, so this job doesn't depend on env.sh
echo "OMP_NUM_THREADS=$OMP_NUM_THREADS"

nvidia-smi topo -m

BATCHES=1,4,16,64,256,1024,4096,16384,65536,131072

for SEED in 471 472 473; do
    torchrun --standalone --nproc_per_node=4 -m moe_bench.benchmark \
        --seed "$SEED" --balance none --alphas 0,0.5,1,1.5 --batch-sizes "$BATCHES" \
        --output "results/sweep_4gpu_seed${SEED}_${SLURM_JOB_ID}.csv"
done
