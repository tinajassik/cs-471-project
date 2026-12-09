#!/bin/bash -l
#SBATCH --job-name=baseline_sweep_2gpu
#SBATCH --account=cs471
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=2
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out

# Q1 on 2 GPUs with one CPU thread per process
# baseline_sweep_4gpu.sbatch and baseline_sweep_2gpu.sbatch (same skews, batches and seed) only differ in GPU count. 
# old baseline sweep used 8 threads (which caused contention on 4 GPUs)
# Submit from the repo root: sbatch jobs/baseline_sweep_2gpu.sbatch

source jobs/env.sh
export OMP_NUM_THREADS=1  
echo "OMP_NUM_THREADS=$OMP_NUM_THREADS"

nvidia-smi topo -m

BATCHES=1,4,16,64,256,1024,4096,16384,65536,131072

for SEED in 471 472 473; do
    torchrun --standalone --nproc_per_node=2 -m moe_bench.benchmark \
        --seed "$SEED" --balance none --alphas 0,0.5,1,1.5 --batch-sizes "$BATCHES" \
        --output "results/sweep_2gpu_seed${SEED}_${SLURM_JOB_ID}.csv"
done