#!/bin/bash -l
#SBATCH --job-name=eplb_sweep_4gpu
#SBATCH --account=cs471
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-node=4
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out

# eplb_sweep.sbatch on 4 GPUs, with one CPU thread per process (8 threads caused
# dispatch stalls at batches 1k-16k, see RERUN_ONE_THREAD.md). The same batches compare
# directly with the 2-GPU sweep, and batch 131072 matches the tokens per GPU of batch
# 65536 there.

source jobs/env.sh
export OMP_NUM_THREADS=1   # set here too, so the job doesn't depend on env.sh
echo "OMP_NUM_THREADS=$OMP_NUM_THREADS"

nvidia-smi topo -m

BATCHES=1,16,64,256,1024,4096,16384,65536,131072

for SEED in 471 472 473; do
    for BALANCE in none eplb-1.0 eplb-1.5; do
        torchrun --standalone --nproc_per_node=4 -m moe_bench.benchmark \
            --seed "$SEED" --balance "$BALANCE" --alphas 1,1.5 --batch-sizes "$BATCHES" \
            --output "results/eplb_4gpu_${BALANCE}_seed${SEED}_${SLURM_JOB_ID}.csv"
    done
done
