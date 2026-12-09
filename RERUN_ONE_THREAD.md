# Rerun with one CPU thread per process (Q1–Q3)

Branch: `rerun-one-cpu-thread-on-4gpus`

## Why

The 4-GPU runs in the status report used 8 CPU threads per process (`OMP_NUM_THREADS=8`
in `jobs/env.sh`). The diagnostic job (`diag_4gpu`, 4846963) showed that this caused CPU
thread contention on 4 GPUs. About 10% of steps at batches 1,024–16,384 had ~5 ms dispatch
stalls, and median latency there was inflated. With one thread per process the stalls
disappear (same job, same node, only the thread count changed).

Q1 had also only been tested on 2 GPUs: there was no α = 0 run on 4 GPUs, so the effect of
skew on 4 GPUs couldn't be measured. (The only 4-GPU No Load Balance data came from the EPLB
sweep, at α = 1 and 1.5 only, with 8 threads.)

## Changes

| File | Change |
|---|---|
| `jobs/env.sh` | `OMP_NUM_THREADS` from 8 to **1**, so **every job now uses one thread** |
| `jobs/baseline_sweep_4gpu.sbatch` | New: Q1 sweep on 4 GPUs |
| `jobs/baseline_sweep_2gpu.sbatch` | New: the same sweep on 2 GPUs, as the fair reference |
| `jobs/eplb_sweep_4gpu.sbatch` | Same experiment as before (Q2/Q3 on 4 GPUs), now with 1 thread and a 2 h time limit |

The two baseline jobs are identical except for the GPU count:

- No Load Balance (contiguous placement), synthetic Zipf routing, α ∈ {0, 0.5, 1, 1.5}
- Batches 1, 4, 16, 64, 256, 1k, 4k, 16k, 65k, **131k** (131k on 4 GPUs = the tokens per
  GPU of 65k on 2 GPUs)
- Seeds 471, 472, 473 

## Jobs and results 

The jobs run from `/work/cs-471/the-girls/cs-471-project-jassova`. `results/`
and `logs/` are in `.gitignore`, so copy them from Kuma.

| Job | ID | Log (repo root on Kuma, `logs/` locally) | Results (`results/`) | Status |
|---|---|---|---|---|
| `baseline_sweep_4gpu` | 5211536 | `baseline_sweep_4gpu_5211536.out` | `sweep_4gpu_seed{471,472,473}_5211536.csv` | Done |
| `baseline_sweep_2gpu` | 5211728 | `baseline_sweep_2gpu_5211728.out` | `sweep_2gpu_seed{471,472,473}_5211728.csv` | Done |
| `eplb_sweep_4gpu` | 5211834 | `eplb_sweep_4gpu_5211834.out` | `eplb_4gpu_{none,eplb-1.0,eplb-1.5}_seed{471,472,473}_5211834.csv` | Done |

Copy to a laptop:

```bash
scp "<user>@kuma.hpc.epfl.ch:/work/cs-471/the-girls/cs-471-project-jassova/results/sweep_[24]gpu_seed*" results/
scp "<user>@kuma.hpc.epfl.ch:/work/cs-471/the-girls/cs-471-project-jassova/baseline_sweep_[24]gpu_*.out" logs/
scp "<user>@kuma.hpc.epfl.ch:/work/cs-471/the-girls/cs-471-project-jassova/results/eplb_4gpu_*_5211834.csv" results/
scp "<user>@kuma.hpc.epfl.ch:/work/cs-471/the-girls/cs-471-project-jassova/eplb_sweep_4gpu_5211834.out" logs/
```

For the EPLB rerun, move the old 8-thread 4-GPU files out of the way, because the new
files have the same names apart from the job ID and the figures would mix them in. We should keep
the old ones because they are the evidence for the contention.

Look at the results:

```bash
python analysis/analyse_results.py results/sweep_4gpu_seed*.csv
```

## Results: Q1 on 2 and 4 GPUs (both 1 thread)

Latency relative to α = 0, mean of 3 seeds:

| Batch | 2 GPUs, α = 1.5 | 4 GPUs, α = 1.5 |
|---|---|---|
| 16 | 0.69 | 0.78 |
| 64 | 0.78 | 0.85 |
| 256–4,096 | 0.99–1.04 | 1.01–1.05 |
| 16,384 | 1.26 | 1.77 |
| 65,536 | 1.40 | 1.94 |
| 131,072 | 1.39 | 1.82 |


## Results: Q2 on 4 GPUs (1 thread)

Latency relative to No Load Balance, mean of 3 seeds:

| α | Batch | EPLB 1.0× | EPLB 1.5× |
|---|---|---|---|
| 1 | 16 | 0.98 | 1.37 |
| 1 | 1,024 | 1.01 | 1.39 |
| 1 | 16,384 | 0.72 | 0.77 |
| 1 | 65,536 | 0.65 | 0.64 |
| 1.5 | 16 | 0.94 | 1.45 |
| 1.5 | 1,024 | 0.97 | 1.35 |
| 1.5 | 16,384 | 0.63 | 0.65 |
| 1.5 | 65,536 | 0.55 | 0.54 |

- The conclusions of the status report hold, and Table 1 there (batches 16 and 65,536) is
  unchanged to within 0.01.
- Moving experts (EPLB 1.0×) is neutral at small batches (0.94–1.01) and cuts large-batch
  latency by 35–45%. At α = 1.5 token imbalance drops from 2.30 to 1.04.
- Replication (EPLB 1.5×) is 33–45% slower from batch 16 to 4,096, because each GPU runs 23
  experts instead of 15. From 16,384 it performs like 1.0×.
- Only the contended batches changed: at batch 1,024, α = 1, the seed range of EPLB 1.0× went
  from 0.78–1.06 (8 threads) to 1.00–1.03, and at 16,384 EPLB is a little more beneficial
  than the old numbers showed (EPLB 1.5×: 0.77 against 0.86 at α = 1).
- The No Load Balance rows of this job match the separate Q1 job (`baseline_sweep_4gpu`)
  within 1% at most points and 4.3% at worst, so results reproduce across jobs.

## Results: Q3 on 4 GPUs (1 thread)

R² of latency on each load measure, 18 configurations per batch (3 policies × 2 skews × 3 seeds):

| Batch | Max tokens per GPU | Max activated per GPU |
|---|---|---|
| 16–256 | 0.19–0.26 | 0.99 |
| 1,024 | 0.21 | 0.99 |
| 4,096 | 0.14 | 0.97 |
| 16,384 | 0.98 | 0.16 |
| 65,536–131,072 | 0.995–0.999 | 0.22–0.24 |

- The dips at 1,024 and 16,384 in the 8-thread run are gone. The switch between 4,096 and
  16,384 tokens is sharp, like on 2 GPUs.
- Note: from batch 256 up, activated experts per GPU are constant within each policy (15,
  or 23 with EPLB 1.5×), so the R² there comes from the difference between policies. Within
  one policy, activated experts only vary at batches 16–64, where R² is still 0.86–0.99.

## Results: what the thread count changed

- **4 GPUs:** on identical configurations (α = 1 and 1.5, No Load Balance), the old 8-thread
  runs were **11–28% slower at batches 1k–16k** and the same elsewhere. Stalled steps at
  batch 16,384 fell from 14.8% to 0%.
- **2 GPUs:** no difference. The old 8-thread sweep (job 4822355) and the new 1-thread one
  agree within 1% at batch ≥ 64 and within 3% below. So the 2-GPU results in the status
  report stand, and the 2-GPU EPLB sweep (job 4843169) doesn't need a rerun.

## Still to do Q1-Q2

- Update `analysis/report_figures.py` to plot the 4-GPU Q1 results next to the 2-GPU ones.
- Regenerate the report's Q2/Q3 figures from the new 4-GPU files. 
- Note: the Q5 replay used 8 threads on 2 GPUs (4873107) and 1 thread on 4 GPUs (4873108).
  By rerunning baseline on 2-GPUs with 1 thread we showed that the thread count does not affect the numbers, so this shouldn't matter.
