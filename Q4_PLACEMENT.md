# Q4: placement of hot experts

Branch: `q4-expert-placement`

| `--balance` | Placement |
|---|---|
| `spread-hot` | New. Experts are sorted by measured load and dealt out in snake order (GPU 0, 1, …, W-1, then W-1, …, 0, …), so every GPU gets an equal mix of hot and cold experts. This is the reference. |
| `none` | Contiguous, as before (experts 0–29 on GPU 0, …). Since the seed shuffles which experts are hot, this is a random placement. |
| `concentrated-hot` | The hottest 60/W experts on GPU 0, the next on GPU 1, and so on. The worst case. |
| `eplb-1.0` | EPLB without replicas, as before: the balanced reference. |


## Jobs

| Job | ID | Log | Results (`results/`) | Status |
|---|---|---|---|---|
| `q4_placement_2gpu` | 5214412 | `q4_placement_2gpu_5214412.out` | `q4_2gpu_{spread-hot,none,concentrated-hot,eplb-1.0}_seed{471,472,473}_5214412.csv`, smoke runs `q4_smoke_2gpu_*_5214412.csv` | Done |
| `q4_placement_4gpu` | 5215057 | `q4_placement_4gpu_5215057.out` | `q4_4gpu_{…}_seed{471,472,473}_5215057.csv`, smoke runs `q4_smoke_4gpu_*_5215057.csv` | Done |


```bash
scp "<user>@kuma.hpc.epfl.ch:/work/cs-471/the-girls/cs-471-project-jassova/results/q4_*" results/
scp "<user>@kuma.hpc.epfl.ch:/work/cs-471/the-girls/cs-471-project-jassova/q4_placement_*.out" logs/
```