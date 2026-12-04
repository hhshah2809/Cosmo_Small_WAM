# exp047: residual conditioning MLP (hidden 1024, 2 layers)

**Status:** planned
**Date:** 2026-12-04
**Builds on:** exp025 (`config.yaml` LIBERO recipe)

## Goal
Test whether widening the residual conditioning MLP (`cond_mlp`, hidden dim 1024, 2 layers vs 512 in `exp045` and 256 in `exp044`) improves LIBERO policy success and world-model rollouts over `exp025` (`cond_mlp: false`, 81.4% LIBERO).

## Changes from `config.yaml` (exp025 recipe)
- `wam.model.cond_mlp`: `false` -> `true` (residual MLP with 6 per-input `LayerNorm`s, zero-initialized final projection)
- `wam.model.cond_mlp_hidden_dim`: `512` -> `1024` (wider hidden dim ablation)
- `wam.model.cond_mlp_layers`: `2`
- `wam.train.vae_checkpoint`: `"runs/vae/best.pt"` (shared 40-task LIBERO VAE)
- `wam.train.output_dir`: `"runs/wam"` -> `"runs/exp047_cond_mlp_h1024_l2/wam"`

## Commands
```bash
mkdir -p runs/exp047_cond_mlp_h1024_l2
.venv/bin/python train_wam.py --config experiments/exp047_cond_mlp_h1024_l2/config.yaml 2>&1 | tee runs/exp047_cond_mlp_h1024_l2/wam.log
.venv-libero/bin/python eval_wam.py runs/exp047_cond_mlp_h1024_l2 --checkpoint best.pt
.venv-libero/bin/python benchmark_sim.py runs/exp047_cond_mlp_h1024_l2 --checkpoint best.pt --mode policy
```

## Model parameters
| Model | Total | Trainable | Notes |
| --- | ---: | ---: | --- |
| WAM | TBD | TBD | Fill from `runs/exp047_cond_mlp_h1024_l2/wam/run_info.json` |

## Results
Pending cloud GPU run. Compare against `exp025` (`cond_mlp: false`, LIBERO 81.4%: spatial 84.2%, goal 89.3%, long 57.8%, object 94.4%).

## Conclusion and next steps
Pending results.
