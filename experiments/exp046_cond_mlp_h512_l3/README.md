# exp046: residual conditioning MLP (hidden 512, 3 layers)

**Status:** planned
**Date:** 2026-12-04
**Builds on:** exp025 (`config.yaml` LIBERO recipe)

## Goal
Test whether increasing the depth of the residual conditioning MLP (`cond_mlp`, hidden dim 512, 3 layers vs 2 layers in `exp045`) improves LIBERO policy success and world-model rollouts over `exp025` (`cond_mlp: false`, 81.4% LIBERO).

## Changes from `config.yaml` (exp025 recipe)
- `wam.model.cond_mlp`: `false` -> `true` (residual MLP with 6 per-input `LayerNorm`s, zero-initialized final projection)
- `wam.model.cond_mlp_hidden_dim`: `512`
- `wam.model.cond_mlp_layers`: `2` -> `3` (deeper MLP ablation)
- `wam.train.vae_checkpoint`: `"runs/vae/best.pt"` (shared 40-task LIBERO VAE)
- `wam.train.output_dir`: `"runs/wam"` -> `"runs/exp046_cond_mlp_h512_l3/wam"`

## Commands
```bash
mkdir -p runs/exp046_cond_mlp_h512_l3
.venv/bin/python train_wam.py --config experiments/exp046_cond_mlp_h512_l3/config.yaml 2>&1 | tee runs/exp046_cond_mlp_h512_l3/wam.log
.venv-libero/bin/python eval_wam.py runs/exp046_cond_mlp_h512_l3 --checkpoint best.pt
.venv-libero/bin/python benchmark_sim.py runs/exp046_cond_mlp_h512_l3 --checkpoint best.pt --mode policy
```

## Model parameters
| Model | Total | Trainable | Notes |
| --- | ---: | ---: | --- |
| WAM | TBD | TBD | Fill from `runs/exp046_cond_mlp_h512_l3/wam/run_info.json` |

## Results
Pending cloud GPU run. Compare against `exp025` (`cond_mlp: false`, LIBERO 81.4%: spatial 84.2%, goal 89.3%, long 57.8%, object 94.4%).

## Conclusion and next steps
Pending results.
