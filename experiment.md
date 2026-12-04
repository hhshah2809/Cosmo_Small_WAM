# Experiments

How we run, record and compare experiments. `config.yaml` is the base template and is
never edited for an experiment; each experiment gets its own copy.

## Layout

```text
experiments/expNNN_<short_name>/
    config.yaml   # copy of config.yaml with this experiment's changes (committed)
    README.md     # goal, changes, commands, parameter counts, results, conclusion (committed)
runs/expNNN_<short_name>/
    vae/, wm/, ...  # checkpoints, TensorBoard logs, preview images, run_info.json (gitignored)
    vae.log, wm.log # console output
```

## Starting a new experiment

1. Pick the next number and a short name, e.g. `exp002_wm_history8`.
2. Copy the base config (or a previous experiment's config when building on it):
   ```bash
   mkdir -p experiments/exp002_wm_history8
   cp config.yaml experiments/exp002_wm_history8/config.yaml
   ```
3. Edit only the copy. Mark every changed line with `# EXP: <reason or old value>` and
   point every `output_dir` (and `vae_checkpoint`, if the VAE is trained in this
   experiment) at `runs/expNNN_<short_name>/...`, so no run overwrites another.
4. Write `README.md` from the template below before training: the goal and the
   changes should be fixed before the results are known.
5. Train with `--config experiments/expNNN_<short_name>/config.yaml`, saving console
   output into the run folder (see exp001 for the commands). Use `set -o pipefail`
   when piping through `tee`, so a failed stage stops the stages after it.
   Look at the first epochs' preview images before leaving a long run unattended.
6. Fill in parameter counts, results and the conclusion. Add a row to the index below.
7. Commit the experiment folder together with any code changes it needed.

Use `--max-batches` with an output directory outside `runs/expNNN_*` for smoke tests;
only full runs belong in an experiment's run folder.

## What every run records automatically

- `run_info.json` in each output directory: start time, exact command, config path, git
  commit, whether the working tree had uncommitted changes, and parameter counts per
  top-level module (total and trainable). The same information and the full config are
  in TensorBoard under the **Text** tab.
- Checkpoints (`best.pt`, `last.pt`) contain the config and the parameter counts.
- TensorBoard scalars and images:
  - VAE: loss, MSE and KL for train/val; learning rate; reconstructions of four fixed
    train frames and four validation frames (original left, reconstruction right).
  - WAM: v-prediction losses (total, frame, action, state) for train/val/test; every
    `preview_every` epochs, sampled metrics on fixed val/test windows (`eval_val/*`,
    `eval_test/*`): action MSE per mode vs repeat-last, next-state MSE vs keep-current,
    latent MSE vs copy-last, and a preview image (last frame | target | prediction).
    `best.pt` is the epoch with the lowest sampled val policy action MSE. Evaluation and
    checkpoints use the EMA weights.

Evaluate after training (all write into `runs/expNNN_<short_name>/wam/`):

```bash
.venv/bin/python eval_wam.py runs/expNNN_<short_name>        # offline: rollouts + action error
.venv/bin/python eval_sim.py runs/expNNN_<short_name> --task <task folder>   # LIBERO closed loop
.venv/bin/python eval_dream.py runs/expNNN_<short_name> --task <task folder> --replan 8   # dream vs simulator
.venv/bin/python benchmark_sim.py runs/expNNN_<short_name>   # full LIBERO benchmark
```

Report the relevant tables (rollout error at steps 1/5/10/20/50, dream error and validity,
success rates) in the experiment README.

View one experiment, or compare several, with:

```bash
.venv/bin/tensorboard --logdir runs/exp001_libero_bowl_vae_wm
.venv/bin/tensorboard --logdir runs   # all experiments side by side
```

If `git_dirty` is true in `run_info.json`, the run used uncommitted code; note what in
the experiment README, or commit first.

## Experiment README template

```markdown
# expNNN: <title>

**Status:** planned | running | done | abandoned
**Date:** YYYY-MM-DD
**Builds on:** expMMM (or the base config)

## Goal
What question does this answer? What result do you expect?

## Changes from <base config | expMMM>
- `section.key`: old -> new (why)

## Commands
(exact commands, in order)

## Model parameters
| Model | Total | Trainable | Notes |

## Results
Final and best metrics, with the epoch. Note what the preview images show.

## Conclusion and next steps
```

## Code versions

After exp025 the code was slimmed down to the current recipe (`config.yaml`). Options and
scripts used only by earlier experiments were removed: the pre-WAM world model, the DiT
baseline, random play, self-forcing, stacked history, task-ID conditioning, and others.
Experiments exp001-exp025 run with the code at the git tag `pre-cleanup`; their configs in
`experiments/` refer to that version.

## Index

| ID | Name | Status | Goal | Key result |
| --- | --- | --- | --- | --- |
| exp001 | [libero_bowl_vae_wm](experiments/exp001_libero_bowl_vae_wm/README.md) | abandoned | VAE then world model on one LIBERO task | VAE collapsed to the prior at beta 0.001 (effective β≈197) |
| exp002 | [libero_bowl_vae_beta1e-6](experiments/exp002_libero_bowl_vae_beta1e-6/README.md) | done | exp001 with VAE beta 1e-6 | VAE OK (val MSE 0.0044); WM samples are noise: sampled latents are ~pure noise (3/64 channels active) |
| exp003 | [libero_bowl_wm_mean_latents](experiments/exp003_libero_bowl_wm_mean_latents/README.md) | done | WM on posterior-mean latents, exp002 VAE | Val noise MSE 0.063; beats copy-last up to t≈200, but epsilon prediction diverges at high t, so samples are noise |
| exp004 | [libero_bowl_vae50_wm50](experiments/exp004_libero_bowl_vae50_wm50/README.md) | done | VAE 50 epochs, then WM 50 epochs | VAE val MSE 0.0024 (arm visible); WM val noise MSE 0.087, samples still diverge at high t |
| exp005 | [libero_bowl_wm50m_sintime](experiments/exp005_libero_bowl_wm50m_sintime/README.md) | done | 48.6M WM + sinusoidal timestep embedding, exp004 VAE | Sampling no longer diverges; scenes recognisable. 256-window pixel MSE 0.0020 vs copy-last 0.0007 (best.pt) |
| exp006 | [libero_bowl_wm50m_ema](experiments/exp006_libero_bowl_wm50m_ema/README.md) | done | exp005 + EMA weights (decay 0.999) | Stable, clean samples; val noise MSE 0.0172; 256-window pixel MSE 0.00127 vs copy-last 0.00070 |
| exp007 | [libero_bowl_vae41m_wm100](experiments/exp007_libero_bowl_vae41m_wm100/README.md) | done | 41.4M VAE × 100 epochs, then exp006 WM × 100 epochs | VAE overfits (val MSE 0.0043 vs exp004 0.0024). WM beats copy-last in latents (0.104 vs 0.122); vs real frames 0.00477, worse than exp006's 0.00365 |
| exp008 | [vae_all_tasks_wm_bowl](experiments/exp008_vae_all_tasks_wm_bowl/README.md) | done | exp007 with the VAE trained on all 40 tasks; WM still task 10 | VAE val MSE 0.00056 (sharp); WM beats real copy-last one step ahead (0.00124 vs 0.00209), but closed-loop rollouts diverge after ~3 steps (0.142 vs 0.009 at step 20) |
| exp009 | [wm_history_noise](experiments/exp009_wm_history_noise/README.md) | done | exp008 WM + history noise augmentation (max 0.7, infer 0.1) | Needs x0 clamping to show; then best rollouts so far (step 10: 0.018 vs exp008 0.034), still far behind copy-last (0.008); arm fades |
| exp010 | [wm_history_dropout](experiments/exp010_wm_history_dropout/README.md) | done | exp008 WM + history frame dropout (p 0.2) | Worse than exp008 one-step and in rollouts; drop it |
| exp011 | [wm_vpred_history_noise](experiments/exp011_wm_vpred_history_noise/README.md) | done | exp009 + v-prediction (history noise at inference 0) | **Rollouts beat copy-last at every step to 50** (step 10: 0.0020 vs 0.0081); one-step 0.00076 vs real; no blow-up |
| exp012 | [wam_joint_diffusion](experiments/exp012_wam_joint_diffusion/README.md) | done | World-action model: joint diffusion of next frame, next state and 8-action chunk | **LIBERO sim success 94% (policy) / 98% (joint) over 50 episodes**; rollouts (own state fed back) beat copy-last, ~1.4× worse than exp011; state head 6× better than keeping state; policy chunk MSE 0.036 vs repeat-last 0.106 |
| exp013 | [wam_all_tasks_language](experiments/exp013_wam_all_tasks_language/README.md) | done | WAM on 36 LIBERO tasks with language conditioning; 4 held-out tasks + held-out episodes | **LIBERO benchmark 68.3% on 36 training tasks** (object 94 / goal 72 / spatial 58 / long 49); task 10 98%; **held-out tasks 0%** (does a related training task on the wrong object) |
| exp014 | [wam_play_data](experiments/exp014_wam_play_data/README.md) | done | exp013 + goal-directed play in 36 training scenes (world-model mode only) | No dream improvement (replay success 65/50/40/0% vs 65/75/65/10%); arm still fades by ~step 20; points to compounding error, not coverage |
| exp015 | [wam_history8](experiments/exp015_wam_history8/README.md) | done | exp013 with a 8-frame history | Confounded by out-of-distribution start (7 zero past actions): dreams 0-5% valid, task 10 closed loop 70% |
| exp016 | [wam_history16](experiments/exp016_wam_history16/README.md) | done | exp013 with a 16-frame history | Confounded by out-of-distribution start (15 zero past actions): dreams 0-25% valid, task 10 closed loop 15% |
| exp017 | [wam_pad_history4](experiments/exp017_wam_pad_history4/README.md) | done | Start-padded windows, history 4 | Control: closed loop 95%; dreams and drift as exp013 |
| exp018 | [wam_pad_history8](experiments/exp018_wam_pad_history8/README.md) | done | Start-padded windows, history 8 | **Best: task 10 closed loop 100%; dream validity 100/75/85/5%**; frame drift unchanged |
| exp019 | [wam_pad_history16](experiments/exp019_wam_pad_history16/README.md) | done | Start-padded windows, history 16 | Padding fixes closed loop (100%, was 15%); dreams worse than K=8 |
| exp020 | [wam_stack_history8](experiments/exp020_wam_stack_history8/README.md) | done | exp018 with stacked history channels instead of the 1x1-conv encoder | No gain: closed loop 90%, dream validity 70/60/40/5%, drift slightly faster; the bottleneck was not the limit |
| exp021 | [wam_history_dropout](experiments/exp021_wam_history_dropout/README.md) | done | exp018 + history dropout 0.2 (from scratch) | **Best frame drift so far**: dream error at step 30 down 40-50% vs exp018 (beats self-forcing); state rollouts fine; closed loop 95% |
| exp022 | [wam_self_forcing](experiments/exp022_wam_self_forcing/README.md) | done | exp018 fine-tuned 20 epochs with one-step self-forcing (p 0.5) | **Slows frame drift**: dream error 20-40% lower at step 10, re-anchor drift ~18% slower; drawer dreams 25% valid; long-horizon state error worse |
| exp023 | [wam_finetune_control](experiments/exp023_wam_finetune_control/README.md) | done | exp018 fine-tuned 20 epochs, no change (control for exp022) | Within noise of exp018: extra training alone changes nothing |
| exp024 | [wam_frame_chunk8](experiments/exp024_wam_frame_chunk8/README.md) | done | exp018 generating 8 frames + 8 states jointly per step (stacked channels) | **Best dreams so far**: mean frame error 30-38% below exp018, state error 5-10x lower, drawer dreams 45% valid; closed loop 95% |
| exp025 | [wam_chunk8_dropout](experiments/exp025_wam_chunk8_dropout/README.md) | done | exp024 (8-frame chunks) + history dropout 0.2 | **Best world model and policy: LIBERO 81.4%** (exp013: 68.3%); dream frame error 40-54% below exp018, drift halved, state error 5-10x lower |
| exp026 | [so101_wrist](experiments/exp026_so101_wrist/README.md) | done | SO-100/101 wrist-camera pretraining on 236 community datasets (VAE + WAM), 10 held-out datasets | Arm dynamics learned and transfer (state 10× better than holding on unseen datasets); policy chunks 2× better than repeat-last; frame predictions blurry |
| exp027 | [hrl_stack_scratch](experiments/exp027_hrl_stack_scratch/README.md) | done | VAE + WAM from scratch on one real wrist scene (HRL-Group stacking, 500 episodes) | **Validation leaked** (100 demos × 5 colors, every val demo's trajectory in training; found in exp032): its 27× policy and rollout numbers are not generalization |
| exp028 | [so101_stack_new_scratch](experiments/exp028_so101_stack_new_scratch/README.md) | done | VAE + WAM from scratch on a new SO-101 stacking dataset (31 episodes, new scene) | Overfits after epoch ~80; policy chunks only 2× better than repeat-last (exp027: 27×); state prediction good; second cube blurs out in rollouts |
| exp029 | [so101_stack_coloraug_scratch](experiments/exp029_so101_stack_coloraug_scratch/README.md) | done | exp028 + 5 cube-recolored copies of each demonstration (186 episodes), same validation episodes | No gain over exp028 (policy MSE 1.93 vs 1.95). Diagnosis: memorization (train 0.07 vs val 1.97); recoloring adds no new trajectories |
| exp030 | [so101_stack_new_finetune](experiments/exp030_so101_stack_new_finetune/README.md) | done | Fine-tune community-pretrained exp026 on exp028's 31 demonstrations (keep exp026 normalization) | Best of exp028-030: next action 0.28 vs 0.38, scene layout kept in rollouts (blurrier frames); still memorizes (train 0.08 vs val 1.85) |
| exp031 | [so101_stack61_finetune](experiments/exp031_so101_stack61_finetune/README.md) | done | exp030 recipe on 61 demonstrations (31 old + 30 new), same old validation demos | **Robot: picked and placed 3+ cubes; with temporal ensembling stacks 2/3.** Offline: next action 0.31 -> 0.25, chunk 1.88 |
| exp032 | [so101_stack61_coloraug_finetune](experiments/exp032_so101_stack61_coloraug_finetune/README.md) | done | exp031 + 5 cube-recolored copies of each demonstration (366 episodes) | Offline marginally best (0.23 / 1.85) but **robot: failed to grasp** (exp031 succeeded). Found exp027's validation leak |
| exp033 | [so101_stack61_coloraug_scratch_chunk16](experiments/exp033_so101_stack61_coloraug_scratch_chunk16/README.md) | done | VAE + WAM from scratch on 61 demos × 6 colors, 16-action chunks | Best SO-101 world model offline (pixel 0.0054 at 10 steps) but weakest policy; **robot: much worse than exp031, dreams included** |
| exp034 | [wam_condition_tokens](experiments/exp034_wam_condition_tokens/README.md) | done | exp025 with instruction, state and past actions as tokens (timesteps stay in adaLN) | **Worse: LIBERO 70.6% vs 81.4%** despite lower val losses (likely copycat on past actions); not ported |
| exp035 | [so101_stack91_scratch_chunk16](experiments/exp035_so101_stack91_scratch_chunk16/README.md) | done | VAE + WAM from scratch on 91 real demos (no recoloring), 16-action chunks | Sharpest world model offline, but **robot: does not work well**. Plans unstable between replans; policy mode more consistent than joint |
| exp036 | [so101_stack91_finetune](experiments/exp036_so101_stack91_finetune/README.md) | done | exp031 recipe (fine-tune exp026, A=8) on 91 real demos | Offline next action better, but **robot: bad** (best.pt never grasps; final checkpoint sometimes, also with more DDIM steps) |
| exp037 | [so101_stack91_finetune_long](experiments/exp037_so101_stack91_finetune_long/README.md) | done | Continue exp036 to ~175k steps (same steps per demo as exp031); final weights | Training-demo fit now equals exp031 (0.110 vs 0.109), held-out unchanged; robot test pending |
| exp038 | [so101_wrist_100m](experiments/exp038_so101_wrist_100m/README.md) | done | exp026 community pretraining with a 102M WAM (768 wide, 9 blocks), 48 h | Frame loss 0.345 vs 0.402 (held-out), 0.440 vs 0.491 (unseen datasets): ~10-14% better world model; policy error unchanged |
| exp039 | [sampler_study](experiments/exp039_sampler_study/README.md) | done | Samplers × DDIM steps on exp031/exp037 (no training) | Offline: fewer steps better, imagine-then-act worst. **Robot: 3 steps not good**; keep 10 steps |
| exp040 | [so101_stack61_currentframe](experiments/exp040_so101_stack61_currentframe/README.md) | done offline | exp031 + the current frame's latent uncompressed into the patch embedding | Offline equal to exp031. **Robot: bad** |
| exp041 | [so101_stack61_dino](experiments/exp041_so101_stack61_dino/README.md) | done offline | exp031 + DINOv2-small features of the current frame added to the frame tokens | Offline equal to exp031. **Robot: works with 2 DDIM steps (not more), ~20% or less**; exp040 and exp031 bad in the same setup |
| exp042 | [so101_stack91_dino](experiments/exp042_so101_stack91_dino/README.md) | done | exp041 (DINOv2) on all 91 demos, ~214k steps, nothing held out | **Robot: ~50% (best so far)** with 10 DDIM steps, replan 4, no temporal ensembling (ensembling makes it worse) |
| exp043 | [so101_stack91_dino_100m](experiments/exp043_so101_stack91_dino_100m/README.md) | done | exp042 recipe on the 100M community model (exp038) | Fits demos ~30% tighter than exp042 (training episodes); robot test pending |
| exp044 | [cond_mlp_h256_l2](experiments/exp044_cond_mlp_h256_l2/README.md) | planned | exp025 LIBERO with residual conditioning MLP (`cond_mlp`, hidden 256, 2 layers) | |
| exp045 | [cond_mlp_h512_l2](experiments/exp045_cond_mlp_h512_l2/README.md) | planned | exp025 LIBERO with residual conditioning MLP (`cond_mlp`, hidden 512, 2 layers) | |
| exp046 | [cond_mlp_h512_l3](experiments/exp046_cond_mlp_h512_l3/README.md) | planned | exp025 LIBERO with residual conditioning MLP (`cond_mlp`, hidden 512, 3 layers) | |
| exp047 | [cond_mlp_h1024_l2](experiments/exp047_cond_mlp_h1024_l2/README.md) | planned | exp025 LIBERO with residual conditioning MLP (`cond_mlp`, hidden 1024, 2 layers) | |
