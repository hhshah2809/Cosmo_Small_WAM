"""Offline evaluation of a trained world-action model on its validation episodes (no simulator).

1. World-model rollout: from K real frames, the recorded actions drive the model; predicted
   frames and states are fed back as history and current state (no real state after the
   start). Pixel MSE vs real frames and state MSE vs real states per step, next to
   copy-the-last-frame and keep-the-start-state baselines.
2. Policy: on every validation window, sample the action chunk (policy and joint modes) and
   compare it with the recorded actions, next to repeat-the-last-action.

    .venv/bin/python eval_wam.py runs/exp025_wam_chunk8_dropout --checkpoint best.pt
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from dino import DinoEncoder
from train_wam import WAMDataset
from vae_model import build_vae
from wam import WAMDiT, wam_sample

# Validated categorical palette slots and chart ink tokens (dataviz reference palette).
COLORS = {'wam': '#2a78d6', 'baseline': '#1baf7a'}
INK, INK_MUTED, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'


def load(run_dir, device, name='best.pt'):
    """Checkpoint, model (sampling weights) and frozen VAE of a train_wam.py run."""
    checkpoint = torch.load(Path(run_dir) / 'wam' / name, map_location=device, weights_only=False)
    model = WAMDiT.from_config(checkpoint['config']['model']).to(device).eval()
    model.load_state_dict(checkpoint['model_state_dict'])
    vae_checkpoint = torch.load(checkpoint['vae_checkpoint'], map_location=device, weights_only=True)
    vae = build_vae(vae_checkpoint['config']['model']).to(device).eval()
    vae.load_state_dict(vae_checkpoint['model_state_dict'])
    return checkpoint, model, vae


def checkpoint_dataset(checkpoint, files, vae, device):
    """Episodes normalized with a checkpoint's statistics, as the model saw them in training.
    Returns the dataset, the statistics (on CPU) and the raw robot states."""
    cpu = lambda v: tuple(x.cpu() for x in v) if isinstance(v, tuple) else (
        {k: x.cpu() for k, x in v.items()} if isinstance(v, dict) else v.cpu())
    stats = {key: cpu(value) for key, value in checkpoint['stats'].items()}
    model, settings = checkpoint['config']['model'], checkpoint['config']['train']
    dino = DinoEncoder(model['dino_model'], device) if model.get('dino_model') else None
    data = WAMDataset(vae, files, settings, model['history_len'], model.get('frame_chunk', 1), model['action_chunk'], device,
                      dino=dino)
    data.dino = dino
    data.text_table = {p: (e - stats['text_mean']) / stats['text_scale'] for p, e in stats['instructions'].items()}
    pad = torch.tensor(settings.get('pad_action', [0, 0, 0, 0, 0, 0, -1.0]), dtype=torch.float32)
    data.pad_action = (pad - stats['action_mean']) / stats['action_std']
    raw_states = [e['proprio'].clone() for e in data.episodes]
    for e in data.episodes:
        e['z'].sub_(stats['latent'][0]).div_(stats['latent'][1])
        e['actions'].sub_(stats['action_mean']).div_(stats['action_std'])
        e['proprio'].sub_(stats['proprio_mean']).div_(stats['proprio_std'])
    return data, stats, raw_states


def plot(curves, labels, horizon, path, title, ylabel):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    steps = np.arange(1, horizon + 1)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for key, values in curves.items():
        line, = ax.plot(steps, values, color=COLORS[key], linewidth=2, label=labels[key])
        if key != 'wam':
            line.set_dashes((2, 2))  # secondary encoding besides color
        ax.annotate(labels[key], (steps[-1], values[-1]), xytext=(6, 0), textcoords='offset points',
                    va='center', fontsize=8, color=INK_MUTED)
    ax.set_xlabel('Rollout step (predicted from own outputs)', color=INK_MUTED)
    ax.set_ylabel(ylabel, color=INK_MUTED)
    ax.set_title(title, color=INK, loc='left', fontsize=11)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=8)
    ax.set_xlim(1, horizon)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_MUTED, loc='upper left')
    fig.tight_layout()
    fig.subplots_adjust(right=0.74)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


@torch.no_grad()
def world_rollout(model, data, starts, horizon, alpha_bars, steps, generator, frame_dino=None):
    """Predicted latents [N, horizon, C, H, W] and normalized states [N, horizon, obs]. A DINO-conditioned
    model gets the features of its own latest predicted frame (frame_dino: normalized latent -> features)."""
    device = alpha_bars.device
    K, A, F = data.history_len, data.action_chunk, model.frame_chunk
    episodes = [data.episodes[e] for e, _ in starts]
    history = torch.stack([ep['z'][s:s + K] for ep, (_, s) in zip(episodes, starts)]).float().to(device)  # float16 cache
    state = torch.stack([ep['proprio'][s + K - 1] for ep, (_, s) in zip(episodes, starts)]).to(device)
    text = torch.stack([data.text_table[ep['prompt']] for ep in episodes]).to(device)
    C = history.shape[2]
    dino = torch.stack([ep['dino'][s + K - 1] for ep, (_, s) in zip(episodes, starts)]).to(device) if frame_dino else None
    chunk = lambda ep, i: ep['actions'][torch.arange(i - 1, i - 1 + A).clamp_max(len(ep['actions']) - 1)]
    frames, states = [], []
    for k in range(horizon):
        index = [s + K + k for _, s in starts]  # the frame being predicted
        past = torch.stack([ep['actions'][i - K:i - 1] for ep, i in zip(episodes, index)]).to(device)
        if k % F == 0:  # one call yields F frames and states, used one step at a time
            actions = torch.stack([chunk(ep, i) for ep, i in zip(episodes, index)]).to(device)
            z_chunk, _, s_chunk = wam_sample(model, history.shape[:1] + history.shape[2:], actions.shape, state.shape[-1],
                                             alpha_bars, steps, 'world', text, history, past, state,
                                             actions=actions, generator=generator, dino=dino)
        z, state = z_chunk[:, (k % F) * C:(k % F + 1) * C], s_chunk[:, k % F]  # own state fed back
        frames.append(z)
        states.append(state)
        history = torch.cat([history[:, 1:], z[:, None]], dim=1)
        if frame_dino:
            dino = frame_dino(z).to(device)
    return torch.stack(frames, 1), torch.stack(states, 1)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path, help='run folder containing wam/<checkpoint>')
    parser.add_argument('--checkpoint', default='best.pt')
    parser.add_argument('--horizon', type=int, default=50)
    parser.add_argument('--starts', type=int, nargs='+', default=[0, 10, 20])
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--policy-windows', type=int, default=2000, help='evenly spaced validation windows for the policy part')
    parser.add_argument('--rollout-episodes', type=int, default=64, help='evenly spaced validation episodes for rollouts')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    device = torch.device(args.device)
    checkpoint, model, vae = load(args.run_dir, device, args.checkpoint)
    settings = checkpoint['config']['train']
    data, stats, raw_states = checkpoint_dataset(checkpoint, [Path(f) for f in checkpoint['val_files']], vae, device)
    K, steps = data.history_len, settings['sample_steps']
    a_mean, a_std = stats['action_mean'].to(device), stats['action_std'].to(device)
    o_mean, o_std = stats['proprio_mean'].to(device), stats['proprio_std'].to(device)
    latent_mean, latent_std = [x.to(device) for x in stats['latent']]
    alpha_bars = torch.cumprod(1 - checkpoint['betas'].to(device), dim=0)
    # Rollouts use a subset of episodes; only their camera frames are loaded.
    rollout_episodes = sorted(set(np.linspace(0, len(data.episodes) - 1, min(args.rollout_episodes, len(data.episodes))).astype(int).tolist()))
    frames = {e: np.load(data.files[e])[settings['camera']] for e in rollout_episodes}
    real = lambda e, i: torch.from_numpy(frames[e][i]).permute(2, 0, 1).float().div(255).to(device)
    decode = lambda z: vae.decoder(z * latent_std + latent_mean).clamp(0, 1)
    frame_dino = (lambda z: data.dino((decode(z) * 255).round().byte().permute(0, 2, 3, 1))) if data.dino else None
    to_uint8 = lambda image: (image.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    out_dir = args.run_dir / 'wam' / ('eval' if args.checkpoint == 'best.pt' else f'eval_{Path(args.checkpoint).stem}')
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. World-model rollout with the model's own state estimates.
    starts = [(e, s) for e in rollout_episodes for s in args.starts
              if s + K + args.horizon <= len(data.episodes[e]['z'])]
    pixel = {key: torch.zeros(args.horizon) for key in ('wam', 'baseline')}
    state_err = {key: torch.zeros(args.horizon) for key in ('wam', 'baseline')}
    generator = torch.Generator(device=device).manual_seed(args.seed)
    for b in range(0, len(starts), args.batch_size):
        batch = starts[b:b + args.batch_size]
        latents, states = world_rollout(model, data, batch, args.horizon, alpha_bars, steps, generator, frame_dino)
        last = torch.stack([real(e, s + K - 1) for e, s in batch])
        start_state = torch.stack([raw_states[e][s + K - 1] for e, s in batch]).to(device)
        for k in range(args.horizon):
            target = torch.stack([real(e, s + K + k) for e, s in batch])
            true_state = torch.stack([raw_states[e][s + K + k] for e, s in batch]).to(device)
            pixel['wam'][k] += ((decode(latents[:, k]) - target) ** 2).mean(dim=(1, 2, 3)).sum().cpu()
            pixel['baseline'][k] += ((last - target) ** 2).mean(dim=(1, 2, 3)).sum().cpu()
            state_err['wam'][k] += ((states[:, k] * o_std + o_mean - true_state) ** 2).mean(dim=1).sum().cpu()
            state_err['baseline'][k] += ((start_state - true_state) ** 2).mean(dim=1).sum().cpu()
        if b == 0:
            examples = (latents[:4], batch[:4])
    pixel = {key: (value / len(starts)).tolist() for key, value in pixel.items()}
    state_err = {key: (value / len(starts)).tolist() for key, value in state_err.items()}
    marks = [k for k in (1, 5, 10, 20, 30, 40, 50) if k <= args.horizon]
    plot(pixel, {'wam': 'WAM (own state fed back)', 'baseline': 'Copy last real frame'}, args.horizon,
         out_dir / 'world_rollout_pixel_mse.png', f'WAM rollout, {len(starts)} rollouts ({args.run_dir.name})',
         'Pixel MSE vs real frame')
    plot(state_err, {'wam': 'WAM (own state fed back)', 'baseline': 'Keep start state'}, args.horizon,
         out_dir / 'world_rollout_state_mse.png', f'WAM predicted robot state ({args.run_dir.name})',
         'State MSE (raw units)')
    latents, batch = examples
    for i, (e, s) in enumerate(batch):
        rows = [[to_uint8(real(e, s + K + k - 1)) for k in marks], [to_uint8(decode(latents[i, k - 1:k])[0]) for k in marks]]
        Image.fromarray(np.concatenate([np.concatenate(r, axis=1) for r in rows], axis=0)).save(
            out_dir / f'world_rollout_example_{i}.png')

    # 2. Policy: action chunks on every validation window (raw units).
    keys = ('policy', 'joint', 'repeat_last')
    first, whole, gripper = (dict.fromkeys(keys, 0.0) for _ in range(3))
    windows, counted = 0, 0.0
    indices = torch.linspace(0, len(data) - 1, min(args.policy_windows, len(data))).long().tolist()
    for b in range(0, len(indices), args.batch_size):
        items = [data[i] for i in indices[b:b + args.batch_size]]
        batch = {key: torch.stack([item[key] for item in items]).to(device) for key in items[0]}
        mask = batch['action_mask'][..., None]
        truth = batch['actions'] * a_std + a_mean
        predictions = {'repeat_last': batch['past_actions'][:, -1:].expand_as(batch['actions']) * a_std + a_mean}
        for mode in ('policy', 'joint'):
            _, actions, _ = wam_sample(model, batch['history'].shape[:1] + batch['history'].shape[2:],
                                       batch['actions'].shape, batch['proprio'].shape[-1], alpha_bars, steps, mode,
                                       batch['text'], batch['history'], batch['past_actions'], batch['proprio'],
                                       dino=batch.get('dino'), generator=torch.Generator(device=device).manual_seed(args.seed))
            predictions[mode] = actions * a_std + a_mean
        for key, prediction in predictions.items():
            error = (prediction - truth) ** 2
            first[key] += error[:, 0].mean(dim=1).sum().item()
            whole[key] += (error * mask).sum().item() / truth.shape[-1]
            gripper[key] += (torch.sign(prediction[:, 0, -1]) == torch.sign(truth[:, 0, -1])).float().sum().item()
        windows += len(items)
        counted += mask.sum().item()
    report = {'run_dir': str(args.run_dir), 'checkpoint': args.checkpoint, 'checkpoint_epoch': checkpoint['epoch'],
              'rollouts': len(starts), 'horizon': args.horizon,
              'pixel_mse': {key: {k: round(v[k - 1], 6) for k in marks} for key, v in pixel.items()},
              'state_mse': {key: {k: round(v[k - 1], 6) for k in marks} for key, v in state_err.items()},
              'policy_windows': windows,
              'first_action_mse': {k: round(v / windows, 6) for k, v in first.items()},
              'chunk_action_mse': {k: round(v / counted, 6) for k, v in whole.items()},
              'first_action_gripper_sign_accuracy': {k: round(v / windows, 4) for k, v in gripper.items()}}
    (out_dir / 'eval_metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'World-model rollout ({len(starts)} rollouts, own state fed back):')
    print(f"{'step':>5} {'pixel WAM':>10} {'copy-last':>10} {'state WAM':>10} {'keep-state':>10}")
    for k in marks:
        print(f"{k:>5} {pixel['wam'][k-1]:>10.5f} {pixel['baseline'][k-1]:>10.5f} "
              f"{state_err['wam'][k-1]:>10.6f} {state_err['baseline'][k-1]:>10.6f}")
    print(f'Policy on {windows} validation windows (raw action units):')
    for key in keys:
        print(f"  {key:>11}: first-action MSE {report['first_action_mse'][key]:.5f} | chunk MSE "
              f"{report['chunk_action_mse'][key]:.5f} | gripper sign {report['first_action_gripper_sign_accuracy'][key]:.3f}")
    print(f'Saved metrics, plots and examples to {out_dir.resolve()}')


if __name__ == '__main__':
    main()
