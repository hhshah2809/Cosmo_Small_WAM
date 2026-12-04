"""Train the world-action model (wam.py). Settings: the `wam` section of the config.

    .venv/bin/python train_wam.py --config config.yaml

1. Data. Every episode's frames are encoded once with the frozen VAE (mean latents, float16,
   optionally cached on disk). A training window is K history frames and the targets that
   follow: the next F frames, the next F states and the next A actions.
2. Normalization. Latents, actions and states are standardized with statistics of the
   training split (or of the init checkpoint when fine-tuning with keep_init_stats).
3. Objective. Diffusion with v-prediction on all three targets. Frames/states and actions get
   independent timesteps; a share of samples is forced into world-model mode (clean actions)
   and policy mode (observations at maximum noise), so one network learns all three uses.
   The history is corrupted in training (frame dropout, Gaussian noise of a random level that
   the model is told) so that it tolerates its own imperfect frames in rollouts.
4. Evaluation and checkpoints. Every epoch: validation losses and last.pt. Every
   preview_every epochs: sampled actions/states/frames in raw units and a preview image;
   best.pt keeps the lowest sampled validation policy error. Sampling uses EMA weights.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
from datetime import datetime
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from PIL import Image

from dino import DinoEncoder
from utils import count_params, get_config, quat2axisangle, split_episodes, write_run_info
from vae_model import build_vae
from wam import WAMDiT, wam_sample


# --- Data --------------------------------------------------------------------------------

def split_files(settings, seed):
    """Whole test_tasks folders are held out; every other folder is split by episode."""
    tasks = {}
    for path in sorted(Path(settings['data_dir']).rglob('episode_*.npz')):
        tasks.setdefault(path.parent, []).append(path)
    test_tasks = set(settings['test_tasks'] or [])
    unknown = test_tasks - {task.name for task in tasks}
    if unknown:
        raise SystemExit(f'Unknown test_tasks: {sorted(unknown)}')
    train, val, test = [], [], []
    for task, files in sorted(tasks.items()):
        if task.name in test_tasks:
            test += files
        else:
            task_train, task_val = split_episodes(files, settings['val_fraction'], seed)
            train, val = train + task_train, val + task_val
    return train, val, test


def latent_cache_path(path, settings, encoder=None):
    """Where an episode's latents (or, with an encoder name, DINO features) are cached; None: no cache."""
    if not settings.get('latent_cache'):
        return None
    key = encoder.replace('/', '__') if encoder else str(Path(settings['vae_checkpoint']).resolve())
    relative = Path(path).resolve().relative_to(Path(settings['data_dir']).resolve())
    return Path(settings['latent_cache']) / hashlib.sha1(key.encode()).hexdigest()[:10] / relative.with_suffix('.npy')


def read_episode(path, settings, dino_name=None):
    """An episode's arrays; frames only if its latents (or DINO features) are not cached yet."""
    caches = [latent_cache_path(path, settings)] + ([latent_cache_path(path, settings, dino_name)] if dino_name else [])
    with np.load(path, allow_pickle=False) as data:
        frames = None if all(c is not None and c.exists() for c in caches) else data[settings['camera']]
        actions = torch.from_numpy(data['actions'].copy()).float()
        if settings['proprio_source'] == 'state':  # recorded state as is (LeRobot: joints + gripper)
            proprio = data['state']
        else:  # 'eef_pose' (LIBERO): position, axis-angle, gripper opening width
            gripper = np.abs(data['gripper_qpos']).sum(axis=-1, keepdims=True)  # fingers have opposite signs
            proprio = np.concatenate([data['eef_pos'], quat2axisangle(data['eef_quat']), gripper], axis=-1)
        proprio = torch.from_numpy(np.asarray(proprio, dtype=np.float32))
        ends = data['dones'] | data['truncated']
        prompt = str(data['prompt'])
    if len(proprio) != len(actions) + 1 or (frames is not None and len(frames) != len(proprio)):
        raise ValueError(f'{path}: need T actions and T+1 frames/states')
    if settings.get('relative_actions'):
        # Targets relative to the current state: deltas transfer across differently calibrated arms.
        actions = actions - proprio[:-1]
    return {'frames': frames, 'actions': actions, 'proprio': proprio, 'ends': ends, 'prompt': prompt}


@torch.no_grad()
def encode_episode(raw, path, settings, vae, device, dino=None):
    """Replace an episode's frames by VAE mean latents (float16) and, with a DINO encoder, add its
    features of every frame; both read from / written to the cache."""
    frames = raw.pop('frames')
    encoders = [('z', latent_cache_path(path, settings),
                 lambda x: vae.encoder(torch.from_numpy(x.copy()).permute(0, 3, 1, 2).float().to(device) / 255)[0].half().cpu())]
    if dino is not None:
        encoders.append(('dino', latent_cache_path(path, settings, dino.name), dino))
    for key, cache, encode in encoders:
        if cache is not None and cache.exists():
            raw[key] = torch.from_numpy(np.load(cache))
            continue
        raw[key] = torch.cat([encode(frames[i:i + 64]) for i in range(0, len(frames), 64)])  # VAE: the mean
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, raw[key].numpy())
    return raw


class WAMDataset(Dataset):
    """Episodes held once as latents; windows index into them without copies.

    A window ending at e = s + K has history z[s:e], past actions a[s:e-1] and current state
    o[e-1]. Its targets are frames z[e:e+F], states o[e:e+F] and actions a[e-1:e-1+A]
    (F = frame_chunk, A = action_chunk), padded past the episode end and masked in the loss.
    With start_padding, K-1 extra windows per episode begin before frame 0: missing frames
    repeat the first frame and missing past actions are pad_action (the LIBERO demos have
    their no-op actions removed, so without this a stationary start is out of distribution).
    """
    def __init__(self, vae, files, settings, history_len, frame_chunk, action_chunk, device,
                 start_padding=False, max_windows=None, dino=None):
        self.history_len, self.frame_chunk, self.action_chunk = history_len, frame_chunk, action_chunk
        self.episodes, self.windows, self.files = [], [], []
        self.pad_action = self.text_table = None  # set after normalization (normalize_datasets)
        if max_windows is not None:  # quick tests: roughly enough episodes for max_windows
            files = files[:max(1, max_windows // 100)]
        episodes = []
        with ThreadPoolExecutor(16) as pool:  # files load in parallel (bounded batches); encoding uses one GPU
            for i in range(0, len(files), 32):
                batch = files[i:i + 32]
                for raw, path in zip(pool.map(lambda p: read_episode(p, settings, dino and dino.name), batch), batch):
                    episodes.append(encode_episode(raw, path, settings, vae, device, dino))
        for path, episode in zip(files, episodes):
            transitions = len(episode['actions'])
            # No episode boundary inside the history; a terminal target is allowed.
            starts = [s for s in range(transitions - history_len + 1) if not episode['ends'][s:s + history_len - 1].any()]
            if not starts:
                continue
            index = len(self.episodes)
            self.episodes.append(episode)
            self.files.append(str(path))
            first = -(history_len - 1) if start_padding else 0
            self.windows += [(index, s) for s in range(first, 0)] + [(index, s) for s in starts]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        episode_index, start = self.windows[index]
        episode = self.episodes[episode_index]
        end = start + self.history_len
        actions, last = episode['actions'], len(episode['z']) - 1
        # Action targets, repeated past the episode end and masked.
        chunk = actions[end - 1:end - 1 + self.action_chunk]
        action_mask = torch.zeros(self.action_chunk)
        action_mask[:len(chunk)] = 1
        chunk = torch.cat([chunk, chunk[-1:].expand(self.action_chunk - len(chunk), -1)])
        # History and past actions; start-padded windows repeat frame 0 and use pad_action.
        if start >= 0:
            history, past = episode['z'][start:end], actions[start:end - 1]
        else:
            history = episode['z'][torch.arange(start, end).clamp_min(0)]
            past = actions[torch.arange(start, end - 1).clamp_min(0)].clone()
            past[:-start] = self.pad_action  # the first -start past actions precede the episode
        # Frame and state targets, repeated past the episode end and masked.
        target = torch.arange(end, end + self.frame_chunk)
        frames, states = episode['z'][target.clamp_max(last)].float(), episode['proprio'][target.clamp_max(last)]
        item = {'z': frames.flatten(0, 1), 'next_proprio': states, 'frame_mask': (target <= last).float(),
                'history': history.float(), 'past_actions': past, 'proprio': episode['proprio'][end - 1],
                'actions': chunk, 'action_mask': action_mask, 'text': self.text_table[episode['prompt']]}
        if 'dino' in episode:  # features of the current frame
            item['dino'] = episode['dino'][end - 1]
        return item


# --- Normalization -----------------------------------------------------------------------

def compute_stats(train_data, instructions):
    """Normalization statistics from the training split, saved in every checkpoint.

    Latents: one global mean/std (accumulated in float64; the float16 cache can be large).
    Actions and states: per dimension, std floored at 0.01 so a dimension that barely varies
    in training cannot blow up on new data. Instruction embeddings: centered on the training
    instructions' mean and scaled (raw cosine similarity between tasks is 0.8-0.99).
    """
    count = sum(e['z'].numel() for e in train_data.episodes)
    mean = sum(e['z'].double().sum() for e in train_data.episodes) / count
    std = (sum(((e['z'].double() - mean) ** 2).sum() for e in train_data.episodes) / count).sqrt()
    actions = torch.cat([e['actions'] for e in train_data.episodes])
    states = torch.cat([e['proprio'] for e in train_data.episodes])
    train_text = torch.stack([instructions[p] for p in sorted({e['prompt'] for e in train_data.episodes})])
    stats = {'latent': (mean.float(), std.float().clamp_min(1e-6)),
             'action_mean': actions.mean(0), 'action_std': actions.std(0, unbiased=False).clamp_min(1e-2),
             'proprio_mean': states.mean(0), 'proprio_std': states.std(0, unbiased=False).clamp_min(1e-2),
             'text_mean': train_text.mean(0), 'instructions': instructions}
    stats['text_scale'] = (train_text - stats['text_mean']).std().clamp_min(1e-6)
    return stats


def normalize_datasets(datasets, stats, settings):
    """Standardize every episode in place and give the datasets their instruction table."""
    text_table = {p: (e - stats['text_mean']) / stats['text_scale'] for p, e in stats['instructions'].items()}
    pad_action = (torch.tensor(settings['pad_action'], dtype=torch.float32) - stats['action_mean']) / stats['action_std']
    for data in datasets:
        missing = {e['prompt'] for e in data.episodes} - text_table.keys()
        if missing:
            raise SystemExit(f'No instruction embedding for {sorted(missing)}; run embed_instructions.py')
        data.text_table, data.pad_action = text_table, pad_action
        for e in data.episodes:
            e['z'].sub_(stats['latent'][0]).div_(stats['latent'][1])
            e['actions'].sub_(stats['action_mean']).div_(stats['action_std'])
            e['proprio'].sub_(stats['proprio_mean']).div_(stats['proprio_std'])


# --- Training ----------------------------------------------------------------------------

def sample_timesteps(batch, num_timesteps, settings, device, generator=None):
    """Independent observation/action timesteps, with forced world-model and policy cases."""
    t_obs = torch.randint(num_timesteps, (batch,), device=device, generator=generator)
    t_act = torch.randint(num_timesteps, (batch,), device=device, generator=generator)
    u = torch.rand(batch, device=device, generator=generator)
    world = u < settings['p_world_mode']  # clean actions: forward dynamics
    policy = (u >= settings['p_world_mode']) & (u < settings['p_world_mode'] + settings['p_policy_mode'])
    t_act = torch.where(world, torch.zeros_like(t_act), t_act)
    t_obs = torch.where(policy, torch.full_like(t_obs, num_timesteps - 1), t_obs)  # observations unseen: policy
    return t_obs, t_act


def augment_history(history, settings):
    """Training-time history corruption: frame dropout, then Gaussian noise of a random level."""
    batch = len(history)
    if settings['history_dropout'] > 0:  # zero (= the mean latent) whole history frames
        dropped = torch.rand(batch, history.shape[1], 1, 1, 1, device=history.device) < settings['history_dropout']
        history = history.masked_fill(dropped, 0.0)
    level = torch.rand(batch, device=history.device) * settings['history_noise_max']
    return history + level.view(-1, 1, 1, 1, 1) * torch.randn_like(history), level


def run_epoch(model, loader, alpha_bars, device, settings, seed, optimizer=None, ema=None, ema_decay=0.0):
    """One pass over a loader (training when an optimizer is given; validation noise is fixed).
    Returns the mean (total, frame, action, state) v-prediction losses."""
    training = optimizer is not None
    model.train(training)
    generator = None if training else torch.Generator(device=device).manual_seed(seed)
    totals, count = torch.zeros(4), 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            B = len(batch['z'])
            # Noise each target at its timestep; the model predicts v = sqrt(ab)*noise - sqrt(1-ab)*x0.
            t_obs, t_act = sample_timesteps(B, len(alpha_bars), settings, device, generator)
            noisy, targets = {}, {}
            for key, t in (('z', t_obs), ('next_proprio', t_obs), ('actions', t_act)):
                x0 = batch[key]
                ab = alpha_bars[t].view(-1, *([1] * (x0.dim() - 1)))
                noise = torch.randn(x0.shape, device=device, generator=generator)
                noisy[key] = ab.sqrt() * x0 + (1 - ab).sqrt() * noise
                targets[key] = ab.sqrt() * noise - (1 - ab).sqrt() * x0
            history, level = batch['history'], torch.zeros(B, device=device)
            if training:
                history, level = augment_history(history, settings)
            v_z, v_a, v_o = model(noisy['z'], noisy['actions'], noisy['next_proprio'], t_obs, t_act,
                                  batch['text'], history, batch['past_actions'], batch['proprio'], level, batch.get('dino'))
            # Losses, masked past the episode end.
            frames = batch['frame_mask']  # [B, F]
            per_frame = lambda v, t: ((v - t) ** 2).reshape(B, frames.shape[1], -1).mean(-1)
            frame_loss = (per_frame(v_z, targets['z']) * frames).sum() / frames.sum()
            state_loss = (per_frame(v_o, targets['next_proprio']) * frames).sum() / frames.sum()
            mask = batch['action_mask'][..., None]
            action_loss = ((v_a - targets['actions']) ** 2 * mask).sum() / (mask.sum() * v_a.shape[-1])
            loss = frame_loss + settings['action_loss_weight'] * action_loss + settings['proprio_loss_weight'] * state_loss
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite WAM loss')
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if ema is not None:
                    with torch.no_grad():
                        for averaged, current in zip(ema.parameters(), model.parameters()):
                            averaged.lerp_(current, 1 - ema_decay)
            totals += torch.tensor([loss.item(), frame_loss.item(), action_loss.item(), state_loss.item()]) * B
            count += B
    return (totals / count).tolist()


@torch.no_grad()
def evaluate_modes(model, vae, data, alpha_bars, settings, stats, seed, writer, epoch, path, device, prefix):
    """Sample all three modes on fixed windows; log errors in raw units and a preview image
    (rows: last history frame | target | world-model prediction)."""
    indices = torch.linspace(0, len(data) - 1, min(settings['metric_windows'], len(data))).long().tolist()
    batch = {key: torch.stack([data[i][key] for i in indices]).to(device) for key in data[0]}
    frame_shape = batch['history'].shape[:1] + batch['history'].shape[2:]  # one frame [B,C,H,W]
    C = frame_shape[1]
    a_std, o_std = stats['action_std'].to(device), stats['proprio_std'].to(device)
    mask = batch['action_mask'][..., None]
    action_mse = lambda a: (((a - batch['actions']) * a_std) ** 2 * mask).sum().item() / (mask.sum().item() * a.shape[-1])
    state_mse = lambda o: (((o - batch['next_proprio']) * o_std) ** 2).mean().item()
    model.eval()
    results = {}
    for mode in ('world', 'policy', 'joint'):
        z, a, o = wam_sample(model, frame_shape, batch['actions'].shape, batch['proprio'].shape[-1], alpha_bars,
                             settings['sample_steps'], mode, batch['text'], batch['history'], batch['past_actions'],
                             batch['proprio'], actions=batch['actions'], dino=batch.get('dino'),
                             generator=torch.Generator(device=device).manual_seed(seed))
        if a is not None:
            results[f'action_mse_raw/{mode}'] = action_mse(a)
        if o is not None:
            results[f'next_proprio_mse_raw/{mode}'] = state_mse(o)
        if z is not None:
            results[f'latent_mse/{mode}'] = F.mse_loss(z, batch['z']).item()
        if mode == 'world':
            world_frames = z
    # Baselines: repeat the last past action; keep the current state; copy the last frame.
    results['action_mse_raw/repeat_last'] = action_mse(batch['past_actions'][:, -1:].expand_as(batch['actions']))
    results['next_proprio_mse_raw/keep_current'] = state_mse(batch['proprio'][:, None].expand_as(batch['next_proprio']))
    results['latent_mse/copy_last'] = F.mse_loss(batch['history'][:, -1], batch['z'][:, :C]).item()
    for name, value in results.items():
        writer.add_scalar(f'{prefix}/{name}', value, epoch)
    mean, std = [value.to(device) for value in stats['latent']]
    decode = lambda z: vae.decoder(z[:4, :C] * std + mean).clamp(0, 1)
    rows = zip(decode(batch['history'][:, -1]), decode(batch['z']), decode(world_frames))
    grid = torch.cat([torch.cat(row, dim=2) for row in rows], dim=1).cpu()
    writer.add_image(f'{prefix}/last_target_world_prediction', grid, epoch)
    Image.fromarray((grid.permute(1, 2, 0) * 255).round().byte().numpy()).save(path)
    return results


# --- Main --------------------------------------------------------------------------------

def load_vae(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    vae = build_vae(checkpoint['config']['model']).to(device).eval().requires_grad_(False)
    vae.load_state_dict(checkpoint['model_state_dict'])
    return vae


def load_pretrained(model, state):
    """Load a checkpoint, also into a model with optional inputs the checkpoint lacks: those start
    as a no-op (extra patch-embedding input channels get zero weights, the DINO projection and
    cond_mlp layers keep their zero initialization), so the model starts as the checkpoint."""
    own, state = model.state_dict(), dict(state)
    for key, value in state.items():
        if key in own and own[key].shape != value.shape and own[key].shape[0] == value.shape[0]:
            grown = torch.zeros_like(own[key])
            grown[:, :value.shape[1]] = value  # new input channels come last
            state[key] = grown
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed = ('dino_projection',) + (('cond_input_norms.', 'cond_mix_mlp.') if getattr(model, 'cond_mlp', False) else ())
    if unexpected or any(not key.startswith(allowed) for key in missing):
        raise SystemExit(f'Checkpoint does not fit the model: missing {missing}, unexpected {unexpected}')


def build_model(model_config, init, ema_decay, device):
    """The model and its EMA copy. Fine-tuning (init): the raw weights continue training and
    the EMA continues from the checkpoint's sampling weights."""
    model = WAMDiT.from_config(model_config).to(device)
    if init:
        load_pretrained(model, init['raw_model_state_dict'] or init['model_state_dict'])
    ema = copy.deepcopy(model).eval().requires_grad_(False) if ema_decay > 0 else None
    if ema is not None and init:
        load_pretrained(ema, init['model_state_dict'])
    return model, ema


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default=str(Path(__file__).with_name('config.yaml')))
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--device', help='cpu, cuda, etc.; auto-detected by default')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--max-batches', type=int, help='use at most ~N batches of windows per split (quick test)')
    args = parser.parse_args()
    config = get_config(args.config)['wam']
    settings, model_config, diffusion = config['train'], config['model'], config['diffusion']
    epochs = args.epochs or settings['epochs']
    seed = settings['seed']
    torch.manual_seed(seed)
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    vae = load_vae(settings['vae_checkpoint'], device)

    # Data: split by episode, encode to latents, cut into windows.
    train_files, val_files, test_files = split_files(settings, seed)
    if not val_files:  # val_fraction 0: every episode trains; metrics are then monitored on training episodes
        val_files = train_files[::10]
        print('val_fraction is 0: training on all episodes; "val" metrics use a sample of training episodes (not held out)', flush=True)
    instructions = torch.load(settings['instruction_embeddings'], weights_only=False)['embeddings']
    model_config['text_dim'] = next(iter(instructions.values())).shape[0]
    dino = DinoEncoder(model_config['dino_model'], device) if model_config.get('dino_model') else None
    if dino:
        model_config['dino_dim'] = dino.dim
    max_windows = args.max_batches * settings['batch_size'] if args.max_batches else None
    shape = (model_config['history_len'], model_config['frame_chunk'], model_config['action_chunk'])
    make = lambda files: WAMDataset(vae, files, settings, *shape, device, settings['start_padding'], max_windows, dino)
    print(f'Encoding episodes on {device} with the frozen VAE...', flush=True)
    train_data, val_data = make(train_files), make(val_files)
    test_data = make(test_files) if test_files else None

    # Normalization: this data's statistics, or the init checkpoint's (fine-tuning).
    stats = compute_stats(train_data, instructions)
    init = torch.load(settings['init_checkpoint'], map_location='cpu', weights_only=False) if settings['init_checkpoint'] else None
    if init and settings.get('keep_init_stats'):
        stats = {**init['stats'], 'instructions': instructions}  # only the instruction table is this data's
    normalize_datasets([d for d in (train_data, val_data, test_data) if d is not None], stats, settings)
    loader = lambda data, shuffle=False: DataLoader(data, batch_size=settings['batch_size'], shuffle=shuffle)
    train_loader, val_loader = loader(train_data, True), loader(val_data)
    test_loader = loader(test_data) if test_data else None
    print(f'Episodes train/val/test: {len(train_data.files)}/{len(val_data.files)}/{len(test_files)} | '
          f'windows: {len(train_data)}/{len(val_data)}/{len(test_data) if test_data else 0}', flush=True)

    # Model, EMA, optimizer and the diffusion schedule.
    ema_decay = settings['ema_decay']
    model, ema = build_model(model_config, init, ema_decay, device)
    if init:
        print(f"Initialized from {settings['init_checkpoint']} (epoch {init['epoch']})", flush=True)
    eval_model = ema if ema is not None else model
    params = {'wam': count_params(model), 'vae_frozen': count_params(vae)}
    print(f"WAM params: {params['wam']['total']:,}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'], weight_decay=settings['weight_decay'])
    betas = torch.linspace(diffusion['beta_start'], diffusion['beta_end'], diffusion['num_timesteps'], device=device)
    alpha_bars = torch.cumprod(1 - betas, dim=0)

    output_dir = args.output_dir or Path(settings['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    best_metric, started = float('inf'), time.time()
    names = ('total', 'frame', 'action', 'proprio')
    with SummaryWriter(str(output_dir / 'tensorboard' / datetime.now().strftime('%Y%m%d-%H%M%S'))) as writer:
        write_run_info(output_dir, args.config, params, writer)
        for epoch in range(1, epochs + 1):
            losses = {'train': run_epoch(model, train_loader, alpha_bars, device, settings, seed, optimizer, ema, ema_decay),
                      'val': run_epoch(eval_model, val_loader, alpha_bars, device, settings, seed)}
            if test_loader:
                losses['test'] = run_epoch(eval_model, test_loader, alpha_bars, device, settings, seed)
            for split, values in losses.items():
                for name, value in zip(names, values):
                    writer.add_scalar(f'v_mse_{name}/{split}', value, epoch)
            message = f'Epoch {epoch}/{epochs} | ' + ' | '.join(
                f'{split} ' + ' '.join(f'{n}={v:.4f}' for n, v in zip(names, values)) for split, values in losses.items())

            results = None
            if epoch % settings['preview_every'] == 0 or epoch == epochs:
                results = evaluate_modes(eval_model, vae, val_data, alpha_bars, settings, stats, seed, writer, epoch,
                                         output_dir / 'predictions_val.png', device, 'eval_val')
                message += f" | val policy action MSE {results['action_mse_raw/policy']:.5f}"
                if test_data:
                    test_results = evaluate_modes(eval_model, vae, test_data, alpha_bars, settings, stats, seed, writer,
                                                  epoch, output_dir / 'predictions_test.png', device, 'eval_test')
                    message += f" | test {test_results['action_mse_raw/policy']:.5f}"
            print(message, flush=True)

            checkpoint = {
                'epoch': epoch, 'config': config, 'model_state_dict': eval_model.state_dict(),
                'raw_model_state_dict': model.state_dict() if ema is not None else None,
                'optimizer_state_dict': optimizer.state_dict(), 'stats': stats, 'betas': betas.cpu(),
                'vae_checkpoint': str(Path(settings['vae_checkpoint']).resolve()),
                'train_files': train_data.files, 'val_files': val_data.files, 'test_files': test_files,
                'test_tasks': sorted(settings['test_tasks'] or []), 'params': params,
            }
            torch.save(checkpoint, output_dir / 'last.pt')
            if settings['save_every'] and epoch % settings['save_every'] == 0:  # small EMA-only snapshot
                torch.save({k: v for k, v in checkpoint.items() if k not in ('optimizer_state_dict', 'raw_model_state_dict')},
                           output_dir / f'epoch_{epoch:03d}.pt')
            if results and results['action_mse_raw/policy'] < best_metric:
                best_metric = results['action_mse_raw/policy']
                torch.save({**checkpoint, 'best_metric': best_metric}, output_dir / 'best.pt')
            writer.flush()
            if settings['max_hours'] and (time.time() - started) / 3600 >= settings['max_hours']:
                print(f"Stopping after epoch {epoch}: reached the {settings['max_hours']} h budget", flush=True)
                break
    print(f'Saved checkpoints and TensorBoard logs to {output_dir.resolve()}')


if __name__ == '__main__':
    main()
