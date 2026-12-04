"""Run a trained WAM on an SO-100/101 arm with a wrist camera, showing the live wrist view
next to the model's dream of it.

Every --replan steps the last K wrist frames are encoded with the VAE and the model samples
an action chunk together with the frames it expects (joint mode). Policy mode samples the
actions alone and imagines their frames in a second, world-model pass. With 10 DDIM steps
(default) planning takes ~0.1 s on an RTX 3090 at the same action accuracy as 50 steps in
offline replays of held-out episodes. The first --replan actions run at the data rate (15 Hz). Actions are relative joint targets,
as in training: each is added to the joint state measured right before it is sent.
The window shows the live view (left) and the frame the model predicted for the same step
(right). Press q in the window or Ctrl+C in the terminal to stop. Every run is saved as a
side-by-side MP4 in --out.

Install requirements.txt in a Python 3.12 environment. The model is a Hugging Face repo,
a folder with wam.pt + vae.pt (export_model.py), or a train_wam.py run folder.

    python run_so101.py <hub repo or folder> --port /dev/ttyACM0 --camera 0 \
        --robot-id my_follower --task "Pick up one cube and stack it on top of the other cube"

Safety: start with --dry-run (the arm holds still; checks camera, dreams and timing), keep
a hand on the power switch, and keep --max-relative-target. On exit LeRobot disables
torque, so the arm goes limp unless --keep-torque is given.
"""

import argparse
import math
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from dino import DinoEncoder
from vae_model import build_vae
from wam import WAMDiT, wam_sample

JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']  # state/action order


def load_model(source, device):
    """(checkpoint, model, vae) from a run folder, a folder with wam.pt + vae.pt, or a Hub repo id."""
    path = Path(source)
    if (path / 'wam' / 'best.pt').exists():  # a train_wam.py run
        checkpoint = torch.load(path / 'wam' / 'best.pt', map_location=device, weights_only=False)
        vae_path = checkpoint['vae_checkpoint']
    else:
        if (path / 'wam.pt').exists():
            wam_path, vae_path = path / 'wam.pt', path / 'vae.pt'
        else:
            from huggingface_hub import hf_hub_download
            wam_path, vae_path = (hf_hub_download(source, name) for name in ('wam.pt', 'vae.pt'))
        checkpoint = torch.load(wam_path, map_location=device, weights_only=True)
    model = WAMDiT.from_config(checkpoint['config']['model']).to(device).eval()
    model.load_state_dict(checkpoint['model_state_dict'])
    vae_checkpoint = torch.load(vae_path, map_location=device, weights_only=True)
    vae = build_vae(vae_checkpoint['config']['model']).to(device).eval()
    vae.load_state_dict(vae_checkpoint['model_state_dict'])
    vae.image_size = vae_checkpoint['config']['model']['image_size']
    return checkpoint, model, vae


def to_frame(image, size):
    """Camera image -> training format: center square crop, resized (as convert_lerobot.py)."""
    image = Image.fromarray(image)
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    return np.asarray(image.crop((left, top, left + side, top + side)).resize((size, size), Image.BILINEAR))


def ensemble_actions(chunks, start_step, count, coeff):
    """Average the relative actions predicted for each control step, oldest first."""
    averaged = []
    for step in range(start_step, start_step + count):
        predictions = [actions[step - start] for start, actions in chunks if start <= step < start + len(actions)]
        # Anchor the largest weight at 1 so the normalization is stable for either sign.
        ranks = range(len(predictions))
        if coeff < 0:
            ranks = ranks[::-1]
        weights = [math.exp(-abs(coeff) * rank) for rank in ranks]
        averaged.append(np.average(predictions, axis=0, weights=weights))
    return np.asarray(averaged, dtype=chunks[-1][1].dtype)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', help='Hugging Face repo id, folder with wam.pt + vae.pt, or run folder')
    parser.add_argument('--port', required=True, help='serial port of the follower arm, e.g. /dev/ttyACM0')
    parser.add_argument('--camera', default='0', help='OpenCV index or device path of the wrist camera')
    parser.add_argument('--robot-id', default='my_follower', help='calibration id used with lerobot-calibrate')
    parser.add_argument('--task', help='instruction (default: the first one the model was trained on)')
    parser.add_argument('--mode', choices=['joint', 'policy'], default='joint')
    parser.add_argument('--replan', type=int, default=4, help='actions executed per sampled chunk')
    parser.add_argument('--temporal-ensemble-coeff', type=float,
                        help='average overlapping actions (0: equal, positive: older, negative: newer)')
    parser.add_argument('--sample-steps', type=int, default=10, help='DDIM steps (training previews use 50)')
    parser.add_argument('--hz', type=float, default=15, help='control rate (the training data rate)')
    parser.add_argument('--max-steps', type=int, help='optional rollout step limit (default: run until stopped)')
    parser.add_argument('--max-relative-target', type=float, default=20.0,
                        help='per-command joint step limit (training targets reach ~19 from the state)')
    parser.add_argument('--dry-run', action='store_true', help='plan and dream, but hold the arm still')
    parser.add_argument('--keep-torque', action='store_true', help='keep torque on after exit')
    parser.add_argument('--no-window', action='store_true', help='record the MP4 only')
    parser.add_argument('--out', type=Path, default=Path('rollouts'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    coeff = args.temporal_ensemble_coeff
    if coeff is not None and not math.isfinite(coeff):
        parser.error('--temporal-ensemble-coeff must be finite')
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    device = torch.device(args.device)
    checkpoint, model, vae = load_model(args.model, device)
    config, stats = checkpoint['config'], checkpoint['stats']
    settings, K, chunk, F = config['train'], config['model']['history_len'], config['model']['action_chunk'], model.frame_chunk
    if settings['proprio_source'] != 'state' or not settings.get('relative_actions'):
        raise SystemExit('Expected a model trained on LeRobot joint states with relative actions')
    if not 1 <= args.replan <= min(chunk, F):
        parser.error(f'--replan must be between 1 and {min(chunk, F)}')
    to_device = lambda value: value.to(device)
    latent_mean, latent_std = map(to_device, stats['latent'])
    a_mean, a_std = to_device(stats['action_mean']), to_device(stats['action_std'])
    o_mean, o_std = to_device(stats['proprio_mean']), to_device(stats['proprio_std'])
    alpha_bars = torch.cumprod(1 - checkpoint['betas'].to(device), dim=0)
    steps = args.sample_steps
    prompt = args.task or next(iter(stats['instructions']))
    if prompt not in stats['instructions']:
        parser.error(f'No embedding for "{prompt}". Trained instructions: ' + ' | '.join(stats['instructions']))
    task_vector = ((stats['instructions'][prompt] - stats['text_mean']) / stats['text_scale']).to(device)[None]
    pad = np.asarray(settings['pad_action'], dtype=np.float32)
    size = vae.image_size
    generator = torch.Generator(device=device).manual_seed(args.seed)
    dino = DinoEncoder(config['model']['dino_model'], device) if config['model'].get('dino_model') else None

    def plan(frames, past, state):
        """Relative action chunk [A, joints] and the dreamed frames [F, size, size, 3] (uint8)."""
        images = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float().to(device) / 255
        history = ((vae.encoder(images)[0] - latent_mean) / latent_std)[None]
        past = ((torch.from_numpy(np.stack(past)).to(device) - a_mean) / a_std)[None]
        state = ((torch.from_numpy(state).to(device) - o_mean) / o_std)[None]
        features = dino(frames[-1][None]).to(device) if dino else None  # DINO features of the current frame
        sample = lambda mode, actions=None: wam_sample(
            model, (1,) + tuple(history.shape[2:]), (1, chunk, len(a_mean)), len(o_mean), alpha_bars, steps,
            mode, task_vector, history, past, state, actions=actions, generator=generator, dino=features)
        z, actions, _ = sample(args.mode)
        if args.mode == 'policy':  # imagine where these actions lead
            z, _, _ = sample('world', actions)
        dream = vae.decoder(z.view(F, -1, *z.shape[2:]) * latent_std + latent_mean).clamp(0, 1)
        return (actions[0] * a_std + a_mean).cpu().numpy(), (dream * 255).byte().permute(0, 2, 3, 1).cpu().numpy()

    camera = int(args.camera) if args.camera.isdigit() else args.camera
    robot = SO101Follower(SO101FollowerConfig(
        port=args.port, id=args.robot_id, max_relative_target=args.max_relative_target, use_degrees=True,
        disable_torque_on_disconnect=not args.keep_torque,
        cameras={'wrist': OpenCVCameraConfig(index_or_path=camera, fps=30, width=640, height=480)}))
    robot.connect()

    def observe():
        observation = robot.get_observation()
        state = np.array([observation[f'{joint}.pos'] for joint in JOINTS], dtype=np.float32)
        return to_frame(observation['wrist'], size), state

    args.out.mkdir(parents=True, exist_ok=True)
    video_path = args.out / f'so101_{datetime.now():%Y%m%d_%H%M%S}.mp4'
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*'mp4v'), args.hz, (2 * size, size))
    frame, state = observe()
    frames, past = [frame] * K, [pad] * (K - 1)  # start padding, as in training
    action_chunks = deque()
    dream_label = 'dream' if coeff is None else 'dream (latest plan)'
    ensemble_description = '' if coeff is None else f' | temporal ensemble coefficient {coeff:g}'
    print(f'"{prompt}" | {args.mode} mode, {steps} DDIM steps, replan every {args.replan}'
          f'{ensemble_description}{" | DRY RUN: arm holds still" if args.dry_run else ""}'
          ' | press q in the window or Ctrl+C in the terminal to stop', flush=True)
    opencv_window = not args.no_window and (
        not hasattr(cv2, 'currentUIFramework') or bool(cv2.currentUIFramework())
    )
    pygame = None
    step, period = 0, 1 / args.hz
    try:
        if not args.no_window and not opencv_window:
            import pygame

            pygame.display.init()
            window = pygame.display.set_mode((4 * size, 2 * size))
            pygame.display.set_caption('Cosmo WAM: live | dream')
        while args.max_steps is None or step < args.max_steps:
            start = time.perf_counter()
            deltas, dream = plan(frames, past, state)
            planning = time.perf_counter() - start
            actions_to_execute = args.replan
            if args.max_steps is not None:
                actions_to_execute = min(actions_to_execute, args.max_steps - step)
            if coeff is not None:
                while action_chunks and action_chunks[0][0] + len(action_chunks[0][1]) <= step:
                    action_chunks.popleft()
                action_chunks.append((step, deltas))
                deltas = ensemble_actions(action_chunks, step, actions_to_execute, coeff)
            for k in range(actions_to_execute):
                start = time.perf_counter()
                if args.dry_run:
                    executed = pad  # nothing sent
                else:
                    target = state + deltas[k]
                    target[-1] = np.clip(target[-1], 0, 100)  # gripper range
                    sent = robot.send_action({f'{joint}.pos': float(v) for joint, v in zip(JOINTS, target)})
                    executed = np.array([sent[f'{joint}.pos'] for joint in JOINTS], dtype=np.float32) - state
                time.sleep(max(0.0, period - (time.perf_counter() - start)))
                frame, state = observe()
                frames, past = frames[1:] + [frame], past[1:] + [executed]
                view = cv2.cvtColor(np.concatenate([frame, dream[k]], axis=1), cv2.COLOR_RGB2BGR)
                writer.write(view)
                step += 1
                if not args.no_window:
                    view = cv2.resize(view, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
                    for x, text in ((10, 'live'), (2 * size + 10, dream_label)):
                        cv2.putText(view, text, (x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                    if opencv_window:
                        cv2.imshow('Cosmo WAM: live | dream', view)
                        stop = cv2.waitKey(1) & 0xFF == ord('q')
                    else:
                        rgb = cv2.cvtColor(view, cv2.COLOR_BGR2RGB).swapaxes(0, 1)
                        window.blit(pygame.surfarray.make_surface(rgb), (0, 0))
                        pygame.display.flip()
                        stop = any(
                            event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_q)
                            for event in pygame.event.get()
                        )
                    if stop:
                        raise KeyboardInterrupt
            if step % (10 * args.replan) == 0:
                print(f'step {step}: planning {planning * 1000:.0f} ms, '
                      f'largest planned joint step {np.abs(deltas[:actions_to_execute]).max():.1f}', flush=True)
    except KeyboardInterrupt:
        print('Stopped')
    finally:
        writer.release()
        robot.disconnect()
        if opencv_window:
            cv2.destroyAllWindows()
        if pygame is not None:
            pygame.display.quit()
        print(f'Saved {step} steps to {video_path.resolve()}')


if __name__ == '__main__':
    main()
