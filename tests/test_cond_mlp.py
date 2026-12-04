"""Tests for WAMDiT residual conditioning MLP (`cond_mlp`), config defaults, and fine-tuning."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from train_wam import load_pretrained
from utils import get_config
from vae_model import build_vae
from wam import WAMDiT


def make_model_kwargs(**overrides):
    kwargs = dict(
        d_model=64,
        heads=4,
        seq_len=16,
        dropout=0.0,
        no_dit_blocks=2,
        in_channels_z=8,
        patch_size=2,
        no_actions=7,
        obs_len=7,
        history_len=4,
        text_dim=32,
        action_chunk=4,
        frame_chunk=2,
        history_noise=True,
        current_frame=False,
        dino_dim=0,
    )
    kwargs.update(overrides)
    return kwargs


def make_dummy_inputs(batch=2, kwargs=None, seed=0):
    kw = kwargs or make_model_kwargs()
    g = torch.Generator().manual_seed(seed)
    H = W = 8  # (8 / patch_size=2)^2 = 16 == seq_len
    return (
        torch.randn(batch, kw['frame_chunk'] * kw['in_channels_z'], H, W, generator=g),
        torch.randn(batch, kw['action_chunk'], kw['no_actions'], generator=g),
        torch.randn(batch, kw['frame_chunk'], kw['obs_len'], generator=g),
        torch.randint(0, 1000, (batch,), generator=g),
        torch.randint(0, 1000, (batch,), generator=g),
        torch.randn(batch, kw['text_dim'], generator=g),
        torch.randn(batch, kw['history_len'], kw['in_channels_z'], H, W, generator=g),
        torch.randn(batch, max(1, kw['history_len'] - 1), kw['no_actions'], generator=g),
        torch.randn(batch, kw['obs_len'], generator=g),
        torch.rand(batch, generator=g) * 0.7,
    )


def original_forward_reference(model, frames, actions, next_states, t_obs, t_act, text, history, past_actions, state,
                               history_noise=None, dino=None):
    """Exact pre-cond_mlp forward pass on main for bit-for-bit invariance checking."""
    B, FC, H, W = frames.shape
    p = model.patch_embedding.proj.kernel_size[0]
    inputs = [frames, model.history_encoder(history)] + ([history[:, -1]] if model.current_frame else [])
    frame_tokens = model.pe(model.patch_embedding(torch.cat(inputs, dim=1)))
    if model.dino_projection is not None:
        frame_tokens = frame_tokens + model.dino_projection(dino.float())
    action_tokens = model.action_in(actions) + model.action_pos
    state_tokens = model.proprio_in(next_states) + model.proprio_pos
    x = torch.cat([frame_tokens, action_tokens, state_tokens], dim=1)
    n_frame, n_action = frame_tokens.shape[1], model.action_chunk

    cond = (model.time_embedding(t_obs) + model.action_time_embedding(t_act) + model.text_projection(text)
            + model.past_action_encoder(past_actions.flatten(1)) + model.proprio_encoder(state))
    if model.history_noise_embedding is not None:
        level = history_noise if history_noise is not None else torch.zeros(B, device=frames.device)
        cond = cond + model.history_noise_embedding(level * 1000)

    for block in model.Dit_backbone:
        x = block(x, cond)
    x = model.layer_norm(x)

    patches = model.out_layer(x[:, :n_frame])
    frames_v = patches.reshape(B, H // p, W // p, p, p, FC).permute(0, 5, 1, 3, 2, 4).reshape(B, FC, H, W)
    actions_v = model.action_out(x[:, n_frame:n_frame + n_action])
    states_v = model.proprio_out(x[:, n_frame + n_action:])
    return frames_v, actions_v, states_v


class CondMLPTests(unittest.TestCase):
    def test_config_default_off_and_legacy_from_config(self):
        cfg = get_config(str(REPO_ROOT / 'config.yaml'))['wam']['model']
        self.assertFalse(cfg['cond_mlp'])
        self.assertEqual(cfg['cond_mlp_hidden_dim'], 512)
        self.assertEqual(cfg['cond_mlp_layers'], 2)
        self.assertFalse(cfg['current_frame'])
        self.assertIsNone(cfg['dino_model'])

        legacy_cfg = make_model_kwargs()
        model = WAMDiT.from_config(legacy_cfg)
        self.assertFalse(model.cond_mlp)
        self.assertFalse(hasattr(model, 'cond_input_norms'))
        self.assertFalse(hasattr(model, 'cond_mix_mlp'))

    def test_default_invariance_bit_for_bit(self):
        torch.manual_seed(123)
        kw = make_model_kwargs(cond_mlp=False)
        model = WAMDiT(**kw).eval()
        inputs = make_dummy_inputs(batch=3, kwargs=kw, seed=42)

        with torch.no_grad():
            actual = model(*inputs)
            expected = original_forward_reference(model, *inputs)

        for a, e in zip(actual, expected):
            self.assertTrue(torch.equal(a, e), 'cond_mlp=False output must be bit-for-bit identical')

    def test_zero_init_checkpoint_equivalence(self):
        ablation_configs = [
            dict(d_model=64, cond_mlp_layers=2, cond_mlp_hidden_dim=256),
            dict(d_model=64, cond_mlp_layers=2, cond_mlp_hidden_dim=512),
            dict(d_model=64, cond_mlp_layers=3, cond_mlp_hidden_dim=1024),
            dict(d_model=64, cond_mlp_layers=2, cond_mlp_hidden_dim=None),
            dict(d_model=64, cond_mlp_layers=1, cond_mlp_hidden_dim=128),
        ]
        for cfg in ablation_configs:
            with self.subTest(cfg=cfg):
                torch.manual_seed(7)
                base_kw = make_model_kwargs(d_model=cfg['d_model'], cond_mlp=False)
                base_model = WAMDiT(**base_kw).eval()

                mlp_kw = make_model_kwargs(**cfg, cond_mlp=True)
                mlp_model = WAMDiT(**mlp_kw).eval()
                load_pretrained(mlp_model, base_model.state_dict())

                self.assertEqual(len(mlp_model.cond_input_norms), 6)
                self.assertTrue(torch.equal(mlp_model.cond_mix_mlp[-1].weight, torch.zeros_like(mlp_model.cond_mix_mlp[-1].weight)))
                self.assertTrue(torch.equal(mlp_model.cond_mix_mlp[-1].bias, torch.zeros_like(mlp_model.cond_mix_mlp[-1].bias)))

                inputs = make_dummy_inputs(batch=2, kwargs=base_kw, seed=99)
                with torch.no_grad():
                    out_base = base_model(*inputs)
                    out_mlp = mlp_model(*inputs)

                for a, b in zip(out_mlp, out_base):
                    self.assertTrue(torch.allclose(a, b, atol=1e-6), f'max diff: {(a - b).abs().max().item()}')

    def test_gradient_flow_and_divergence_after_steps(self):
        for layers, hidden in [(2, 128), (3, 256)]:
            with self.subTest(layers=layers, hidden=hidden):
                torch.manual_seed(11)
                base_kw = make_model_kwargs(cond_mlp=False)
                base_model = WAMDiT(**base_kw).eval()

                mlp_kw = make_model_kwargs(cond_mlp=True, cond_mlp_layers=layers, cond_mlp_hidden_dim=hidden)
                mlp_model = WAMDiT(**mlp_kw).train()
                load_pretrained(mlp_model, base_model.state_dict())

                optimizer = torch.optim.AdamW(mlp_model.parameters(), lr=1e-2)
                inputs = make_dummy_inputs(batch=4, kwargs=mlp_kw, seed=5)

                # From scratch, adaLN-Zero in DiT_Block opens on step 0 and cond_mix_mlp[-1] opens on step 1.
                for step in range(3):
                    optimizer.zero_grad(set_to_none=True)
                    frames, actions, states = mlp_model(*inputs)
                    loss = frames.pow(2).mean() + actions.pow(2).mean() + states.pow(2).mean()
                    loss.backward()

                    if step == 2:
                        for idx, norm in enumerate(mlp_model.cond_input_norms):
                            self.assertIsNotNone(norm.weight.grad, f'norm {idx} weight grad missing')
                            self.assertIsNotNone(norm.bias.grad, f'norm {idx} bias grad missing')
                            self.assertTrue(torch.isfinite(norm.weight.grad).all())
                            self.assertTrue(torch.isfinite(norm.bias.grad).all())
                            self.assertGreater(norm.weight.grad.abs().max().item(), 0.0)
                            self.assertGreater(norm.bias.grad.abs().max().item(), 0.0)

                        linear_layers = [m for m in mlp_model.cond_mix_mlp if isinstance(m, torch.nn.Linear)]
                        self.assertEqual(len(linear_layers), layers)
                        for l_idx, layer in enumerate(linear_layers):
                            self.assertIsNotNone(layer.weight.grad, f'linear {l_idx} weight grad missing')
                            self.assertIsNotNone(layer.bias.grad, f'linear {l_idx} bias grad missing')
                            self.assertTrue(torch.isfinite(layer.weight.grad).all())
                            self.assertTrue(torch.isfinite(layer.bias.grad).all())
                            self.assertGreater(layer.weight.grad.abs().max().item(), 0.0)
                            self.assertGreater(layer.bias.grad.abs().max().item(), 0.0)

                    optimizer.step()

                mlp_model.eval()
                with torch.no_grad():
                    out_base = base_model(*inputs)
                    out_mlp = mlp_model(*inputs)
                diffs = [(a - b).abs().max().item() for a, b in zip(out_mlp, out_base)]
                self.assertTrue(all(np.isfinite(d) and d > 1e-6 for d in diffs), f'expected smooth divergence, got {diffs}')

    def test_pretrained_checkpoint_loading_and_strict_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / 'pretrained.pt'
            torch.manual_seed(21)
            old_kw = make_model_kwargs(cond_mlp=False)
            old_model = WAMDiT(**old_kw).eval()
            torch.save({'epoch': 5, 'model_state_dict': old_model.state_dict(), 'raw_model_state_dict': None}, ckpt_path)

            loaded = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            new_kw = make_model_kwargs(cond_mlp=True, cond_mlp_hidden_dim=128, cond_mlp_layers=2)
            new_model = WAMDiT.from_config(new_kw).eval()
            load_pretrained(new_model, loaded['raw_model_state_dict'] or loaded['model_state_dict'])

            inputs = make_dummy_inputs(batch=2, kwargs=old_kw, seed=17)
            with torch.no_grad():
                old_out = old_model(*inputs)
                new_out = new_model(*inputs)
            for a, b in zip(new_out, old_out):
                self.assertTrue(torch.allclose(a, b, atol=1e-6))

            # Also verify combining optional main features (current_frame + dino_dim) with cond_mlp=True.
            combo_kw = make_model_kwargs(current_frame=True, dino_dim=16, cond_mlp=True, cond_mlp_hidden_dim=64, cond_mlp_layers=2)
            combo_model = WAMDiT.from_config(combo_kw).eval()
            load_pretrained(combo_model, loaded['model_state_dict'])
            with torch.no_grad():
                combo_out = combo_model(*inputs, dino=torch.randn(2, 16, 16))
            for a, b in zip(combo_out, old_out):
                self.assertTrue(torch.allclose(a, b, atol=1e-6))

            # Unexpected key must fail even for cond_mlp=True.
            bad_state = dict(loaded['model_state_dict'])
            bad_state['unexpected_weight'] = torch.zeros(1)
            with self.assertRaises(SystemExit):
                load_pretrained(new_model, bad_state)

            # Missing non-cond_mlp key must fail.
            missing_backbone = {k: v for k, v in loaded['model_state_dict'].items() if k != 'out_layer.weight'}
            with self.assertRaises(SystemExit):
                load_pretrained(new_model, missing_backbone)

            # Loading cond_mlp checkpoint into cond_mlp=False must fail.
            with self.assertRaises(SystemExit):
                load_pretrained(old_model, new_model.state_dict())

    def test_invalid_configurations(self):
        with self.assertRaises(ValueError):
            WAMDiT(**make_model_kwargs(cond_mlp=True, cond_mlp_layers=0))

    def test_train_wam_end_to_end_smoke_with_finetune(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / 'data'
            task_dir = data_dir / 'dummy_task'
            task_dir.mkdir(parents=True)

            # Tiny VAE matching image_size=64, depth=2 -> 16x16 latents -> patch_size=2 -> seq_len=64.
            vae_cfg = {'image_size': 64, 'latent_dim': 8, 'depth': 2, 'width': 8, 'res_blocks': 0, 'activation': 'relu'}
            vae = build_vae(vae_cfg)
            vae_ckpt = root / 'vae.pt'
            torch.save({'epoch': 1, 'config': {'model': vae_cfg}, 'model_state_dict': vae.state_dict()}, vae_ckpt)

            prompt = 'pick up the dummy block'
            emb_path = data_dir / 'instruction_embeddings.pt'
            torch.save({'embeddings': {prompt: torch.randn(16)}}, emb_path)

            rng = np.random.default_rng(0)
            T = 10
            for idx in range(3):
                frames = rng.integers(0, 255, size=(T + 1, 64, 64, 3), dtype=np.uint8)
                actions = rng.normal(size=(T, 7)).astype(np.float32)
                eef_pos = rng.normal(size=(T + 1, 3)).astype(np.float32)
                eef_quat = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (T + 1, 1))
                gripper_qpos = np.zeros((T + 1, 2), dtype=np.float32)
                dones = np.zeros(T, dtype=bool)
                dones[-1] = True
                truncated = np.zeros(T, dtype=bool)
                np.savez(
                    task_dir / f'episode_{idx:05d}.npz',
                    agentview_rgb=frames,
                    actions=actions,
                    eef_pos=eef_pos,
                    eef_quat=eef_quat,
                    gripper_qpos=gripper_qpos,
                    dones=dones,
                    truncated=truncated,
                    prompt=np.array(prompt),
                )

            def make_cfg(out_dir, cond_mlp, init_ckpt=None):
                return {
                    'wam': {
                        'model': {
                            'd_model': 32,
                            'heads': 4,
                            'no_dit_blocks': 1,
                            'dropout': 0.0,
                            'in_channels_z': 8,
                            'patch_size': 2,
                            'seq_len': 64,
                            'history_len': 4,
                            'frame_chunk': 2,
                            'action_chunk': 4,
                            'current_frame': False,
                            'dino_model': None,
                            'cond_mlp': cond_mlp,
                            'cond_mlp_hidden_dim': 48,
                            'cond_mlp_layers': 2,
                            'no_actions': 7,
                            'obs_len': 7,
                        },
                        'diffusion': {'num_timesteps': 10, 'beta_start': 1.0e-4, 'beta_end': 0.02},
                        'train': {
                            'data_dir': str(data_dir),
                            'camera': 'agentview_rgb',
                            'proprio_source': 'eef_pose',
                            'relative_actions': False,
                            'pad_action': [0, 0, 0, 0, 0, 0, -1.0],
                            'instruction_embeddings': str(emb_path),
                            'test_tasks': [],
                            'val_fraction': 0.34,
                            'vae_checkpoint': str(vae_ckpt),
                            'init_checkpoint': str(init_ckpt) if init_ckpt else None,
                            'keep_init_stats': bool(init_ckpt),
                            'output_dir': str(out_dir),
                            'latent_cache': None,
                            'lr': 1.0e-3,
                            'weight_decay': 0.01,
                            'batch_size': 4,
                            'epochs': 1,
                            'max_hours': None,
                            'seed': 42,
                            'ema_decay': 0.99,
                            'history_noise_max': 0.7,
                            'history_dropout': 0.2,
                            'start_padding': True,
                            'p_world_mode': 0.25,
                            'p_policy_mode': 0.25,
                            'action_loss_weight': 1.0,
                            'proprio_loss_weight': 1.0,
                            'sample_steps': 2,
                            'metric_windows': 2,
                            'preview_every': 1,
                            'save_every': 1,
                        },
                    }
                }

            pre_cfg = root / 'pre.yaml'
            pre_out = root / 'run_pre'
            pre_cfg.write_text(yaml.safe_dump(make_cfg(pre_out, cond_mlp=False)))
            res_pre = subprocess.run(
                [sys.executable, str(REPO_ROOT / 'train_wam.py'), '--config', str(pre_cfg), '--epochs', '1', '--max-batches', '2', '--device', 'cpu'],
                cwd=str(REPO_ROOT), capture_output=True, text=True,
            )
            self.assertEqual(res_pre.returncode, 0, msg=f'stdout:\n{res_pre.stdout}\nstderr:\n{res_pre.stderr}')
            self.assertTrue((pre_out / 'best.pt').exists())

            ft_cfg = root / 'ft.yaml'
            ft_out = root / 'run_ft'
            ft_cfg.write_text(yaml.safe_dump(make_cfg(ft_out, cond_mlp=True, init_ckpt=pre_out / 'best.pt')))
            res_ft = subprocess.run(
                [sys.executable, str(REPO_ROOT / 'train_wam.py'), '--config', str(ft_cfg), '--epochs', '1', '--max-batches', '2', '--device', 'cpu'],
                cwd=str(REPO_ROOT), capture_output=True, text=True,
            )
            self.assertEqual(res_ft.returncode, 0, msg=f'stdout:\n{res_ft.stdout}\nstderr:\n{res_ft.stderr}')
            self.assertTrue((ft_out / 'best.pt').exists())

            ckpt = torch.load(ft_out / 'best.pt', map_location='cpu', weights_only=False)
            reloaded = WAMDiT.from_config(ckpt['config']['model'])
            reloaded.load_state_dict(ckpt['model_state_dict'])
            self.assertTrue(reloaded.cond_mlp)


if __name__ == '__main__':
    unittest.main()
