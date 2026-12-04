"""World-action model (WAM): one diffusion transformer that predicts what happens next.

Inputs: the last K camera frames (as VAE latents), the K-1 actions between them, the current
robot state and a task instruction. The model denoises three outputs at once:

    the next F frames      [B, F*C, H, W]   (F latent frames stacked as channels)
    the next F states      [B, F, obs]
    the next A actions     [B, A, act]

Frames/states and actions have separate diffusion timesteps, so one network has three uses:

    world model   actions given (clean, t_act = 0)         -> generates frames and states
    policy        observations kept at maximum noise        -> generates actions
    joint         one shared timestep                       -> generates everything

Architecture (a DiT with adaLN-Zero conditioning):

    tokens        [ frame patches | A action tokens | F state tokens ]
                  frame patches = patchify(noisy future frames, encoded history) as channels
    conditioning  one vector per sample, the sum of: observation timestep, action timestep,
                  instruction, past actions, current state and the history-noise level
    blocks        self-attention + MLP over all tokens; the conditioning sets each
                  sub-layer's scale, shift and gate (adaLN-Zero)
    heads         frame tokens -> latent grid, action tokens -> actions, state tokens -> states

Optional observation inputs (off by default; both start as a no-op when fine-tuning):
    current_frame  the latest history frame, uncompressed, as extra patch-embedding channels
    dino_dim       DINOv2 features of the current frame (dino.py), projected and added to the frame tokens

Module and parameter names are kept stable so that existing checkpoints load.
"""

import inspect
import math

import torch
import torch.nn as nn


# --- Building blocks ---------------------------------------------------------------------

class SinusoidalTimeEmbedding(nn.Module):
    """DiT-style timestep embedding: fixed sinusoidal features, then a learned MLP.
    Nearby timesteps get similar features, so they share what they learn."""
    def __init__(self, d_model: int, freq_dim: int = 256, max_period: float = 10000.0):
        super().__init__()
        half = freq_dim // 2
        self.register_buffer('freqs', torch.exp(-math.log(max_period) * torch.arange(half) / half))
        self.mlp = nn.Sequential(nn.Linear(freq_dim, d_model), nn.SiLU(), nn.Linear(d_model, d_model))

    def forward(self, t):
        args = t.float()[:, None] * self.freqs[None]
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))


class PositionEncoding(nn.Module):
    """Fixed sinusoidal position encoding added to the frame-patch tokens."""
    def __init__(self, d_model: int, seq_len: int):
        super().__init__()
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe = torch.zeros(seq_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # [1, seq_len, d_model]

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class PatchEmbedding(nn.Module):
    """[B, C, H, W] latent grid -> [B, (H/p)*(W/p), d_model] tokens (non-overlapping pxp patches)."""
    def __init__(self, in_channels: int, d_model: int, patch_size: int = 2):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, d_model, kernel_size=patch_size, stride=patch_size)

    def forward(self, z):
        return self.proj(z).flatten(2).transpose(1, 2)


class HistoryEncoder(nn.Module):
    """Compresses the K history latents [B, K, C, H, W] into one C-channel map (1x1 convolutions)."""
    def __init__(self, history_len: int, in_channels_z: int):
        super().__init__()
        hidden = max(1, history_len // 2) * in_channels_z
        self.hist_encoder = nn.Sequential(
            nn.Conv2d(history_len * in_channels_z, hidden, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(hidden, in_channels_z, kernel_size=1))

    def forward(self, history):
        B, K, C, H, W = history.shape
        return self.hist_encoder(history.reshape(B, K * C, H, W))


class MultiHeadAttention(nn.Module):
    """Plain multi-head self-attention over all tokens."""
    def __init__(self, d_model: int, heads: int, dropout: float):
        super().__init__()
        assert heads > 0 and d_model % heads == 0
        self.d_model, self.heads, self.d_k = d_model, heads, d_model // heads
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, N, _ = x.shape
        split = lambda t: t.view(B, N, self.heads, self.d_k).transpose(1, 2)  # [B, heads, N, d_k]
        q, k, v = split(self.W_Q(x)), split(self.W_K(x)), split(self.W_V(x))
        weights = (q @ k.transpose(-2, -1) / math.sqrt(self.d_k)).softmax(dim=-1)
        out = self.dropout(weights) @ v
        return self.W_O(out.transpose(1, 2).reshape(B, N, self.d_model))


class DiT_Block(nn.Module):
    """Transformer block with adaLN-Zero conditioning (as in DiT). The conditioning vector sets
    a scale, shift and gate for the attention and for the MLP. The gates start at zero, so every
    block starts as the identity and training opens them gradually."""
    def __init__(self, d_model: int, heads: int, dropout: float):
        super().__init__()
        self.MHA = MultiHeadAttention(d_model, heads, dropout)
        self.layer_norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.layer_norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ffn = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))
        self.cond_mlp = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model))
        nn.init.zeros_(self.cond_mlp[-1].weight)
        nn.init.zeros_(self.cond_mlp[-1].bias)

    def forward(self, x, cond):
        # x: tokens [B, N, D]; cond: [B, D] -> six [B, 1, D] modulation vectors
        scale1, shift1, gate1, scale2, shift2, gate2 = self.cond_mlp(cond).unsqueeze(1).chunk(6, dim=-1)
        x = x + gate1 * self.MHA(self.layer_norm1(x) * (1 + scale1) + shift1)
        x = x + gate2 * self.ffn(self.layer_norm2(x) * (1 + scale2) + shift2)
        return x


# --- The model ---------------------------------------------------------------------------

class WAMDiT(nn.Module):
    """The world-action model; see the module docstring for the design."""
    def __init__(self, d_model: int, heads: int, seq_len: int, dropout: float, no_dit_blocks: int, in_channels_z: int,
                 patch_size: int, no_actions: int, obs_len: int, history_len: int, text_dim: int,
                 action_chunk: int = 8, frame_chunk: int = 1, history_noise: bool = True,
                 current_frame: bool = False, dino_dim: int = 0,
                 cond_mlp: bool = False, cond_mlp_hidden_dim: int | None = None, cond_mlp_layers: int = 2):
        super().__init__()
        if cond_mlp and cond_mlp_layers < 1:
            raise ValueError(f'cond_mlp_layers must be >= 1, got {cond_mlp_layers}')
        self.frame_chunk, self.action_chunk, self.current_frame = frame_chunk, action_chunk, current_frame

        # Tokens. Frame patches see the F noisy future frames and the encoded history as channels
        # (plus, optionally, the latest frame uncompressed).
        self.history_encoder = HistoryEncoder(history_len, in_channels_z)
        in_channels = (frame_chunk + 1 + int(current_frame)) * in_channels_z
        self.patch_embedding = PatchEmbedding(in_channels, d_model, patch_size)
        self.pe = PositionEncoding(d_model, seq_len)
        self.action_in = nn.Linear(no_actions, d_model)
        self.action_pos = nn.Parameter(torch.randn(1, action_chunk, d_model) * 0.02)
        self.proprio_in = nn.Linear(obs_len, d_model)
        self.proprio_pos = nn.Parameter(torch.randn(1, frame_chunk, d_model) * 0.02)

        # Conditioning, summed into one vector: two diffusion timesteps, the instruction (a frozen
        # language-model embedding), the K-1 past actions, the current state and the noise level
        # that training adds to the history (augmentation), embedded like a timestep.
        self.time_embedding = SinusoidalTimeEmbedding(d_model)         # frames and states
        self.action_time_embedding = SinusoidalTimeEmbedding(d_model)  # actions
        self.text_projection = nn.Sequential(nn.Linear(text_dim, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.past_action_encoder = nn.Sequential(
            nn.Linear(max(1, history_len - 1) * no_actions, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.proprio_encoder = nn.Sequential(nn.Linear(obs_len, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.history_noise_embedding = SinusoidalTimeEmbedding(d_model) if history_noise else None
        self.cond_mlp = cond_mlp
        if cond_mlp:
            hidden_dim = d_model if cond_mlp_hidden_dim is None else cond_mlp_hidden_dim
            self.cond_input_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(6)])
            dims = [6 * d_model] + [hidden_dim] * (cond_mlp_layers - 1) + [d_model]
            layers = []
            for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:])):
                if i > 0:
                    layers.append(nn.SiLU())
                layers.append(nn.Linear(in_d, out_d))
            # Zero-init residual output so fine-tuning starts identical to base_sum.
            nn.init.zeros_(layers[-1].weight)
            nn.init.zeros_(layers[-1].bias)
            self.cond_mix_mlp = nn.Sequential(*layers)
        # Optional DINOv2 features of the current frame, added per frame token (zero-initialized).
        self.dino_projection = None
        if dino_dim:
            self.dino_projection = nn.Sequential(nn.LayerNorm(dino_dim), nn.Linear(dino_dim, d_model))
            nn.init.zeros_(self.dino_projection[1].weight)
            nn.init.zeros_(self.dino_projection[1].bias)

        # Transformer and output heads.
        self.Dit_backbone = nn.ModuleList([DiT_Block(d_model, heads, dropout) for _ in range(no_dit_blocks)])
        self.layer_norm = nn.LayerNorm(d_model)
        self.out_layer = nn.Linear(d_model, patch_size * patch_size * frame_chunk * in_channels_z)
        self.action_out = nn.Linear(d_model, no_actions)
        self.proprio_out = nn.Linear(d_model, obs_len)

    @classmethod
    def from_config(cls, config):
        """Build from a config/checkpoint dict, ignoring keys of removed options."""
        names = inspect.signature(cls.__init__).parameters
        return cls(**{key: value for key, value in config.items() if key in names})

    def forward(self, frames, actions, next_states, t_obs, t_act, text, history, past_actions, state, history_noise=None,
                dino=None):
        """One denoising step: the v-prediction for each noisy input.

        frames        noisy next F frame latents, stacked as channels    [B, F*C, H, W]
        actions       noisy next A actions                                [B, A, act]
        next_states   noisy next F robot states                           [B, F, obs]
        t_obs, t_act  timesteps of frames+states and of actions           [B]
        text          instruction embedding                               [B, text_dim]
        history       the last K frame latents                            [B, K, C, H, W]
        past_actions  the K-1 actions between the history frames          [B, K-1, act]
        state         current robot state                                 [B, obs]
        history_noise noise level added to the history in training        [B] (None: 0)
        dino          DINOv2 features of the current frame (if dino_dim)   [B, frame tokens, dino_dim]
        Returns (frames, actions, next_states) v-predictions, shaped like the inputs.
        """
        B, FC, H, W = frames.shape
        p = self.patch_embedding.proj.kernel_size[0]

        # Can try history as separate tokens in the future
        inputs = [frames, self.history_encoder(history)] + ([history[:, -1]] if self.current_frame else [])
        # Can try different patch embeddings for the inputs in the future
        frame_tokens = self.pe(self.patch_embedding(torch.cat(inputs, dim=1)))
        if self.dino_projection is not None:
            # Can try dino tokens added directly for cross attention layer
            frame_tokens = frame_tokens + self.dino_projection(dino.float())
        action_tokens = self.action_in(actions) + self.action_pos
        state_tokens = self.proprio_in(next_states) + self.proprio_pos
        x = torch.cat([frame_tokens, action_tokens, state_tokens], dim=1)
        n_frame, n_action = frame_tokens.shape[1], self.action_chunk

        if self.cond_mlp:
            t_obs_emb = self.time_embedding(t_obs)
            t_act_emb = self.action_time_embedding(t_act)
            text_emb = self.text_projection(text)
            past_emb = self.past_action_encoder(past_actions.flatten(1))
            proprio_emb = self.proprio_encoder(state)
            if self.history_noise_embedding is not None:
                level = history_noise if history_noise is not None else torch.zeros(B, device=frames.device)
                hn_emb = self.history_noise_embedding(level * 1000)
            else:
                hn_emb = torch.zeros_like(t_obs_emb)
            embs = (t_obs_emb, t_act_emb, text_emb, past_emb, proprio_emb, hn_emb)
            base_sum = t_obs_emb + t_act_emb + text_emb + past_emb + proprio_emb + hn_emb
            normed = torch.cat([norm(e) for norm, e in zip(self.cond_input_norms, embs)], dim=-1)
            cond = base_sum + self.cond_mix_mlp(normed)
        else:
            # Can test a concatenation version instead of summation.
            cond = (self.time_embedding(t_obs) + self.action_time_embedding(t_act) + self.text_projection(text)
                    + self.past_action_encoder(past_actions.flatten(1)) + self.proprio_encoder(state))
            if self.history_noise_embedding is not None:
                level = history_noise if history_noise is not None else torch.zeros(B, device=frames.device)
                cond = cond + self.history_noise_embedding(level * 1000)  # noise std in [0, 1) -> timestep scale

        for block in self.Dit_backbone:
            x = block(x, cond)
        x = self.layer_norm(x)

        # Frame tokens back to the latent grid: [B, (H/p)*(W/p), p*p*F*C] -> [B, F*C, H, W].
        patches = self.out_layer(x[:, :n_frame])
        frames_v = patches.reshape(B, H // p, W // p, p, p, FC).permute(0, 5, 1, 3, 2, 4).reshape(B, FC, H, W)
        actions_v = self.action_out(x[:, n_frame:n_frame + n_action])
        states_v = self.proprio_out(x[:, n_frame + n_action:])
        return frames_v, actions_v, states_v


# --- Sampling ----------------------------------------------------------------------------

def v_to_x0_eps(x_t, v, alpha_bar):
    """Convert a v-prediction to (clean sample, noise); alpha_bar broadcasts against x_t."""
    a, s = alpha_bar.sqrt(), (1 - alpha_bar).sqrt()
    return a * x_t - s * v, s * x_t + a * v


def ddim_step(x_t, v, alpha_bar, alpha_bar_prev):
    """Deterministic DDIM update from the current timestep to the previous sampled one."""
    x0, eps = v_to_x0_eps(x_t, v, alpha_bar)
    return alpha_bar_prev.sqrt() * x0 + (1 - alpha_bar_prev).sqrt() * eps


@torch.no_grad()
def wam_sample(model, frame_shape, action_shape, proprio_dim, alpha_bars, steps, mode, text, history,
               past_actions, state, history_noise=None, actions=None, generator=None, dino=None):
    """Generate with deterministic DDIM (`steps` evenly spaced timesteps).

    mode 'world':  `actions` are given (clean); returns (frames, None, next_states)
    mode 'policy': frames and states stay pure noise; returns (None, actions, None)
    mode 'joint':  returns (frames, actions, next_states)
    frame_shape is one frame [B, C, H, W]; frames come back as [B, F*C, H, W], actions as
    [B, A, act], states as [B, F, obs] (F = model.frame_chunk, A from action_shape).
    """
    device = alpha_bars.device
    B, T, F = frame_shape[0], len(alpha_bars), model.frame_chunk
    noise = lambda shape: torch.randn(shape, device=device, generator=generator)
    frames = noise((B, F * frame_shape[1], *frame_shape[2:]))
    next_states = noise((B, F, proprio_dim))
    acts = actions.clone() if mode == 'world' else noise(action_shape)

    timesteps = torch.linspace(T - 1, 0, steps, device=device).round().long()
    t_max = torch.full((B,), T - 1, device=device, dtype=torch.long)  # policy: observations stay pure noise
    t_clean = torch.zeros(B, device=device, dtype=torch.long)       # world model: actions are clean
    for i, t in enumerate(timesteps):
        t_batch = t.expand(B)
        t_obs = t_max if mode == 'policy' else t_batch
        t_act = t_clean if mode == 'world' else t_batch
        v_frames, v_actions, v_states = model(frames, acts, next_states, t_obs, t_act, text, history,
                                              past_actions, state, history_noise, dino)
        ab = alpha_bars[t]
        ab_prev = alpha_bars[timesteps[i + 1]] if i + 1 < steps else torch.ones((), device=device)
        if mode != 'policy':
            frames, next_states = ddim_step(frames, v_frames, ab, ab_prev), ddim_step(next_states, v_states, ab, ab_prev)
        if mode != 'world':
            acts = ddim_step(acts, v_actions, ab, ab_prev)
    return (None if mode == 'policy' else frames, None if mode == 'world' else acts,
            None if mode == 'policy' else next_states)
