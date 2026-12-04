"""Frozen DINOv2 features of camera frames, pooled to the WAM's frame-token grid.

An optional observation input for the WAM (`wam.model.dino_model`): pretrained, lighting-robust
features of the current frame, added to the frame tokens. They only condition the model; frames
are still generated in VAE latent space.
"""

import torch
import torch.nn.functional as F

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class DinoEncoder:
    def __init__(self, name, device, grid=8):
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained(name).to(device).eval().requires_grad_(False)
        self.name, self.dim, self.grid, self.device = name, self.model.config.hidden_size, grid, device
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, images):
        """uint8 frames [B, H, W, 3] (numpy or tensor) -> features [B, grid*grid, dim] (float16, CPU)."""
        x = torch.as_tensor(images).to(self.device).permute(0, 3, 1, 2).float() / 255
        x = (F.interpolate(x, size=224, mode='bilinear', antialias=True, align_corners=False) - self.mean) / self.std
        patches = self.model(pixel_values=x).last_hidden_state[:, 1:]  # drop CLS: [B, 16*16, dim]
        side = int(patches.shape[1] ** 0.5)
        grid = patches.transpose(1, 2).reshape(len(x), self.dim, side, side)
        return F.adaptive_avg_pool2d(grid, self.grid).flatten(2).transpose(1, 2).half().cpu()  # row-major like patch tokens
