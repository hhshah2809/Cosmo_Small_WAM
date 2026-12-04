# A script for various utility functions and classes

from datetime import datetime
import json
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import yaml

CONFIG_PATH = "config.yaml"

def get_config(config_path:str=CONFIG_PATH):
    with open(config_path,'r') as file:
        config = yaml.safe_load(file)
    return config

# Quaternions are (x, y, z, w), matching robosuite. Both functions work on [..., N] arrays.
def quat2axisangle(quat):
    # Same convention as robosuite.utils.transform_utils.quat2axisangle: angle in [0, 2*pi].
    w = np.clip(quat[..., 3:], -1.0, 1.0)
    den = np.sqrt(1.0 - w * w)
    safe = np.where(den < 1e-8, 1.0, den)
    return np.where(den < 1e-8, 0.0, quat[..., :3] * 2.0 * np.arccos(w) / safe)

def axisangle2quat(vec):
    angle = np.linalg.norm(vec, axis=-1, keepdims=True)
    safe = np.where(angle < 1e-8, 1.0, angle)
    axis = np.where(angle < 1e-8, 0.0, vec / safe)
    return np.concatenate([axis * np.sin(angle / 2), np.cos(angle / 2)], axis=-1)

def count_params(model):
    """Parameter counts for the whole model and each top-level submodule."""
    counts = {name: sum(p.numel() for p in child.parameters()) for name, child in model.named_children()}
    counts['total'] = sum(p.numel() for p in model.parameters())
    counts['trainable'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return counts

def write_run_info(output_dir, config_path, params, writer=None):
    """Record what produced a run: command, config, git commit and parameter counts."""
    def git(*args):
        try:
            return subprocess.run(['git', *args], capture_output=True, text=True,
                                  cwd=Path(__file__).parent).stdout.strip()
        except OSError:
            return ''
    info = {
        'started': datetime.now().isoformat(timespec='seconds'),
        'command': ' '.join(sys.argv), 'config': str(Path(config_path).resolve()),
        'git_commit': git('rev-parse', 'HEAD'), 'git_dirty': bool(git('status', '--porcelain')),
        'params': params,
    }
    (Path(output_dir) / 'run_info.json').write_text(json.dumps(info, indent=2) + '\n')
    if writer is not None:
        writer.add_text('run/info', f"```\n{json.dumps(info, indent=2)}\n```")
        writer.add_text('run/config', f"```\n{Path(config_path).read_text()}\n```")
    return info

def split_episodes(files, fraction, seed):
    """Shuffle whole episodes with a fixed seed and hold out a fraction: (train, val).
    Every trainer uses this, so the same directory, fraction and seed give the same split."""
    files = sorted(files)
    if fraction <= 0:  # train on everything
        return files, []
    random.Random(seed).shuffle(files)
    val_count = min(len(files) - 1, max(1, int(len(files) * fraction)))
    return files[val_count:], files[:val_count]

