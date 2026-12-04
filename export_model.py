"""Export a train_wam.py run as release files: wam.pt and vae.pt with only what inference needs.

Keeps the sampling (EMA) weights, model configs, normalization statistics, instruction
embeddings and the diffusion schedule. Drops optimizer state and training file lists. Both
files load with torch.load(..., weights_only=True).

    .venv/bin/python export_model.py runs/<run> release/<model name> [--checkpoint last.pt]
"""

import argparse
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path, help='run folder containing wam/<checkpoint>')
    parser.add_argument('out_dir', type=Path)
    parser.add_argument('--checkpoint', default='best.pt')
    args = parser.parse_args()
    checkpoint = torch.load(args.run_dir / 'wam' / args.checkpoint, map_location='cpu', weights_only=False)
    vae = torch.load(checkpoint['vae_checkpoint'], map_location='cpu', weights_only=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({key: checkpoint[key] for key in ('epoch', 'config', 'model_state_dict', 'stats', 'betas', 'params')},
               args.out_dir / 'wam.pt')
    torch.save({key: vae[key] for key in ('epoch', 'config', 'model_state_dict')}, args.out_dir / 'vae.pt')
    for name in ('wam.pt', 'vae.pt'):
        print(f'{args.out_dir / name}: {(args.out_dir / name).stat().st_size / 1e6:.0f} MB')


if __name__ == '__main__':
    main()
