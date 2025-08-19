import argparse
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset_utils import dataset_loader


def show_mels_over_threshold(
    split: str,
    threshold_frames: int,
    max_show: int,
    limit_batches: int,
    num_workers: int,
    pin_memory: bool,
    save_dir: Optional[Path],
) -> None:
    loader = dataset_loader(
        split=split,
        batch_size=1,
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        drop_last=False,
    )

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    shown = 0
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if limit_batches and batch_index >= int(limit_batches):
                break

            lengths: torch.Tensor = batch["lengths"]
            if lengths.numel() == 0:
                continue
            length_val = int(lengths[0].item())
            if length_val <= int(threshold_frames):
                continue

            mel: torch.Tensor = batch["melspec"][0]  # [n_mels, T]
            label_val = int(batch["labels"][0].item()) if "labels" in batch else -1
            mel_np: np.ndarray = mel.cpu().numpy()

            title = f"split={split} idx={batch_index} len={length_val} label={label_val}"
            if save_dir is not None:
                fig = plt.figure(figsize=(7, 3))
                ax = fig.add_subplot(111)
                im = ax.imshow(mel_np, origin="lower", aspect="auto", interpolation="nearest")
                ax.set_title(title)
                ax.set_xlabel("frames")
                ax.set_ylabel("mel bins")
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                fig.tight_layout()
                out_path = save_dir / f"{split}_idx{batch_index}_len{length_val}_label{label_val}.png"
                fig.savefig(out_path, dpi=150)
                plt.close(fig)
                print(f"Saved: {out_path}")
            else:
                plt.figure(figsize=(7, 3))
                plt.imshow(mel_np, origin="lower", aspect="auto", interpolation="nearest")
                plt.title(title)
                plt.xlabel("frames")
                plt.ylabel("mel bins")
                plt.colorbar(fraction=0.046, pad=0.04)
                plt.tight_layout()
                plt.show()

            shown += 1
            if shown >= int(max_show):
                break


def main() -> None:
    parser = argparse.ArgumentParser(description="Show mel-spectrograms with frame length over a threshold (batch_size=1)")
    parser.add_argument("--split", type=str, default="train", choices=["train", "test", "validation"], help="Dataset split")
    parser.add_argument("--over", type=int, default=32, help="Show samples whose mel frame length is strictly greater than this value")
    parser.add_argument("--max-show", type=int, default=12, help="Maximum number of samples to show/save")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of batches to scan (0=all)")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers")
    parser.add_argument("--pin-memory", action="store_true", help="Enable pin_memory for DataLoader")
    parser.add_argument("--save-dir", type=str, default="", help="If set, save plots to this directory instead of interactive display")
    args = parser.parse_args()

    save_dir = Path(args.save_dir) if args.save_dir else None

    show_mels_over_threshold(
        split=args.split,
        threshold_frames=int(args.over),
        max_show=int(args.max_show),
        limit_batches=int(args.limit),
        num_workers=int(args.num_workers),
        pin_memory=bool(args.pin_memory),
        save_dir=save_dir,
    )


if __name__ == "__main__":
    main()


