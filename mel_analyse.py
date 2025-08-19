import argparse
from typing import List, Tuple

import numpy as np
import torch
import matplotlib.pyplot as plt

from dataset_utils import dataset_loader


def compute_basic_stats(lengths: np.ndarray) -> List[Tuple[str, str]]:
    stats: List[Tuple[str, str]] = []
    stats.append(("count", f"{lengths.size}"))
    stats.append(("min", f"{int(lengths.min())}"))
    stats.append(("p05", f"{int(np.percentile(lengths, 5))}"))
    stats.append(("median", f"{int(np.median(lengths))}"))
    stats.append(("mean", f"{lengths.mean():.2f}"))
    stats.append(("p95", f"{int(np.percentile(lengths, 95))}"))
    stats.append(("max", f"{int(lengths.max())}"))
    stats.append(("std", f"{lengths.std():.2f}"))
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze mel-spectrogram frame lengths using dataset_loader (batch_size=1)")
    parser.add_argument("--split", type=str, default="train", choices=["train", "test", "validation"], help="Dataset split")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of samples to analyze (0 = all)")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers")
    parser.add_argument("--pin-memory", action="store_true", help="Enable pin_memory for DataLoader")
    parser.add_argument("--target-sampling-rate", type=int, default=0, help="If >0, resample audio to this SR for consistent seconds conversion")
    parser.add_argument("--rel-threshold", type=float, default=0.08, help="Silence trim relative threshold")
    parser.add_argument("--min-silence-ms", type=int, default=60, help="Minimum silence run (ms) for trimming")
    parser.add_argument("--padding-ms", type=int, default=100, help="Padding (ms) kept around detected speech")
    parser.add_argument("--bins", type=int, default=40, help="Number of bins for histograms")
    args = parser.parse_args()

    target_sr = int(args.target_sampling_rate) if args.target_sampling_rate and args.target_sampling_rate > 0 else None

    loader = dataset_loader(
        split=args.split,
        batch_size=1,
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=bool(args.pin_memory),
        drop_last=False,
        rel_threshold=float(args.rel_threshold),
        min_silence_ms=int(args.min_silence_ms),
        padding_ms=int(args.padding_ms),
        target_sampling_rate=target_sr,
        normalize=True,
    )

    collected_lengths: List[int] = []
    first_n_mels: int = -1

    with torch.no_grad():
        for idx, batch in enumerate(loader):
            if args.limit and idx >= int(args.limit):
                break
            lengths_tensor: torch.Tensor = batch["lengths"]
            if lengths_tensor.numel() == 0:
                continue
            collected_lengths.append(int(lengths_tensor[0].item()))

            if first_n_mels < 0:
                melspec_tensor: torch.Tensor = batch["melspec"]
                if melspec_tensor.ndim == 3 and melspec_tensor.size(0) == 1:
                    first_n_mels = int(melspec_tensor.size(1))

    if not collected_lengths:
        print("No samples found or all batches empty.")
        return

    lengths_arr = np.asarray(collected_lengths, dtype=np.int64)

    print("=== Mel-spectrogram Length Analysis ===")
    if first_n_mels > 0:
        print(f"n_mels: {first_n_mels}")
    print(f"split: {args.split}")
    print(f"batch_size: 1")
    if target_sr is not None:
        print(f"target_sampling_rate: {target_sr}")
    print("")

    for key, val in compute_basic_stats(lengths_arr):
        print(f"{key:>8}: {val}")

    unique_vals, counts = np.unique(lengths_arr, return_counts=True)
    order = np.argsort(-counts)
    top_k = min(10, unique_vals.size)
    print("")
    print(f"Top {top_k} most frequent frame lengths:")
    for i in range(top_k):
        u = int(unique_vals[order[i]])
        c = int(counts[order[i]])
        pct = 100.0 * float(c) / float(lengths_arr.size)
        print(f"  {u:5d} frames  -> {c:5d} samples ({pct:5.1f}%)")

    if target_sr is not None:
        hop_length = 160  # must match FreeSpokenDigitDataset default in dataset_utils.py
        seconds_arr = lengths_arr.astype(np.float64) * float(hop_length) / float(target_sr)
        print("")
        print("Approx durations (seconds) assuming hop_length=160 and target SR:")
        print(f"   mean_s: {seconds_arr.mean():.3f}")
        print(f" median_s: {np.median(seconds_arr):.3f}")
        print(f"    min_s: {seconds_arr.min():.3f}")
        print(f"    p95_s: {np.percentile(seconds_arr, 95):.3f}")
        print(f"    max_s: {seconds_arr.max():.3f}")

    # Plot histograms
    try:
        plt.figure(figsize=(8, 4.5))
        plt.hist(lengths_arr, bins=int(args.bins), edgecolor='black', alpha=0.75)
        plt.title(f"Mel-spectrogram frame length distribution - {args.split} split")
        plt.xlabel("Frames")
        plt.ylabel("Count")
        plt.grid(True, axis='y', alpha=0.3)
        plt.tight_layout()
        plt.show()

        if target_sr is not None:
            plt.figure(figsize=(8, 4.5))
            plt.hist(seconds_arr, bins=int(args.bins), edgecolor='black', alpha=0.75)
            plt.title(f"Mel-spectrogram duration distribution (s) - {args.split} split")
            plt.xlabel("Duration (s)")
            plt.ylabel("Count")
            plt.grid(True, axis='y', alpha=0.3)
            plt.tight_layout()
            plt.show()
    except Exception as e:
        print(f"Histogram plotting failed: {e}")


if __name__ == "__main__":
    main()

