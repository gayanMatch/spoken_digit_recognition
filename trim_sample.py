import os
from datasets import load_dataset
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

from dataset_utils import trim_silence


def main():
    ds = load_dataset("mteb/free-spoken-digit-dataset")
    sample = ds["train"][0]

    audio = sample["audio"]
    if hasattr(audio, "array"):
        audio_array = audio.array
        sampling_rate = getattr(audio, "sampling_rate", None)
    else:
        audio_array = audio["array"]
        sampling_rate = audio["sampling_rate"]

    if sampling_rate is None:
        raise RuntimeError("Sampling rate missing in sample")

    # Ensure float32 numpy array
    audio_array = np.asarray(audio_array, dtype=np.float32)

    trimmed = trim_silence(audio_array, sampling_rate, rel_threshold=0.08, min_silence_ms=60)

    os.makedirs("outputs", exist_ok=True)
    out_path = os.path.join("outputs", "trimmed_sample_1.wav")
    sf.write(out_path, trimmed, sampling_rate)
    print(f"Saved: {out_path}")

    # Plot trimmed waveform and save PNG
    png_path = os.path.join("outputs", "trimmed_sample_1.png")
    plt.figure(figsize=(10, 3))
    if trimmed.size > 0:
        t = np.arange(len(trimmed)) / float(sampling_rate)
        plt.plot(t, trimmed, linewidth=0.8)
        plt.xlabel("Time (s)")
        plt.ylabel("Amplitude")
        plt.title("Trimmed Sample 1 Waveform")
        plt.grid(True, alpha=0.3)
    else:
        plt.text(0.5, 0.5, "Trim result is empty", ha="center", va="center")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(png_path, dpi=150)
    plt.close()
    print(f"Saved plot: {png_path}")


if __name__ == "__main__":
    main()


