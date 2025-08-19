#!/usr/bin/env python3
"""Extract test audio samples from the dataset to WAV files."""

import os
from pathlib import Path
from datasets import load_dataset
import numpy as np
import soundfile as sf
from tqdm import tqdm


def extract_test_audios(output_dir: str = "test_audios", split: str = "test"):
    """Extract all audio samples from the test split to WAV files.
    
    Args:
        output_dir: Directory to save WAV files
        split: Dataset split to extract from ('test' or 'train')
    """
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    print(f"Output directory: {output_path.absolute()}")
    
    # Load dataset
    print(f"Loading {split} dataset...")
    ds = load_dataset("mteb/free-spoken-digit-dataset")
    dataset = ds[split]
    
    print(f"Total samples in {split} split: {len(dataset)}")
    
    # Extract each audio sample
    print(f"Extracting audio samples...")
    
    for idx in tqdm(range(len(dataset)), desc="Extracting"):
        sample = dataset[idx]
        
        # Get audio data
        audio = sample["audio"]
        sampling_rate = 8000
        if hasattr(audio, "array"):
            audio_array = audio.array
        else:
            audio_array = audio["array"]
        
        # Get label
        label = sample.get("label", -1)
        
        # Ensure float32 numpy array
        audio_array = np.asarray(audio_array, dtype=np.float32)
        
        # Create filename with index and label
        filename = f"{split}_{idx:04d}_digit_{label}.wav"
        filepath = output_path / filename
        
        # Save as WAV file
        sf.write(str(filepath), audio_array, sampling_rate)
    
    print(f"\nExtraction complete!")
    print(f"Saved {len(dataset)} audio files to: {output_path.absolute()}")
    
    # Print summary
    print("\nSummary by digit:")
    digit_counts = {}
    for idx in range(len(dataset)):
        label = dataset[idx].get("label", -1)
        digit_counts[label] = digit_counts.get(label, 0) + 1
    
    for digit in sorted(digit_counts.keys()):
        print(f"  Digit {digit}: {digit_counts[digit]} samples")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Extract test audio samples to WAV files")
    parser.add_argument("--output-dir", type=str, default="test_audios",
                        help="Output directory for WAV files (default: test_audios)")
    parser.add_argument("--split", type=str, default="test", choices=["train", "test"],
                        help="Dataset split to extract (default: test)")
    args = parser.parse_args()
    
    extract_test_audios(args.output_dir, args.split)


if __name__ == "__main__":
    main()
