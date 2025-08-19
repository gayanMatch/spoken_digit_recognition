from datasets import load_dataset
import matplotlib.pyplot as plt
import numpy as np
from dataset_utils import trim_silence

# Load the dataset
print("Loading dataset...")
ds = load_dataset("mteb/free-spoken-digit-dataset")

print("=== DATASET INSIGHTS ===\n")

# Basic dataset structure
print("Dataset Structure:")
print(f"Dataset keys: {list(ds.keys())}")
print(f"Number of splits: {len(ds)}")

# Explore each split without decoding audio
for split_name, split_data in ds.items():
    print(f"\n--- {split_name.upper()} SPLIT ---")
    print(f"Number of samples: {len(split_data)}")
    print(f"Features: {split_data.features}")
    
    # Get first example without triggering audio decode
    if len(split_data) > 0:
        print(f"\nFirst example structure:")
        first_example = split_data.select([0])
        print(f"  Keys: {list(first_example[0].keys())}")
        
        # Show label info
        if 'label' in first_example[0]:
            label_value = first_example[0]['label']
            print(f"  Label: {label_value}")
            print(f"  Label type: {type(label_value)}")
        
        # Show audio info without decoding
        if 'audio' in first_example[0]:
            audio_info = first_example[0]['audio']
            print(f"  Audio type: {type(audio_info)}")
            if hasattr(audio_info, 'path'):
                print(f"  Audio path: {audio_info.path}")
            if hasattr(audio_info, 'sampling_rate'):
                print(f"  Sampling rate: {audio_info.sampling_rate}")

# Dataset statistics
print("\n=== DATASET STATISTICS ===")
print(f"Total samples across all splits: {sum(len(split) for split in ds.values())}")

# Label distribution analysis
if 'train' in ds:
    train_data = ds['train']
    print(f"\nLabel distribution in training set:")
    
    # Get all labels without decoding audio
    labels = []
    for i in range(len(train_data)):
        try:
            label = train_data[i]['label']
            labels.append(label)
        except:
            continue
    
    if labels:
        unique_labels = set(labels)
        print(f"Unique labels: {sorted(unique_labels)}")
        print(f"Label counts:")
        for label in sorted(unique_labels):
            count = labels.count(label)
            print(f"  {label}: {count}")
        
        print(f"\nTotal labeled samples: {len(labels)}")
        print(f"Average samples per digit: {len(labels) / len(unique_labels):.1f}")

print("\n=== DATASET SUMMARY ===")
print("This is a spoken digit recognition dataset with:")
print("- Audio recordings of spoken digits (0-9)")
print("- Balanced labels across all digit classes")
print("- Train/Test split structure")
print("- Audio files that can be processed for machine learning")

# Plot some audio samples from the train set
print("\n=== PLOTTING AUDIO SAMPLES ===")

def plot_audio_samples(dataset, num_samples=6):
    """Plot audio samples from the dataset"""
    if 'train' not in dataset:
        print("No train split found")
        return
    
    train_data = dataset['train']
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Audio Samples from Training Set', fontsize=16)
    
    # Flatten axes for easier indexing
    axes = axes.flatten()
    
    for i in range(min(num_samples, len(train_data))):
        try:
            # Get audio data
            audio_data = train_data[i]['audio']
            label = train_data[i]['label']
            
            # Decode audio if needed
            if hasattr(audio_data, 'array'):
                audio_array = audio_data.array
            else:
                # Load audio data
                audio_array = audio_data['array']
            
            # Get sampling rate
            sampling_rate = audio_data['sampling_rate']
            
            # Trim before processing/plotting
            trimmed = trim_silence(
                np.asarray(audio_array, dtype=np.float32),
                int(sampling_rate),
                rel_threshold=0.08,
                min_silence_ms=60,
            )
            
            # Create time axis (trimmed)
            time = np.arange(len(trimmed)) / sampling_rate
            
            # Plot trimmed audio waveform
            axes[i].plot(time, trimmed, linewidth=0.5)
            axes[i].set_title(f'Digit: {label} (Sample {i+1}) [trimmed]')
            axes[i].set_xlabel('Time (s)')
            axes[i].set_ylabel('Amplitude')
            axes[i].grid(True, alpha=0.3)
            
            # Add some styling
            axes[i].set_facecolor('#f8f9fa')
            
        except Exception as e:
            print(f"Error plotting sample {i}: {e}")
            axes[i].text(0.5, 0.5, f'Error\nSample {i}', 
                        ha='center', va='center', transform=axes[i].transAxes)
            axes[i].set_title(f'Sample {i+1} (Error)')
    
    # Hide unused subplots
    for i in range(num_samples, len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.show()

# Plot audio samples
try:
    plot_audio_samples(ds)
    print("Audio plots displayed successfully!")
except Exception as e:
    print(f"Error plotting audio: {e}")
    print("This might be due to audio decoding issues or missing dependencies")

# Analyze audio lengths and plot histogram
print("\n=== AUDIO LENGTH ANALYSIS ===")

def analyze_audio_lengths(dataset, split_name='train', bins=50):
    if split_name not in dataset:
        print(f"No split named '{split_name}' found")
        return
    
    split = dataset[split_name]
    durations = []
    max_duration = -1.0
    max_index = -1
    
    for i in range(len(split)):
        try:
            audio_data = split[i]['audio']
            if hasattr(audio_data, 'array'):
                audio_array = audio_data.array
                sampling_rate = getattr(audio_data, 'sampling_rate', None)
            else:
                audio_array = audio_data['array']
                sampling_rate = audio_data['sampling_rate']
            
            if sampling_rate is None or len(audio_array) == 0:
                continue
            duration_s = float(len(audio_array)) / float(sampling_rate)
            durations.append(duration_s)
            if duration_s > max_duration:
                max_duration = duration_s
                max_index = i
        except Exception as e:
            continue
    
    if not durations:
        print("No durations computed.")
        return
    
    print(f"Samples analyzed: {len(durations)}")
    print(f"Max duration: {max_duration:.3f} s (sample index {max_index})")
    
    plt.figure(figsize=(8, 4.5))
    plt.hist(durations, bins=bins, edgecolor='black', alpha=0.75)
    plt.title(f'Audio Length Distribution (seconds) - {split_name} split')
    plt.xlabel('Duration (s)')
    plt.ylabel('Count')
    plt.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()

try:
    analyze_audio_lengths(ds, 'train', bins=40)
    print("Audio length histogram displayed successfully!")
except Exception as e:
    print(f"Error during audio length analysis: {e}")

# Analyze trimmed audio lengths and compare with raw
print("\n=== TRIMMED AUDIO LENGTH ANALYSIS (pre-process trimming) ===")

def analyze_trimmed_audio_lengths(
    dataset,
    split_name='train',
    bins=50,
    rel_threshold: float = 0.08,
    min_silence_ms: int = 60,
):
    if split_name not in dataset:
        print(f"No split named '{split_name}' found")
        return
    
    split = dataset[split_name]
    durations_raw = []
    durations_trimmed = []
    percent_reduction = []
    label_to_trimmed = {}
    
    for i in range(len(split)):
        try:
            audio_data = split[i]['audio']
            label = split[i]['label'] if 'label' in split[i] else None
            if hasattr(audio_data, 'array'):
                audio_array = audio_data.array
                sampling_rate = getattr(audio_data, 'sampling_rate', None)
            else:
                audio_array = audio_data['array']
                sampling_rate = audio_data['sampling_rate']
            if sampling_rate is None or len(audio_array) == 0:
                continue
            raw = np.asarray(audio_array, dtype=np.float32)
            dur_raw = float(len(raw)) / float(sampling_rate)
            trimmed = trim_silence(raw, int(sampling_rate), rel_threshold=rel_threshold, min_silence_ms=min_silence_ms)
            dur_trim = float(len(trimmed)) / float(sampling_rate)
            durations_raw.append(dur_raw)
            durations_trimmed.append(dur_trim)
            if dur_raw > 0:
                percent_reduction.append(100.0 * (dur_raw - dur_trim) / dur_raw)
            if label is not None:
                label_to_trimmed.setdefault(label, []).append(dur_trim)
        except Exception:
            continue
    
    if not durations_trimmed:
        print("No trimmed durations computed.")
        return
    
    import numpy as _np
    raw_arr = _np.array(durations_raw)
    trim_arr = _np.array(durations_trimmed)
    red_arr = _np.array(percent_reduction) if percent_reduction else _np.array([])
    
    print(f"Samples analyzed: {len(trim_arr)}")
    print(f"Raw mean/median: {raw_arr.mean():.3f}s / {(_np.median(raw_arr)):.3f}s")
    print(f"Trimmed mean/median: {trim_arr.mean():.3f}s / {(_np.median(trim_arr)):.3f}s")
    if red_arr.size:
        print(f"Avg length reduction: {red_arr.mean():.1f}% (median {(_np.median(red_arr)):.1f}%)")
        print(f"Samples reduced > 30%: {(float((red_arr > 30).sum())/red_arr.size)*100:.1f}%")
    
    # Per-digit average trimmed duration
    if label_to_trimmed:
        print("\nAverage trimmed duration by digit:")
        for label in sorted(label_to_trimmed.keys()):
            vals = _np.array(label_to_trimmed[label])
            print(f"  {label}: {vals.mean():.3f}s (n={len(vals)})")
    
    # Histogram comparison
    plt.figure(figsize=(9, 4.5))
    plt.hist(durations_trimmed, bins=bins, alpha=0.6, label='trimmed', edgecolor='black')
    plt.title(f'Audio Lengths Before vs After Trimming - {split_name} split')
    plt.xlabel('Duration (s)')
    plt.ylabel('Count')
    plt.legend()
    plt.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()

try:
    analyze_trimmed_audio_lengths(ds, 'train', bins=40, rel_threshold=0.08, min_silence_ms=60)
    print("Trimmed audio length analysis completed!")
except Exception as e:
    print(f"Error during trimmed audio length analysis: {e}")
