## NOTE
I analysed spoken digit dataset, in audio lengths and mel lengths as well as ploting audio samples.
I could realize that all the vocal parts are under 800ms and over 100ms. Also, there was no noise in there.
So I decided to use small models.
Also when we are building audio classification models, we can use CNN, CNN + RNN or conformer. But unlike transcription models, 
digit recognition doesn't require long context, so I decided to use CNN only.

## Spoken Digit Recognition (PyTorch)

Lightweight spoken digit (0-9) classifier trained on the HF Free Spoken Digit Dataset. Workflow:
- **Data analysis**: audio/mel length exploration to understand variability.
- **Dataset + training**: silence trimming, mel-spectrograms, CNN classifier.
- **Evaluation + demos**: batch audio file testing and real-time microphone detection.

### Environment
- Python 3.10+
- macOS tip (for PyAudio):
```bash
brew install portaudio
```
- Create venv and install deps:
```bash
python3 -m venv venv
source venv/bin/activate
pip install torch datasets soundfile matplotlib numpy tqdm pyaudio
```

### Dataset
- Uses `mteb/free-spoken-digit-dataset` via `datasets`. It downloads on first use; no manual steps.

### Project structure
- `dataset_utils.py`: trimming, mel filter-bank, `FreeSpokenDigitDataset`, `dataset_loader`.
- `model.py`: `MelClassifier` 1D-CNN over mel frames (global mean/std pooling + MLP).
- `train.py`: training/eval pipeline, saves to `checkpoints/`.
- `analyse.py`: dataset/audio length and mel analysis with plots.
- `test_audio.py`: classify one or many WAV files.
- `detect_from_microphone.py`: real-time detection from mic.
- `extract_test_audios.py`: dump HF split to `test_audios/*.wav`.

### Quick start
1) Analyse data (lengths, plots):
```bash
python analyse.py
```

2) Train or evaluate
- The training loop in `train.py` is currently commented out. To train from scratch, uncomment the block in `main()` (around the epoch loop) and run:
```bash
python train.py --batch_size 32 --epochs 50 --lr 1e-3 --weight_decay 1e-4 --n_mels 24 --target_sr 8000 --num_workers 4
```
- By default the script loads `checkpoints/best_model.pth` and evaluates on the test split, writing `checkpoints/results.json`:
```bash
python train.py
```

3) Test with audio files
- Single file:
```bash
python test_audio.py test_audios/test_0001_digit_0.wav --checkpoint checkpoints/best_model.pth --device cpu --verbose
```
- Multiple files + save JSON:
```bash
python test_audio.py test_audios/*.wav --checkpoint checkpoints/best_model.pth --output-json checkpoints/audio_eval.json
```
- Useful flags: `--n-mels 24`, `--target-sr 8000`, `--no-trim-silence`.

4) Real-time microphone detection
```bash
python detect_from_microphone.py --checkpoint checkpoints/best_model.pth --device cpu --sample-rate 8000 --buffer-ms 800 --step-ms 100 --n-mels 24 --confidence-threshold 0.7 --energy-threshold 0.01
```
- Note: `input_device_index=1` is set in the script. Change this if your mic is at a different index.

5) Optional: export HF split to WAVs
```bash
python extract_test_audios.py --output-dir test_audios --split test
```

### Model
- Input: log-mel spectrogram, shape `[n_mels, time]` (default `n_mels=24`, `sr=8 kHz`, `n_fft=400`, `hop=160`).
- Backbone: 1D Conv blocks over time with BatchNorm + ReLU, channels default `[256, 256, 256]`.
- Pooling: global mean and std over time (concatenated).
- Head: `Linear(hidden_dim=256)` + Dropout(0.5) + `Linear(10)`.

### Data preprocessing
- Silence trim: relative threshold to peak (`rel_threshold≈0.08`), minimum run (`min_silence_ms≈60`), optional padding.
- Optional resample to target SR (default `8000` Hz).
- Peak normalization to [-1, 1].

### CLI reference
- Analysis (mel over-length visualizer):
```bash
python test.py --split train --over 32 --max-show 12 --limit 0 --num-workers 0 --pin-memory --save-dir mel_shows
```
- Training core args (see `train.py --help`): `--batch_size`, `--epochs`, `--lr`, `--weight_decay`, `--conv_channels`, `--hidden_dim`, `--n_mels`, `--target_sr`, `--num_workers`, `--save_dir`.
- Audio test core args (see `test_audio.py --help`): paths... `--checkpoint`, `--device`, `--output-json`, `--verbose`, `--n-mels`, `--target-sr`, `--no-trim-silence`.
- Mic detect core args (see `detect_from_microphone.py --help`): `--checkpoint`, `--device`, `--sample-rate`, `--chunk-size`, `--buffer-ms`, `--step-ms`, `--n-mels`, `--confidence-threshold`, `--energy-threshold`.

### Outputs
- `checkpoints/best_model.pth`: best checkpoint (state dict).
- `checkpoints/results.json`: test metrics and metadata.

### Notes
- Device: CUDA is auto-detected in `train.py`; pass `--device cuda` for inference scripts when available.
- Reproducibility: `seed=42` set in training.

### Acknowledgements
- Dataset: `mteb/free-spoken-digit-dataset` on Hugging Face.


