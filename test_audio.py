import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
import soundfile as sf

from model import MelClassifier
from dataset_utils import trim_silence, _create_mel_filter_bank


class AudioTestPipeline:
    """Pipeline for testing audio files with trained digit classification model."""
    
    def __init__(
        self,
        checkpoint_path: str,
        device: str = 'cpu',
        # Model config (should match training)
        n_mels: int = 24,
        conv_channels: List[int] = [256, 256, 256],
        hidden_dim: int = 256,
        # Audio processing config
        target_sr: int = 8000,
        n_fft: int = 400,
        hop_length: int = 160,
        win_length: int = 400,
        fmin: float = 0.0,
        fmax: Optional[float] = None,
        power: float = 2.0,
        log_mel: bool = True,
        eps: float = 1e-10,
        # Silence trimming config
        trim_silence_enabled: bool = True,
        rel_threshold: float = 0.08,
        min_silence_ms: int = 60,
        padding_ms: int = 50,
        normalize: bool = True,
    ):
        self.device = torch.device(device)
        
        # Model config
        self.n_mels = n_mels
        self.conv_channels = conv_channels
        self.hidden_dim = hidden_dim
        
        # Audio processing config
        self.target_sr = target_sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.fmin = fmin
        self.fmax = fmax
        self.power = power
        self.log_mel = log_mel
        self.eps = eps
        
        # Silence trimming config
        self.trim_silence_enabled = trim_silence_enabled
        self.rel_threshold = rel_threshold
        self.min_silence_ms = min_silence_ms
        self.padding_ms = padding_ms
        self.normalize = normalize
        
        # Load model
        self.model = self._load_model(checkpoint_path)
        self.model.eval()
        
        # Create mel filter bank
        self.mel_filter = self._create_mel_filter()
        self.hann_window = torch.hann_window(self.win_length, periodic=True)
        
    def _load_model(self, checkpoint_path: str) -> MelClassifier:
        """Load trained model from checkpoint."""
        model = MelClassifier(
            mel_channel=self.n_mels,
            conv_channels=self.conv_channels,
            num_classes=10,
            hidden_dim=self.hidden_dim
        ).to(self.device)
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        return model
    
    def _create_mel_filter(self) -> torch.Tensor:
        """Create mel filter bank."""
        fb = _create_mel_filter_bank(
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            sampling_rate=self.target_sr,
            fmin=self.fmin,
            fmax=self.fmax
        )
        return torch.tensor(fb, dtype=torch.float32).to(self.device)
    
    def load_audio(self, audio_path: Union[str, Path]) -> Tuple[np.ndarray, int]:
        """Load audio file and return waveform and sampling rate."""
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        waveform, sr = sf.read(str(audio_path), dtype='float32')
        
        # Ensure mono
        if waveform.ndim > 1:
            waveform = np.mean(waveform, axis=1)
        
        return waveform, sr
    
    def preprocess_audio(self, waveform: np.ndarray, sr: int) -> torch.Tensor:
        """Preprocess audio waveform to mel-spectrogram."""
        # Trim silence
        if self.trim_silence_enabled:
            waveform = trim_silence(
                waveform,
                sr,
                rel_threshold=self.rel_threshold,
                min_silence_ms=self.min_silence_ms,
                padding_ms=self.padding_ms,
            )
        
        # Resample if needed
        if sr != self.target_sr:
            duration = len(waveform) / sr
            new_len = int(duration * self.target_sr)
            x_old = np.linspace(0, duration, len(waveform), endpoint=False)
            x_new = np.linspace(0, duration, new_len, endpoint=False)
            waveform = np.interp(x_new, x_old, waveform)
        
        # Normalize
        if self.normalize and len(waveform) > 0:
            peak = np.max(np.abs(waveform))
            if peak > 0:
                waveform = waveform / peak
        
        # Convert to tensor
        waveform_tensor = torch.tensor(waveform, dtype=torch.float32)
        
        # Compute mel-spectrogram
        melspec = self._waveform_to_melspec(waveform_tensor)
        
        return melspec
    
    def _waveform_to_melspec(self, waveform: torch.Tensor) -> torch.Tensor:
        """Convert waveform to mel-spectrogram."""
        if waveform.ndim != 1:
            waveform = waveform.flatten()
        
        # STFT
        stft = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.hann_window,
            center=True,
            return_complex=True,
        )
        
        # Power spectrum
        power_spec = stft.abs().pow(self.power)  # [n_freq, time]
        
        # Apply mel filter
        melspec = self.mel_filter @ power_spec  # [n_mels, time]
        
        # Log mel
        if self.log_mel:
            melspec = torch.log(melspec + self.eps)
        
        return melspec.to(torch.float32)
    
    def predict_single(self, audio_path: Union[str, Path]) -> Dict[str, Union[int, List[float]]]:
        """Predict digit from a single audio file."""
        # Load audio
        waveform, sr = self.load_audio(audio_path)
        
        # Preprocess
        melspec = self.preprocess_audio(waveform, sr)
        
        # Add batch dimension
        melspec = melspec.unsqueeze(0).to(self.device)  # [1, n_mels, time]
        
        # Predict
        with torch.no_grad():
            logits = self.model(melspec)
            probs = F.softmax(logits, dim=-1)
            pred_class = torch.argmax(logits, dim=-1)
        
        # Convert to Python types
        pred_class = int(pred_class.item())
        probs_list = probs[0].cpu().numpy().tolist()
        
        return {
            'predicted_digit': pred_class,
            'probabilities': probs_list,
            'confidence': probs_list[pred_class]
        }
    
    def predict_batch(self, audio_paths: List[Union[str, Path]]) -> List[Dict]:
        """Predict digits from multiple audio files."""
        results = []
        
        for audio_path in audio_paths:
            try:
                result = self.predict_single(audio_path)
                result['audio_path'] = str(audio_path)
                result['status'] = 'success'
                results.append(result)
            except Exception as e:
                results.append({
                    'audio_path': str(audio_path),
                    'status': 'error',
                    'error': str(e)
                })
        
        return results


def main():
    parser = argparse.ArgumentParser(description='Test digit classification model on audio files')
    parser.add_argument('audio_paths', nargs='+', help='Path(s) to audio file(s) to test')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'],
                        help='Device to run inference on')
    parser.add_argument('--output-json', type=str, help='Save results to JSON file')
    parser.add_argument('--verbose', action='store_true', help='Print detailed results')
    
    # Optional: override default audio processing parameters
    parser.add_argument('--n-mels', type=int, default=24, help='Number of mel bins')
    parser.add_argument('--target-sr', type=int, default=8000, help='Target sampling rate')
    parser.add_argument('--no-trim-silence', action='store_true', help='Disable silence trimming')
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = AudioTestPipeline(
        checkpoint_path=args.checkpoint,
        device=args.device,
        n_mels=args.n_mels,
        target_sr=args.target_sr,
        trim_silence_enabled=not args.no_trim_silence,
    )
    
    # Process audio files
    if len(args.audio_paths) == 1:
        # Single file
        result = pipeline.predict_single(args.audio_paths[0])
        
        print(f"\nAudio file: {args.audio_paths[0]}")
        print(f"Predicted digit: {result['predicted_digit']}")
        print(f"Confidence: {result['confidence']:.4f}")
        
        if args.verbose:
            print("\nProbabilities for each digit:")
            for digit, prob in enumerate(result['probabilities']):
                print(f"  {digit}: {prob:.4f}")
    else:
        # Multiple files
        results = pipeline.predict_batch(args.audio_paths)
        
        print(f"\nProcessed {len(results)} audio files:")
        print("-" * 60)
        
        for result in results:
            if result['status'] == 'success':
                print(f"File: {result['audio_path']}")
                print(f"  Predicted: {result['predicted_digit']} (confidence: {result['confidence']:.4f})")
            else:
                print(f"File: {result['audio_path']}")
                print(f"  Error: {result['error']}")
        
        if args.verbose:
            print("\nDetailed results:")
            for result in results:
                if result['status'] == 'success':
                    print(f"\n{result['audio_path']}:")
                    for digit, prob in enumerate(result['probabilities']):
                        print(f"  {digit}: {prob:.4f}")
    
    # Save results to JSON if requested
    if args.output_json:
        output_data = results if len(args.audio_paths) > 1 else [result]
        with open(args.output_json, 'w') as f:
            json.dump(output_data, f, indent=2)
        print(f"\nResults saved to: {args.output_json}")


if __name__ == '__main__':
    main()
