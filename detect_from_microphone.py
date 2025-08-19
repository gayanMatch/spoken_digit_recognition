import argparse
import json
import queue
import threading
import time
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyaudio
import torch
import torch.nn.functional as F

from model import MelClassifier
from dataset_utils import trim_silence, _create_mel_filter_bank


class RealtimeDigitDetector:
    """Real-time digit detection from microphone audio stream."""
    
    def __init__(
        self,
        checkpoint_path: str,
        device: str = 'cpu',
        # Model config (should match training)
        n_mels: int = 24,
        conv_channels: List[int] = [256, 256, 256],
        hidden_dim: int = 256,
        # Audio capture config
        sample_rate: int = 8000,
        channels: int = 1,
        chunk_size: int = 1024,
        # Sliding window config
        buffer_ms: int = 800,
        step_ms: int = 100,
        # Audio processing config
        n_fft: int = 400,
        hop_length: int = 160,
        win_length: int = 400,
        fmin: float = 0.0,
        fmax: Optional[float] = None,
        power: float = 2.0,
        log_mel: bool = True,
        eps: float = 1e-10,
        # Detection config
        confidence_threshold: float = 0.7,
        energy_threshold: float = 0.01,
    ):
        self.device = torch.device(device)
        
        # Model config
        self.n_mels = n_mels
        self.conv_channels = conv_channels
        self.hidden_dim = hidden_dim
        
        # Audio capture config
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_size = chunk_size
        
        # Sliding window config
        self.buffer_samples = int(buffer_ms * sample_rate / 1000)
        self.step_samples = int(step_ms * sample_rate / 1000)
        self.buffer_ms = buffer_ms
        self.step_ms = step_ms
        
        # Audio processing config
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.fmin = fmin
        self.fmax = fmax
        self.power = power
        self.log_mel = log_mel
        self.eps = eps
        
        # Detection config
        self.confidence_threshold = confidence_threshold
        self.energy_threshold = energy_threshold
        
        # Load model
        self.model = self._load_model(checkpoint_path)
        self.model.eval()
        
        # Create mel filter bank
        self.mel_filter = self._create_mel_filter()
        self.hann_window = torch.hann_window(self.win_length, periodic=True)
        
        # Audio stream
        self.pyaudio = pyaudio.PyAudio()
        self.stream = None
        
        # Audio buffer
        self.audio_buffer = deque(maxlen=self.buffer_samples)
        self.audio_queue = queue.Queue()
        
        # State
        self.is_running = False
        self.last_process_time = 0
        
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
            sampling_rate=self.sample_rate,
            fmin=self.fmin,
            fmax=self.fmax
        )
        return torch.tensor(fb, dtype=torch.float32).to(self.device)
    
    def _audio_callback(self, in_data, frame_count, time_info, status):
        """PyAudio callback function."""
        if status:
            print(f"Audio callback status: {status}")
        
        # Convert byte data to numpy array
        audio_data = np.frombuffer(in_data, dtype=np.float32)
        self.audio_queue.put(audio_data)
        
        return (in_data, pyaudio.paContinue)
    
    def _audio_processing_thread(self):
        """Thread for processing audio from the queue."""
        while self.is_running:
            try:
                # Get audio chunk from queue
                audio_chunk = self.audio_queue.get(timeout=0.1)
                
                # Add to buffer
                self.audio_buffer.extend(audio_chunk)
                
                # Process if enough time has passed
                current_time = time.time()
                if current_time - self.last_process_time >= self.step_ms / 1000:
                    self.last_process_time = current_time
                    
                    # Get buffer as numpy array
                    if len(self.audio_buffer) >= self.buffer_samples:
                        buffer_array = np.array(list(self.audio_buffer))[-self.buffer_samples:]
                        
                        # Check energy level
                        energy = np.sqrt(np.mean(buffer_array ** 2))
                        
                        if energy > self.energy_threshold:
                            # Process audio
                            prediction = self._process_audio_buffer(buffer_array)
                            # Print and refresh buffer only for high-confidence detections
                            if prediction['confidence'] >= self.confidence_threshold:
                                self._display_prediction(prediction, energy)
                                # Clear buffer to avoid duplicate detections from same utterance
                                self.audio_buffer.clear()
                        # Don't print anything when energy is below threshold
                    
            except queue.Empty:
                continue
            except Exception as e:
                print(f"\nError in audio processing: {e}")
    
    def _process_audio_buffer(self, audio_buffer: np.ndarray) -> Dict:
        """Process audio buffer and get prediction."""
        # Normalize
        peak = np.max(np.abs(audio_buffer))
        if peak > 0:
            audio_buffer = audio_buffer / peak
        
        # Convert to tensor
        waveform = torch.tensor(audio_buffer, dtype=torch.float32)
        
        # Compute mel-spectrogram
        melspec = self._waveform_to_melspec(waveform)
        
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
    
    def _display_prediction(self, prediction: Dict, energy: float):
        """Display prediction results."""
        digit = prediction['predicted_digit']
        confidence = prediction['confidence']
        
        # Only display if confidence is above 0.7
        if confidence > 0.7:
            # Clear line and display prediction
            print(f"\r{'=' * 50}")
            print(f"Detected Digit: {digit} (confidence: {confidence:.3f}, energy: {energy:.4f})")
            
            # Show probabilities for all digits
            print("Probabilities:")
            probs = prediction['probabilities']
            for i in range(10):
                bar_length = int(probs[i] * 30)
                bar = '█' * bar_length + '░' * (30 - bar_length)
                print(f"  {i}: [{bar}] {probs[i]:.3f}")
            print('=' * 50)
        # Don't print anything for low confidence predictions
    
    def start(self):
        """Start real-time detection."""
        print(f"Starting real-time digit detection...")
        print(f"Buffer: {self.buffer_ms}ms, Step: {self.step_ms}ms")
        print(f"Sample rate: {self.sample_rate}Hz")
        print(f"Device: {self.device}")
        print("-" * 50)
        
        # Open audio stream
        self.stream = self.pyaudio.open(
            format=pyaudio.paFloat32,
            channels=self.channels,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=self.chunk_size,
            input_device_index=1,
            stream_callback=self._audio_callback
        )
        
        # Start processing thread
        self.is_running = True
        processing_thread = threading.Thread(target=self._audio_processing_thread)
        processing_thread.start()
        
        # Start stream
        self.stream.start_stream()
        
        print("Listening for spoken digits (will display predictions with >70% confidence)")
        print("Press Ctrl+C to stop.")
        print("-" * 50)
        
        try:
            while self.is_running:
                time.sleep(0.1)
        except KeyboardInterrupt:
            print("\n\nStopping...")
        
        # Stop everything
        self.stop()
        processing_thread.join()
    
    def stop(self):
        """Stop real-time detection."""
        self.is_running = False
        
        if self.stream is not None:
            self.stream.stop_stream()
            self.stream.close()
        
        self.pyaudio.terminate()


def main():
    parser = argparse.ArgumentParser(description='Real-time digit detection from microphone')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'],
                        help='Device to run inference on')
    
    # Audio capture settings
    parser.add_argument('--sample-rate', type=int, default=8000,
                        help='Audio sample rate (Hz)')
    parser.add_argument('--chunk-size', type=int, default=1024,
                        help='Audio chunk size for streaming')
    
    # Sliding window settings
    parser.add_argument('--buffer-ms', type=int, default=800,
                        help='Audio buffer size in milliseconds')
    parser.add_argument('--step-ms', type=int, default=100,
                        help='Step size for sliding window in milliseconds')
    
    # Model settings
    parser.add_argument('--n-mels', type=int, default=24,
                        help='Number of mel bins')
    
    # Detection settings
    parser.add_argument('--confidence-threshold', type=float, default=0.7,
                        help='Minimum confidence to display prediction')
    parser.add_argument('--energy-threshold', type=float, default=0.01,
                        help='Minimum audio energy to trigger detection')
    
    args = parser.parse_args()
    
    # Create detector
    detector = RealtimeDigitDetector(
        checkpoint_path=args.checkpoint,
        device=args.device,
        sample_rate=args.sample_rate,
        chunk_size=args.chunk_size,
        buffer_ms=args.buffer_ms,
        step_ms=args.step_ms,
        n_mels=args.n_mels,
        confidence_threshold=args.confidence_threshold,
        energy_threshold=args.energy_threshold,
    )
    
    # Start detection
    detector.start()


if __name__ == '__main__':
    main()
