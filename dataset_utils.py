import numpy as np
from typing import Optional, List, Dict, Any

import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset


def trim_silence(
    audio_samples: np.ndarray,
    sampling_rate: int,
    rel_threshold: float = 0.1,
    min_silence_ms: int = 100,
    padding_ms: int = 100,
):
    """Trim leading and trailing silence from an audio waveform.

    - rel_threshold: amplitude threshold relative to the peak (0.1 ≈ -20 dB)
    - min_silence_ms: minimum continuous duration above threshold to be considered start/end
    - padding_ms: amount of contextual silence to preserve before start and after end
    """
    if audio_samples is None or len(audio_samples) == 0:
        return audio_samples

    # Ensure mono
    if audio_samples.ndim > 1:
        audio_mono = np.mean(audio_samples, axis=1)
    else:
        audio_mono = audio_samples.astype(np.float32)

    # Compute smoothed amplitude envelope (moving average on |x|)
    window_duration_seconds = 0.02  # 20 ms
    window_size = max(1, int(sampling_rate * window_duration_seconds))
    pad = window_size // 2
    abs_signal = np.abs(audio_mono)
    kernel = np.ones(window_size, dtype=np.float32) / float(window_size)
    envelope = np.convolve(abs_signal, kernel, mode="same")

    # Threshold relative to peak
    peak = float(np.max(envelope)) if envelope.size else 0.0
    if peak == 0.0:
        return audio_samples
    threshold = peak * float(rel_threshold)

    min_run = max(1, int((min_silence_ms / 1000.0) * sampling_rate))

    def find_run_start(env: np.ndarray) -> int:
        count = 0
        for idx, val in enumerate(env):
            count = count + 1 if val >= threshold else 0
            if count >= min_run:
                return max(0, idx - min_run + 1)
        return 0

    def find_run_end(env: np.ndarray) -> int:
        count = 0
        for ridx, val in enumerate(env[::-1]):
            count = count + 1 if val >= threshold else 0
            if count >= min_run:
                # Convert reversed index back to forward index (inclusive end)
                idx = len(env) - (ridx + 1)
                return min(len(env), idx + min_run)
        return len(env)

    start_idx = find_run_start(envelope)
    end_idx = find_run_end(envelope)

    # Safety: ensure valid ordering
    if end_idx <= start_idx:
        return audio_samples

    # Apply symmetric padding around detected region
    pad_samples = max(0, int((padding_ms / 1000.0) * sampling_rate))
    padded_start = max(0, start_idx - pad_samples)
    padded_end = min(len(audio_samples), end_idx + pad_samples)

    if padded_end <= padded_start:
        return audio_samples

    return audio_samples[padded_start:padded_end]



def _hz_to_mel(f_hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + (f_hz / 700.0))


def _mel_to_hz(m_mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (m_mel / 2595.0) - 1.0)


def _create_mel_filter_bank(
    n_mels: int,
    n_fft: int,
    sampling_rate: int,
    fmin: float,
    fmax: Optional[float],
) -> np.ndarray:
    n_freqs = n_fft // 2 + 1
    if fmax is None:
        fmax = sampling_rate / 2.0
    # Mel points
    mels = np.linspace(_hz_to_mel(np.array([fmin], dtype=np.float32))[0], _hz_to_mel(np.array([fmax], dtype=np.float32))[0], num=n_mels + 2, dtype=np.float32)
    hz = _mel_to_hz(mels)
    # Bin numbers
    bins = np.floor((n_fft + 1) * hz / float(sampling_rate)).astype(int)
    bins = np.clip(bins, 0, n_freqs - 1)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_m_minus = bins[m - 1]
        f_m = bins[m]
        f_m_plus = bins[m + 1]
        if f_m_minus == f_m or f_m == f_m_plus:
            continue
        for k in range(f_m_minus, f_m):
            fb[m - 1, k] = (k - f_m_minus) / float(max(1, f_m - f_m_minus))
        for k in range(f_m, f_m_plus):
            fb[m - 1, k] = (f_m_plus - k) / float(max(1, f_m_plus - f_m))
    return fb


class FreeSpokenDigitDataset(Dataset):
    """PyTorch Dataset wrapping the HF Free Spoken Digit dataset.

    Applies optional silence trimming and (optional) resampling, returning
    a dictionary with keys: 'melspec' (FloatTensor [n_mels, T]), 'length' (int frames), 'label' (int).
    """

    def __init__(
        self,
        split: str = "train",
        rel_threshold: float = 0.08,
        min_silence_ms: int = 60,
        padding_ms: int = 100,
        target_sampling_rate: Optional[int] = None,
        normalize: bool = True,
        # Mel-spectrogram params
        n_mels: int = 64,
        n_fft: int = 400,
        hop_length: int = 160,
        win_length: int = 400,
        fmin: float = 0.0,
        fmax: Optional[float] = None,
        power: float = 2.0,
        log_mel: bool = True,
        eps: float = 1e-10,
    ) -> None:
        super().__init__()
        self.split = split
        self.rel_threshold = float(rel_threshold)
        self.min_silence_ms = int(min_silence_ms)
        self.padding_ms = int(padding_ms)
        self.target_sampling_rate = int(target_sampling_rate) if target_sampling_rate else None
        self.normalize = bool(normalize)

        self.dataset = load_dataset("mteb/free-spoken-digit-dataset")[split]

        # Mel configuration
        self.n_mels = int(n_mels)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.win_length = int(win_length)
        self.fmin = float(fmin)
        self.fmax = float(fmax) if fmax is not None else None
        self.power = float(power)
        self.log_mel = bool(log_mel)
        self.eps = float(eps)

        self._mel_filters: Dict[int, torch.Tensor] = {}
        self._hann_windows: Dict[int, torch.Tensor] = {}

    def __len__(self) -> int:
        return len(self.dataset)

    @staticmethod
    def _resample_linear(waveform: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        if orig_sr == target_sr:
            return waveform.astype(np.float32, copy=False)
        if waveform.size == 0:
            return waveform.astype(np.float32, copy=False)
        duration = float(waveform.shape[0]) / float(orig_sr)
        new_len = max(1, int(round(duration * float(target_sr))))
        x_old = np.linspace(0.0, duration, num=waveform.shape[0], endpoint=False, dtype=np.float32)
        x_new = np.linspace(0.0, duration, num=new_len, endpoint=False, dtype=np.float32)
        resampled = np.interp(x_new, x_old, waveform.astype(np.float32))
        return resampled.astype(np.float32, copy=False)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = self.dataset[index]

        audio = sample["audio"]
        if hasattr(audio, "array"):
            audio_array = audio.array
            sampling_rate = getattr(audio, "sampling_rate", None)
        else:
            audio_array = audio["array"]
            sampling_rate = audio["sampling_rate"]

        if sampling_rate is None:
            raise RuntimeError("Missing sampling_rate in audio sample")

        waveform = np.asarray(audio_array, dtype=np.float32)

        # Trim silence
        waveform = trim_silence(
            waveform,
            int(sampling_rate),
            rel_threshold=self.rel_threshold,
            min_silence_ms=self.min_silence_ms,
            padding_ms=self.padding_ms,
        )

        # Optional resample
        if self.target_sampling_rate is not None:
            waveform = self._resample_linear(waveform, int(sampling_rate), int(self.target_sampling_rate))

        # Optional amplitude normalization to [-1, 1] peak = 1
        if self.normalize and waveform.size:
            peak = float(np.max(np.abs(waveform)))
            if peak > 0:
                waveform = waveform / peak

        tensor = torch.tensor(waveform, dtype=torch.float32)

        effective_sr = int(self.target_sampling_rate) if self.target_sampling_rate is not None else int(sampling_rate)
        melspec = self._waveform_to_melspec(tensor, effective_sr)
        length = int(melspec.shape[1])
        label = int(sample.get("label", -1))

        return {"melspec": melspec, "length": length, "label": label}

    def _get_hann_window(self) -> torch.Tensor:
        key = self.win_length
        if key not in self._hann_windows:
            self._hann_windows[key] = torch.hann_window(self.win_length, periodic=True)
        return self._hann_windows[key]

    def _get_mel_filter(self, sampling_rate: int) -> torch.Tensor:
        if sampling_rate not in self._mel_filters:
            fb = _create_mel_filter_bank(
                n_mels=self.n_mels,
                n_fft=self.n_fft,
                sampling_rate=int(sampling_rate),
                fmin=self.fmin,
                fmax=self.fmax if self.fmax is not None else None,
            )
            self._mel_filters[sampling_rate] = torch.tensor(fb, dtype=torch.float32)
        return self._mel_filters[sampling_rate]

    def _waveform_to_melspec(self, waveform: torch.Tensor, sampling_rate: int) -> torch.Tensor:
        if waveform.ndim != 1:
            waveform = waveform.flatten()
        window = self._get_hann_window()
        stft = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            center=True,
            return_complex=True,
        )
        power_spec = stft.abs().pow(self.power)  # [n_freq, time]
        mel_fb = self._get_mel_filter(int(sampling_rate))  # [n_mels, n_freq]
        melspec = mel_fb @ power_spec  # [n_mels, time]
        if self.log_mel:
            melspec = torch.log(melspec + self.eps)
        return melspec.to(torch.float32)


def _collate_melspec(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    mels = [item["melspec"] for item in batch]
    if not mels:
        return {"melspec": torch.empty(0, 0, 0), "lengths": torch.empty(0, dtype=torch.int64), "labels": torch.empty(0, dtype=torch.int64)}
    n_mels = int(mels[0].shape[0])
    lengths = torch.tensor([int(m.shape[1]) for m in mels], dtype=torch.int64)
    t_max = int(lengths.max().item()) if lengths.numel() > 0 else 0
    padded = torch.zeros((len(mels), n_mels, t_max), dtype=torch.float32)
    for i, mel in enumerate(mels):
        t = int(mel.shape[1])
        if t > 0:
            padded[i, :, :t] = mel
    labels = torch.tensor([int(item["label"]) for item in batch], dtype=torch.int64)
    return {"melspec": padded, "lengths": lengths, "labels": labels}


def dataset(
    split: str = "train",
    rel_threshold: float = 0.08,
    min_silence_ms: int = 60,
    padding_ms: int = 50,
    target_sampling_rate: Optional[int] = None,
    normalize: bool = True,
) -> FreeSpokenDigitDataset:
    return FreeSpokenDigitDataset(
        split=split,
        rel_threshold=rel_threshold,
        min_silence_ms=min_silence_ms,
        padding_ms=padding_ms,
        target_sampling_rate=target_sampling_rate,
        normalize=normalize,
    )


def dataset_loader(
    split: str = "train",
    batch_size: int = 32,
    shuffle: Optional[bool] = None,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = False,
    persistent_workers: Optional[bool] = None,
    rel_threshold: float = 0.08,
    min_silence_ms: int = 60,
    padding_ms: int = 50,
    target_sampling_rate: Optional[int] = None,
    normalize: bool = True,
) -> DataLoader:
    ds = dataset(
        split=split,
        rel_threshold=rel_threshold,
        min_silence_ms=min_silence_ms,
        padding_ms=padding_ms,
        target_sampling_rate=target_sampling_rate,
        normalize=normalize,
    )

    if shuffle is None:
        shuffle = split == "train"

    if persistent_workers is None:
        persistent_workers = bool(num_workers > 0)

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        drop_last=bool(drop_last),
        persistent_workers=bool(persistent_workers),
        collate_fn=_collate_melspec,
    )

