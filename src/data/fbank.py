"""Audio -> 10.24 s chunks -> 1024x128 Kaldi log-mel filterbanks (the AudioMAE input format).

16 kHz mono, 50% overlap (5.12 s hop). A trailing remainder of at least half a chunk is zero-padded,
shorter remainders are dropped; a file shorter than one chunk is zero-padded. Each chunk is mean-centered
and converted with torchaudio's Kaldi fbank (25 ms Hanning window, 10 ms shift, HTK mel, no dither).
No normalization here: dataset statistics are applied at training time.
"""
import os
from typing import Dict, List, Optional

import numpy as np
import torch
import torchaudio

SAMPLE_RATE = 16000
CHUNK_DURATION = 10.24
OVERLAP = 0.5
NUM_MEL_BINS = 128
TARGET_LENGTH = 1024


def load_audio(path: str, sample_rate: int = SAMPLE_RATE) -> Optional[torch.Tensor]:
    """Mono waveform [1, N] at `sample_rate` (soundfile decoding, librosa fallback for other formats)."""
    try:
        import soundfile as sf

        data, sr = sf.read(path, dtype="float32", always_2d=True)
        waveform = torch.from_numpy(data.T.copy())
    except Exception:
        try:
            import librosa

            data, sr = librosa.load(path, sr=None, mono=False)
            waveform = torch.from_numpy(np.atleast_2d(data).astype(np.float32))
        except Exception as e:
            print(f"Error loading {path}: {e}")
            return None
    if sr != sample_rate:
        waveform = torchaudio.transforms.Resample(sr, sample_rate)(waveform)
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
    return waveform


def kaldi_fbank(waveform: torch.Tensor, sample_rate: int = SAMPLE_RATE, num_mel_bins: int = NUM_MEL_BINS,
                target_length: int = TARGET_LENGTH) -> torch.Tensor:
    """[1, N] waveform -> [target_length, num_mel_bins] (time, freq)."""
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    waveform = waveform - waveform.mean()
    fbank = torchaudio.compliance.kaldi.fbank(
        waveform, htk_compat=True, sample_frequency=sample_rate, use_energy=False,
        window_type='hanning', num_mel_bins=num_mel_bins, dither=0.0, frame_shift=10,
    )
    p = target_length - fbank.shape[0]
    if p > 0:
        fbank = torch.nn.ZeroPad2d((0, 0, 0, p))(fbank)
    elif p < 0:
        fbank = fbank[:target_length, :]
    return fbank


class FbankChunker:
    def __init__(self, sample_rate: int = SAMPLE_RATE, chunk_duration: float = CHUNK_DURATION,
                 overlap: float = OVERLAP, num_mel_bins: int = NUM_MEL_BINS, target_length: int = TARGET_LENGTH):
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        self.num_mel_bins = num_mel_bins
        self.target_length = target_length
        self.chunk_samples = int(chunk_duration * sample_rate)
        self.hop_samples = int(self.chunk_samples * (1 - overlap))

    def split(self, waveform: torch.Tensor) -> List[torch.Tensor]:
        waveform = waveform.squeeze()
        audio_length = len(waveform)
        chunks = []
        if audio_length <= self.chunk_samples:
            padded = torch.zeros(self.chunk_samples)
            padded[:audio_length] = waveform
            chunks.append(padded)
        else:
            start = 0
            while start + self.chunk_samples <= audio_length:
                chunks.append(waveform[start:start + self.chunk_samples])
                start += self.hop_samples
            if start < audio_length:
                remaining = waveform[start:]
                if len(remaining) >= self.chunk_samples * 0.5:
                    padded = torch.zeros(self.chunk_samples)
                    padded[:len(remaining)] = remaining
                    chunks.append(padded)
        return chunks

    def process_file(self, path: str) -> List[Dict]:
        """List of {chunk_index, start_time, end_time, spectrogram [1024, 128]} for one audio file."""
        waveform = load_audio(path, self.sample_rate)
        if waveform is None:
            return []
        out = []
        for i, chunk in enumerate(self.split(waveform)):
            fbank = kaldi_fbank(chunk.unsqueeze(0), self.sample_rate, self.num_mel_bins, self.target_length)
            out.append({
                'chunk_index': i,
                'start_time': i * self.hop_samples / self.sample_rate,
                'end_time': (i * self.hop_samples + self.chunk_samples) / self.sample_rate,
                'spectrogram': fbank.numpy().astype(np.float32),
            })
        return out


def write_unlabeled_hdf5(audio_files: List[str], output_path: str, chunker: Optional[FbankChunker] = None,
                         compression: Optional[str] = None, prefix: str = "", relative_to: Optional[str] = None) -> int:
    """One group per chunk with a 'spectrogram' dataset; returns the number of chunks written."""
    import h5py
    from tqdm import tqdm

    chunker = chunker or FbankChunker()
    total = 0
    with h5py.File(output_path, 'w') as hdf:
        for path in tqdm(audio_files, desc=f"fbank -> {output_path}"):
            stem = prefix + path.replace('\\', '/').split('/')[-1].rsplit('.', 1)[0]
            for c in chunker.process_file(path):
                group = hdf.create_group(f"{stem}_chunk_{c['chunk_index']:04d}")
                group.create_dataset('spectrogram', data=c['spectrogram'], compression=compression)
                group.attrs['original_file'] = os.path.relpath(path, relative_to) if relative_to else path
                group.attrs['chunk_index'] = c['chunk_index']
                group.attrs['start_time'] = c['start_time']
                group.attrs['end_time'] = c['end_time']
                group.attrs['split'] = 'pretrain'
                group.attrs['feature_type'] = 'kaldi_fbank'
                total += 1
    return total
