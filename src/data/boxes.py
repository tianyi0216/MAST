"""Box coordinates: Hz / seconds <-> Kaldi fbank bins / frames, and the detector box layout.

Stored boxes: [freq_low_hz, freq_high_hz, time_start_s, time_end_s, offset_s, label] (chunk-relative).
fbank boxes:  [mel_low, mel_high, frame_start, frame_end, offset, label]
detector:     [x1, y1, x2, y2] = [mel_low, frame_start, mel_high, frame_end]
"""
import numpy as np


def hz_to_mel_htk(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz_htk(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def create_kaldi_fbank_frequencies(sample_rate=16000, num_mel_bins=128, low_freq=20.0, high_freq=0.0):
    """Center frequencies (Hz) of the HTK mel bins used by torchaudio's Kaldi fbank (20 Hz to Nyquist)."""
    if high_freq <= 0.0:
        high_freq = sample_rate / 2.0
    mel_points = np.linspace(hz_to_mel_htk(low_freq), hz_to_mel_htk(high_freq), num_mel_bins + 2)
    return np.array([mel_to_hz_htk(m) for m in mel_points])[1:-1]


def _num(v):
    return float(v.decode('utf-8') if isinstance(v, bytes) else v)


def convert_boxes_to_fbank_coordinates(boxes, sample_rate=16000, chunk_duration=10.24, num_mel_bins=128,
                                       target_length=1024, frame_shift=10.0, frame_length=25.0):
    """Hz/s boxes -> fbank boxes. Frequencies snap to the nearest bin center; times floor/ceil to 10 ms frames."""
    fbank_centers_hz = create_kaldi_fbank_frequencies(sample_rate=sample_rate, num_mel_bins=num_mel_bins)
    converted_boxes = []
    for box in boxes:
        freq_low, freq_high, time_start, time_end = _num(box[0]), _num(box[1]), _num(box[2]), _num(box[3])
        if len(box) == 5:  # [freq_low, freq_high, time_start, time_end, label]
            offset = 0.0
            label = box[4].decode('utf-8') if isinstance(box[4], bytes) else str(box[4])
        else:              # [freq_low, freq_high, time_start, time_end, offset, label]
            offset = _num(box[4])
            label = box[5].decode('utf-8') if isinstance(box[5], bytes) else str(box[5])

        fbank_low = int(np.clip(int(np.argmin(np.abs(fbank_centers_hz - freq_low))), 0, num_mel_bins - 1))
        fbank_high = int(np.clip(int(np.argmin(np.abs(fbank_centers_hz - freq_high))), 0, num_mel_bins - 1))
        if fbank_low >= fbank_high:
            if fbank_high < num_mel_bins - 1:
                fbank_high = fbank_low + 1
            else:
                fbank_low = max(0, fbank_high - 1)

        frame_shift_seconds = frame_shift / 1000.0
        frame_start = int(np.floor((time_start - offset) / frame_shift_seconds))
        frame_end = int(np.ceil((time_end - offset) / frame_shift_seconds))
        frame_start = int(np.clip(frame_start, 0, target_length))
        frame_end = int(np.clip(frame_end, 0, target_length))
        if frame_end <= frame_start:
            frame_end = min(frame_start + 1, target_length)
        converted_boxes.append([fbank_low, fbank_high, frame_start, frame_end, offset, label])
    return converted_boxes


def convert_mel_to_detector_format(boxes):
    """fbank boxes -> [x1, y1, x2, y2]; degenerate boxes are widened to one bin / frame."""
    out = []
    for box in boxes:
        mel_low, mel_high, frame_start, frame_end = box[0], box[1], box[2], box[3]
        if mel_low >= mel_high:
            if mel_high >= 127:
                mel_low = max(0, mel_high - 1)
            else:
                mel_high = mel_low + 1
        if frame_start >= frame_end:
            if frame_end >= 1023:
                frame_start = max(0, frame_end - 1)
            else:
                frame_end = frame_start + 1
        b = [float(mel_low), float(frame_start), float(mel_high), float(frame_end)]
        if b[2] - b[0] > 0 and b[3] - b[1] > 0:
            out.append(b)
    return out


def boxes_for_chunk(events, chunk_start, chunk_duration, min_duration=0.1, max_freq_hz=8000.0):
    """Clip file-level events [(freq_low, freq_high, t0, t1, label), ...] to one chunk.

    Events overlapping the chunk are kept, clipped in time, and dropped if shorter than `min_duration`
    after clipping. Events entirely above the filterbank range are dropped; the rest are clipped to it.
    Returns rows [freq_low, freq_high, t0_rel, t1_rel, 0.0] and their labels.
    """
    rows, labels = [], []
    chunk_end = chunk_start + chunk_duration
    for f_lo, f_hi, t0, t1, label in events:
        if f_lo >= max_freq_hz:
            continue
        if not (t1 > chunk_start and t0 < chunk_end):
            continue
        a = max(0.0, t0 - chunk_start)
        b = min(chunk_duration, t1 - chunk_start)
        if b - a < min_duration:
            continue
        rows.append([float(f_lo), float(min(f_hi, max_freq_hz)), float(a), float(b), 0.0])
        labels.append(label)
    return rows, labels
