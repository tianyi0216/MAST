"""Box-consistent spectrogram augmentations (paper App. "Augmentations").

The operations run on a [128, 1024] (freq x time) log-mel image with boxes
[mel_low, mel_high, frame_start, frame_end, offset, extra]; `extra` travels with each box (pseudo-label
confidence in self-training). Stored chunks are [1024, 128] (time x freq): `augment_example` transposes in and
out and converts detector boxes [x1, y1, x2, y2] = [mel_low, frame_start, mel_high, frame_end].

Per example, with probability `prob`, a random subset of 1..max_augmentations operations is applied: time
shift, frequency shift, time warp, frequency masking, time masking, Gaussian noise, volume scaling,
background mixing with the noise bank, and Mixup or CutMix with a second training example. After geometric
operations boxes are clipped to the image and dropped if too small or largely masked.
"""
import copy
import glob
import os

import cv2
import numpy as np


class FbankSpecAugmentation:
    def __init__(self, mel_bins=128, time_frames=1024, noise_bank_dir=None, max_noise_per_category=10):
        self.mel_bins = mel_bins
        self.time_frames = time_frames
        self.noise_bank_dir = noise_bank_dir
        self.max_noise_per_category = max_noise_per_category
        self._noise = None

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def get_random_probability(p=0.3):
        return np.random.random() < p

    @staticmethod
    def roll_zero_pad(arr, shift, axis):
        """Roll without wrap-around; the exposed edge is filled with the image minimum."""
        arr = np.roll(arr, shift, axis=axis)
        fill = arr.min()
        if shift > 0:
            if axis == 0:
                arr[:shift, :] = fill
            else:
                arr[:, :shift] = fill
        elif shift < 0:
            if axis == 0:
                arr[shift:, :] = fill
            else:
                arr[:, shift:] = fill
        return arr

    def clip_and_filter_boxes(self, boxes, min_fbank_width=2, min_time_height=3):
        """Clip boxes to the image and drop those narrower than 2 mel bins or shorter than 3 frames."""
        if len(boxes) == 0:
            return np.zeros((0, 6))
        boxes = np.array(boxes, dtype=np.float64).reshape(-1, 6)
        boxes[:, 0:2] = np.clip(boxes[:, 0:2], 0, self.mel_bins)
        boxes[:, 2:4] = np.clip(boxes[:, 2:4], 0, self.time_frames)
        keep = ((boxes[:, 1] - boxes[:, 0]) >= min_fbank_width) & ((boxes[:, 3] - boxes[:, 2]) >= min_time_height)
        return boxes[keep]

    def noise_samples(self):
        """Raw fbank noise samples <noise_bank_dir>/<category>/*.npy as [128, 1024] arrays (loaded once)."""
        if self._noise is None:
            self._noise = []
            root = self.noise_bank_dir
            if root and os.path.isdir(root):
                for category in sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))):
                    files = sorted(glob.glob(os.path.join(root, category, '*.npy')))[:self.max_noise_per_category]
                    for f in files:
                        sample = np.load(f).astype(np.float32)
                        if sample.shape == (self.time_frames, self.mel_bins):
                            sample = sample.T
                        if sample.shape == (self.mel_bins, self.time_frames):
                            self._noise.append(np.ascontiguousarray(sample))
            if not self._noise:
                print(f"Warning: no noise-bank samples under {root}; background mixing disabled")
        return self._noise

    # ---------------------------------------------------------------- operations (image [F, T], boxes [N, 6])
    def random_gaussian_noise(self, image, boxes, enable=True):
        noise_std = np.random.uniform(0.01, 0.03) * np.std(image)
        return image + np.random.normal(0, noise_std, image.shape), np.array(boxes)

    def volume_scaling(self, image, boxes, enable=True):
        return image * np.random.uniform(0.7, 1.3), np.array(boxes)

    def random_time_shift(self, image, boxes, enable=True):
        """Shift by up to +-100 frames (about 1 s)."""
        if len(boxes) == 0:
            return image, np.array(boxes)
        max_shift = min(100, self.time_frames // 10)
        shift = np.random.randint(-max_shift, max_shift)
        new_boxes = np.array(boxes, dtype=np.float64)
        new_boxes[:, 2:4] += shift
        return self.roll_zero_pad(image.copy(), shift, axis=1), self.clip_and_filter_boxes(new_boxes)

    def random_fbank_shift(self, image, boxes, enable=True):
        """Shift by up to +-12 mel bins."""
        if len(boxes) == 0:
            return image, np.array(boxes)
        max_shift = min(12, self.mel_bins // 10)
        shift = np.random.randint(-max_shift, max_shift)
        new_boxes = np.array(boxes, dtype=np.float64)
        new_boxes[:, 0:2] += shift
        return self.roll_zero_pad(image.copy(), shift, axis=0), self.clip_and_filter_boxes(new_boxes)

    def time_warp(self, image, boxes, enable=True):
        """Rescale the time axis by up to +-8% around the chunk center; boxes follow the same map."""
        F, T = image.shape
        scale = 1 + np.random.uniform(-0.08, 0.08)
        new_t = int(T * scale)
        warped = cv2.resize(image.astype(np.float32), (new_t, F), interpolation=cv2.INTER_LINEAR)
        if new_t >= T:
            start = (new_t - T) // 2
            warped = warped[:, start:start + T]
        else:
            pad = np.full((F, T), image.min(), dtype=np.float32)
            start = (T - new_t) // 2
            pad[:, start:start + new_t] = warped
            warped = pad
        new_boxes = np.array(boxes, dtype=np.float64).reshape(-1, 6)
        if len(new_boxes) > 0:
            center = T / 2
            new_boxes[:, 2:4] = (new_boxes[:, 2:4] - center) * scale + center
            new_boxes = self.clip_and_filter_boxes(new_boxes)
        return warped, new_boxes

    def fbank_frequency_masking(self, image, boxes, enable=True):
        """Mask 3-15 mel bins; boxes with at least half of their band masked are removed."""
        width = np.random.randint(3, 15)
        start = np.random.randint(0, max(1, self.mel_bins - width))
        masked = image.copy()
        masked[start:start + width, :] = image.min()
        return masked, self._drop_masked(boxes, 0, start, start + width)

    def time_masking(self, image, boxes, enable=True):
        """Mask 10-50 frames; boxes with at least half of their duration masked are removed."""
        width = np.random.randint(10, 50)
        start = np.random.randint(0, max(1, self.time_frames - width))
        masked = image.copy()
        masked[:, start:start + width] = image.min()
        return masked, self._drop_masked(boxes, 2, start, start + width)

    @staticmethod
    def _drop_masked(boxes, col, lo, hi):
        boxes = np.array(boxes, dtype=np.float64).reshape(-1, 6)
        if len(boxes) == 0:
            return boxes
        overlap = np.clip(np.minimum(boxes[:, col + 1], hi) - np.maximum(boxes[:, col], lo), 0, None)
        size = np.maximum(boxes[:, col + 1] - boxes[:, col], 1)
        return boxes[overlap / size < 0.5]

    def background_mixing(self, image, boxes, background_samples, enable=True):
        """Weighted mix (weight 0.05-0.25) with a random noise-bank sample of the same shape."""
        if not background_samples:
            return image, np.array(boxes)
        bg = background_samples[np.random.randint(len(background_samples))]
        if bg.shape != image.shape:
            return image, np.array(boxes)
        w = np.random.uniform(0.05, 0.25)
        return (1 - w) * image + w * bg, np.array(boxes)

    def mixup_augmentation(self, image1, boxes1, image2, boxes2, alpha=0.4):
        """lam ~ Beta(alpha, alpha); the mixed image keeps the boxes of both examples."""
        lam = np.random.beta(alpha, alpha)
        mixed = lam * image1 + (1 - lam) * image2
        b1 = np.array(boxes1, dtype=np.float64).reshape(-1, 6)
        b2 = np.array(boxes2, dtype=np.float64).reshape(-1, 6)
        return mixed, np.concatenate([b1, b2], axis=0)

    def cutmix_augmentation(self, image1, boxes1, image2, boxes2, alpha=1.0):
        """Paste a random rectangle of image2 into image1. Boxes of image1 keep their largest visible part
        (dropped if more than 70% is covered); boxes of image2 are clipped to the pasted region and kept if at
        least 30% stays visible."""
        F, T = image1.shape
        lam = np.random.beta(alpha, alpha)
        cut_ratio = np.sqrt(1.0 - lam)
        cut_h, cut_w = int(F * cut_ratio), int(T * cut_ratio)
        cy, cx = np.random.randint(F), np.random.randint(T)
        y1, y2 = np.clip(cy - cut_h // 2, 0, F), np.clip(cy + cut_h // 2, 0, F)
        x1, x2 = np.clip(cx - cut_w // 2, 0, T), np.clip(cx + cut_w // 2, 0, T)
        mixed = image1.copy()
        mixed[y1:y2, x1:x2] = image2[y1:y2, x1:x2]

        out = []
        for box in np.array(boxes1, dtype=np.float64).reshape(-1, 6):
            f_lo, f_hi, t0, t1 = box[:4]
            if not (f_hi > y1 and f_lo < y2 and t1 > x1 and t0 < x2):
                out.append(box.copy())
                continue
            covered = (min(f_hi, y2) - max(f_lo, y1)) * (min(t1, x2) - max(t0, x1))
            if covered / max((f_hi - f_lo) * (t1 - t0), 1) > 0.7:
                continue
            freq_parts = ([(f_lo, min(f_hi, y1))] if f_lo < y1 else []) + ([(max(f_lo, y2), f_hi)] if f_hi > y2 else [])
            time_parts = ([(t0, min(t1, x1))] if t0 < x1 else []) + ([(max(t0, x2), t1)] if t1 > x2 else [])
            best, best_area = None, 0.0
            for fp in freq_parts:          # a visible rectangle needs a visible range on both axes
                for tp in time_parts:
                    area = (fp[1] - fp[0]) * (tp[1] - tp[0])
                    if area > best_area:
                        best, best_area = (fp, tp), area
            if best is not None:
                clipped = box.copy()
                clipped[0:2], clipped[2:4] = best
                if clipped[1] - clipped[0] >= 3 and clipped[3] - clipped[2] >= 5:
                    out.append(clipped)
        for box in np.array(boxes2, dtype=np.float64).reshape(-1, 6):
            f_lo, f_hi, t0, t1 = box[:4]
            if not (f_hi > y1 and f_lo < y2 and t1 > x1 and t0 < x2):
                continue
            clipped = box.copy()
            clipped[0], clipped[1] = max(f_lo, y1), min(f_hi, y2)
            clipped[2], clipped[3] = max(t0, x1), min(t1, x2)
            vis_f, vis_t = clipped[1] - clipped[0], clipped[3] - clipped[2]
            if vis_f >= 3 and vis_t >= 5 and vis_f * vis_t / max((f_hi - f_lo) * (t1 - t0), 1) >= 0.3:
                out.append(clipped)
        return mixed, (np.array(out) if out else np.zeros((0, 6)))

    # ---------------------------------------------------------------- pipeline
    def apply_augmentation_pipeline(self, image, boxes, partner=None, augment_prob=0.9, max_augmentations=3):
        """image [F, T], boxes [N, 6]; partner = (image2, boxes2) enables Mixup / CutMix."""
        boxes = np.array(boxes, dtype=np.float64).reshape(-1, 6)
        if not self.get_random_probability(augment_prob):
            return image, boxes
        ops = [self.random_time_shift, self.random_fbank_shift, self.time_warp, self.fbank_frequency_masking,
               self.time_masking, self.random_gaussian_noise, self.volume_scaling]
        bank = self.noise_samples()
        if bank:
            ops.append(lambda img, bx, enable=True: self.background_mixing(img, bx, bank))
        if partner is not None:
            image2, boxes2 = partner

            def mix(img, bx, enable=True):
                if np.random.random() < 0.5:
                    return self.mixup_augmentation(img, bx, image2, boxes2, alpha=0.4)
                return self.cutmix_augmentation(img, bx, image2, boxes2, alpha=1.0)
            ops.insert(0, mix)  # combines whole images, so it runs before the other operations
        k = np.random.randint(1, min(max_augmentations, len(ops)) + 1)
        chosen = sorted(np.random.choice(len(ops), size=k, replace=False))
        aug_image, aug_boxes = image.copy(), boxes.copy()
        for i in chosen:
            aug_image, aug_boxes = ops[i](aug_image, aug_boxes, enable=True)
            aug_boxes = np.array(aug_boxes, dtype=np.float64).reshape(-1, 6)
            if len(boxes) > 0 and len(aug_boxes) == 0:
                break
        return aug_image, aug_boxes

    def augment_example(self, spec, boxes, extras=None, partner=None, prob=0.9, max_augmentations=3):
        """Stored layout in and out.

        spec [1024, 128]; boxes [N, 4] detector boxes; extras [N] values carried with the boxes (default 1);
        partner (spec2, boxes2[, extras2]) for Mixup / CutMix. Returns (spec, boxes, extras); the input is
        returned unchanged when the augmentations remove every box of an example that had boxes.
        """
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        extras = np.ones(len(boxes)) if extras is None else np.asarray(extras, dtype=np.float64).reshape(-1)

        def to_fbank(b, e):
            b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
            e = np.ones(len(b)) if e is None else np.asarray(e, dtype=np.float64).reshape(-1)
            return np.stack([b[:, 0], b[:, 2], b[:, 1], b[:, 3], np.zeros(len(b)), e], axis=1)

        pair = None
        if partner is not None:
            p_spec, p_boxes = partner[0], partner[1]
            p_extras = partner[2] if len(partner) > 2 else None
            pair = (np.ascontiguousarray(np.asarray(p_spec, dtype=np.float32).T), to_fbank(p_boxes, p_extras))
        image = np.ascontiguousarray(np.asarray(spec, dtype=np.float32).T)
        out_image, out = self.apply_augmentation_pipeline(image, to_fbank(boxes, extras), pair, prob,
                                                          max_augmentations)
        if len(boxes) > 0 and len(out) == 0:
            return spec, boxes, extras
        det = np.stack([out[:, 0], out[:, 2], out[:, 1], out[:, 3]], axis=1)
        return np.ascontiguousarray(np.asarray(out_image, dtype=np.float32).T), det, out[:, 5]
