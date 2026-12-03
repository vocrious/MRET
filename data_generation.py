"""Algorithm 1 and the manuscript’s duration-aware event representation."""
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset



def activity(timestamps, step_us):
    ticks = (timestamps - timestamps[0]) // step_us
    return np.bincount(ticks)


def boundaries(timestamps, step_us=1000, wavelet="sym4", level=2,
               percentile=85.0, offset_us=None):
    import pywt

    counts = activity(timestamps, step_us)
    basis = pywt.Wavelet(wavelet)
    if len(counts) < 2 or pywt.dwt_max_level(len(counts), basis.dec_len) < level:
        return np.empty(0, dtype=np.int64)
    detail = np.abs(pywt.wavedec(counts, basis, mode="symmetric", level=level)[1])
    positions = np.flatnonzero(detail > np.percentile(detail, percentile))
    if offset_us is None:
        offset_us = round((basis.dec_len - 1) * (2**level - 1) * step_us / 2)
    times = timestamps[0] + positions * 2**level * step_us + offset_us
    return times[(times >= timestamps[0]) & (times <= timestamps[-1])]


def partition(timestamps, candidates, minimum=3500, maximum=7500):
    """Return chronological, non-overlapping half-open event index ranges."""
    if not 0 < minimum <= maximum:
        raise ValueError("Expected 0 < minimum <= maximum")
    if len(timestamps) == 0:
        raise ValueError("An action sample must contain at least one event")
    if np.any(timestamps[1:] < timestamps[:-1]):
        raise ValueError("Keep events ordered by timestamp")
    # Map a candidate to the latest event at or before it for the backward scan.
    cuts = np.unique(np.searchsorted(timestamps, candidates, side="right") - 1)
    windows = []
    end = len(timestamps)
    while end:
        lower = max(0, end - maximum)
        index = cuts.searchsorted(end - minimum, side="right") - 1
        start = int(cuts[index]) if index >= 0 and cuts[index] >= lower else lower
        windows.append((start, end))
        end = start
    return windows[::-1]


def tokenize(events, start, end, height, width, patch=6, bins=2,
             epsilon=1e-3, min_active_pixels=1, drop_token=0.0):
    x, y, timestamps, polarity = events.T
    duration = int(end - start)
    bin_index = np.minimum((timestamps - start) * bins // max(1, duration), bins - 1)
    grid_h, grid_w = (height + patch - 1) // patch, (width + patch - 1) // patch
    frames = np.zeros((grid_h * patch, grid_w * patch, 2, bins), np.float32)
    np.add.at(frames, (y, x, polarity, bin_index), 1)
    patches = frames.reshape(grid_h, patch, grid_w, patch, 2, bins)
    patches = patches.transpose(0, 2, 1, 3, 4, 5).reshape(grid_h * grid_w, patch * patch, 2, bins)
    active = np.count_nonzero(patches.sum(axis=(2, 3)), axis=1)
    indices = np.flatnonzero(active >= min_active_pixels)
    if not len(indices):
        indices = np.array([active.argmax()])
    if drop_token and len(indices) > 1:
        indices = np.sort(np.random.choice(indices, max(1, int(len(indices) * (1-drop_token))),
                                           replace=False))
    values = patches[indices].reshape(len(indices), -1)
    rate = values / (duration / (1000 * bins) + epsilon)
    coords = np.stack(((indices % grid_w + .5) / grid_w, (indices // grid_w + .5) / grid_h), axis=1)
    return torch.from_numpy(np.log1p(np.concatenate((values, rate), axis=1))), torch.from_numpy(coords.astype(np.float32))


class EventDataset(Dataset):
    def __init__(self, root, manifest, classes, segmentation, patch=6, bins=2, training=False):
        self.root = Path(root)
        with Path(manifest).open(newline="", encoding="utf-8-sig") as handle:
            self.rows = list(csv.DictReader(handle))
        self.classes = classes
        self.segmentation = segmentation
        self.patch, self.bins, self.training = patch, bins, training
        if not self.rows:
            raise ValueError("Empty manifest: " + str(manifest))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with np.load(self.root / row["file"], allow_pickle=False) as sample:
            events = sample["events"].astype(np.int64)
            height, width = (int(value) for value in sample["sensor_hw"])
        label = int(row["label"])
        if not 0 <= label < self.classes or events.ndim != 2 or events.shape[1] != 4 or len(events) == 0:
            raise ValueError("Invalid event sample: " + row["file"])
        x, y, timestamps, polarity = events.T
        if (np.any(np.diff(timestamps) < 0) or np.any((x < 0) | (x >= width)) or
                np.any((y < 0) | (y >= height)) or np.any((polarity != 0) & (polarity != 1))):
            raise ValueError("Invalid event coordinates, order, or polarities: " + row["file"])
        if self.training:
            # Crop and translate spatially while retaining a fixed sensor coordinate system.
            crop_h, crop_w = np.random.randint(max(1, int(.7 * height)), height + 1), np.random.randint(max(1, int(.7 * width)), width + 1)
            y0, x0 = np.random.randint(height - crop_h + 1), np.random.randint(width - crop_w + 1)
            crop = events[(x >= x0) & (x < x0 + crop_w) & (y >= y0) & (y < y0 + crop_h)].copy()
            if len(crop):
                crop[:, 0] += np.random.randint(width - crop_w + 1) - x0
                crop[:, 1] += np.random.randint(height - crop_h + 1) - y0
                events = crop
        timestamps = events[:, 2]
        params = self.segmentation
        candidates = boundaries(timestamps, **{k: v for k, v in params.items()
                                               if k not in ("minimum", "maximum")})
        sequence = []
        origin, previous = int(timestamps[0]), None
        for left, right in partition(timestamps, candidates, params["minimum"], params["maximum"]):
            start, end = int(timestamps[left]), int(timestamps[right - 1])
            center = (start + end) / 2
            duration_gap = 0.0 if previous is None else (center - previous) / 1000
            tokens, positions = tokenize(events[left:right], start, end, height, width, self.patch,
                                         self.bins, drop_token=.2 if self.training else 0)
            sequence.append((tokens, positions, duration_gap, (center - origin) / 1000))
            previous = center
        return sequence, label
