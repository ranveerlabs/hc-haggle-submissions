import json
from pathlib import Path

import numpy as np


def video_folds(rows):
    people = sorted({row['person'] for row in rows})
    groups = np.array_split(np.random.default_rng(42).permutation(people), 5)
    fold = {person: i for i, group in enumerate(groups) for person in group}
    return {row['id']: fold[row['person']] for row in rows}


def get_data():
    folder = Path('train') if Path('train/train.json').exists() else Path('.')
    rows = json.loads((folder / 'train.json').read_text())
    folds = video_folds(rows)

    with np.load(folder / 'embeddings.npz') as embeddings:
        for row in rows:
            x = embeddings[row['id']]
            duration = row['duration']
            left = np.arange(len(x), dtype=np.float64)
            right = np.minimum(left + 1, duration)
            overlap = np.zeros(len(x))
            actual = 0
            for start, end in row['segments']:
                start = max(0, start)
                end = min(duration, end)
                actual += max(0, end - start)
                overlap += np.maximum(0, np.minimum(right, end) - np.maximum(left, start))
            labels = np.column_stack((right - left, overlap)).astype(np.float32)
            yield folds[row['id']], x, labels, actual
