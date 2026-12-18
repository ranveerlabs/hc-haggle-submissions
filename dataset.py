import json
from pathlib import Path

import numpy as np


def get_data():
    folder = Path('train') if Path('train/train.json').exists() else Path('.')
    rows = json.loads((folder / 'train.json').read_text())
    people = sorted({row['person'] for row in rows})
    people = np.random.default_rng(42).permutation(people)
    fifth = (len(people) + 4) // 5
    train, validation, held_out = np.split(people, [3 * fifth, 4 * fifth])
    fold = {person: i for i, group in enumerate((train, validation, held_out)) for person in group}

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
            yield fold[row['person']], x, labels, actual
