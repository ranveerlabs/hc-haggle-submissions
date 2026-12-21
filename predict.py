import csv
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch

from model import Detector, detect, features


def intervals(mask, duration):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    for start, end in edges.reshape(-1, 2):
        if start < duration:
            yield int(start), min(int(end), duration)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    root = Path(__file__).parent
    checkpoint = torch.load(root / 'detector.pt', map_location='cpu', weights_only=True)
    state = checkpoint['model']
    model = Detector(len(state['mean']))
    model.load_state_dict(state)
    model.eval()
    trees = lgb.Booster(model_str=checkpoint['trees'])

    with (
        (root / 'test/videos.csv').open(newline='') as videos,
        np.load(root / 'test/embeddings.npz') as embeddings,
        (root / 'predictions.csv').open('w', newline='') as output,
    ):
        writer = csv.writer(output)
        writer.writerow(['id', 'start', 'end'])
        for row in csv.DictReader(videos):
            video = row['id']
            x = torch.from_numpy(embeddings[video]).float()
            if not len(x):
                continue
            mask = detect(model, trees, features(x))
            duration = float(row.get('duration') or len(x))
            for start, end in intervals(mask, duration):
                writer.writerow([video, start, end])


if __name__ == '__main__':
    main()
