import sys

import lightgbm as lgb
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from dataset import get_data
from model import Detector, detect, features


def prepare():
    groups = [[] for _ in range(5)]
    for group, x, labels, actual in get_data():
        z = features(torch.from_numpy(x).float()) if len(x) else None
        groups[group].append((z, torch.from_numpy(labels), actual))
    return groups


def fit(videos):
    torch.manual_seed(42)
    xs, ys = zip(*[(x, y) for x, y, _ in videos if x is not None])
    values = torch.cat(xs)
    model = Detector(values.shape[1])
    std, mean = torch.std_mean(values, dim=0)
    model.mean.copy_(mean)
    model.scale.copy_(std.clamp_min(1e-6))
    model.scale[1024:] /= 2

    width, overlap = torch.cat(ys).unbind(1)
    data = lgb.Dataset(values[:, 1024:].contiguous().numpy(),
                       label=(overlap / width).numpy(), weight=width.contiguous().numpy())
    del values
    trees = lgb.train(dict(objective='cross_entropy', learning_rate=0.08, num_leaves=15,
                           min_data_in_leaf=65, feature_fraction=0.75, lambda_l2=4,
                           num_threads=1, verbosity=-1), data, num_boost_round=40)

    clips = [clip for x in xs for clip in model.normalize(x).split(32)]
    labels = [clip for y in ys for clip in y.split(32)]
    x = pad_sequence(clips, batch_first=True)
    y = pad_sequence(labels, batch_first=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015)
    for i in torch.randperm(len(x)).split(96):
        width, overlap = y[i].unbind(-1)
        logits = model(x[i], width > 0)
        targets = overlap / width.clamp_min(1e-6)
        loss = F.binary_cross_entropy_with_logits(
            logits, targets, weight=width, pos_weight=torch.tensor(5.), reduction='sum'
        ) / width.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval(), trees


def evaluate(model, trees, videos):
    found = predicted = actual = 0.
    for x, labels, seconds in videos:
        actual += seconds
        if x is not None:
            flagged = detect(model, trees, x)
            width, overlap = labels[flagged].double().sum(0).tolist()
            found += overlap
            predicted += width
    return np.array([found, predicted - found, actual - found])


def report(name, totals):
    tp, fp, fn = totals
    denominator = 2 * tp + fp + fn
    f1 = 2 * tp / denominator if denominator else 1.
    print(f'{name} F1={f1:.4f}  TP={tp:.1f}s  FP={fp:.1f}s  FN={fn:.1f}s', flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    groups = prepare()
    held_out = groups.pop()
    if '--cv' in sys.argv:
        totals = np.zeros(3)
        checkpoints = []
        for i, validation in enumerate(groups):
            train = [v for j, group in enumerate(groups) if j != i for v in group]
            model, trees = fit(train)
            checkpoints.append({'model': model.state_dict(), 'trees': trees.model_to_string()})
            result = evaluate(model, trees, validation)
            report(f'Fold {i + 1}', result)
            totals += result
        report('Combined', totals)
        torch.save(checkpoints, 'folds.pt')
    else:
        model, trees = fit([v for group in groups for v in group])
        torch.save({'model': model.state_dict(), 'trees': trees.model_to_string()}, 'detector.pt')
        report('Final held-out', evaluate(model, trees, held_out))
