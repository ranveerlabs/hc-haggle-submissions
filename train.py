import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from dataset import get_data
from model import Detector, features


def prepare():
    folds = [[], [], []]
    for group, x, labels, actual in get_data():
        z = features(torch.from_numpy(x).float()) if len(x) else None
        folds[group].append((z, torch.from_numpy(labels), actual))
    return folds


def batches(videos, model):
    clips, labels = [], []
    for x, y, _ in videos:
        if x is not None:
            clips.extend(((x - model.mean) / model.scale).clamp(-6, 6).split(32))
            labels.extend(y.split(32))
    return pad_sequence(clips, batch_first=True), pad_sequence(labels, batch_first=True)


def train_epoch(model, optimizer, x, labels):
    model.train()
    total = 0
    for i in torch.randperm(len(x)).split(96):
        width, overlap = labels[i].unbind(-1)
        logits = model(x[i], width > 0)
        targets = overlap / width.clamp_min(1e-6)
        loss = F.binary_cross_entropy_with_logits(
            logits, targets, weight=width, pos_weight=torch.tensor(5.), reduction='sum'
        ) / width.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(i)
    return total / len(x)


@torch.inference_mode()
def evaluate(model, videos, tune):
    model.eval()
    scores, labels = [], []
    actual = sum(t for _, _, t in videos)
    for x, y, _ in videos:
        if x is not None:
            z = ((x - model.mean) / model.scale).clamp(-6, 6)
            scores.append(model(z, y[:, 0] > 0).sigmoid())
            labels.append(y)
    scores = torch.cat(scores)
    width, overlap = torch.cat(labels).double().unbind(1)
    if tune:
        order = scores.argsort(descending=True)
        f1 = 2 * overlap[order].cumsum(0) / (actual + width[order].cumsum(0))
        model.threshold.copy_(scores[order[f1.argmax()]])
    flagged = scores >= model.threshold
    found = overlap[flagged].sum().item()
    predicted = width[flagged].sum().item()
    return 2 * found / (actual + predicted) if actual + predicted else 1.


if __name__ == '__main__':
    torch.manual_seed(42)
    torch.set_num_threads(1)
    train, validation, held_out = prepare()
    values = torch.cat([x for x, _, _ in train if x is not None])
    model = Detector(values.shape[1])
    std, mean = torch.std_mean(values, dim=0)
    del values
    model.mean.copy_(mean)
    model.scale.copy_(std.clamp_min(1e-6))
    model.scale[1024:] /= 2
    x, labels = batches(train, model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015)
    epochs = 6
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    best = -1
    for epoch in range(epochs):
        loss = train_epoch(model, optimizer, x, labels)
        schedule.step()
        score = evaluate(model, validation, True)
        if score > best:
            best = score
            torch.save(model.state_dict(), 'detector.pt')
        print(f'Epoch {epoch + 1} loss={loss:.4f} validation F1={score:.4f} threshold={model.threshold:.3f}', flush=True)

    model.load_state_dict(torch.load('detector.pt', weights_only=True))
    print(f'Final held-out F1={evaluate(model, held_out, False):.4f}')
