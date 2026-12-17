import torch
from torch import nn
from torch.nn import functional as F

class TransformerEncoder(nn.Module):

    def __init__(self):
        super().__init__()
        self.attn_radius=9
        self.projection=nn.Linear(512,128)
        self.encoder_layer=nn.TransformerEncoderLayer(128,4,256,0.0073,batch_first=True)
        self.encoder=nn.TransformerEncoder(self.encoder_layer,4)
        self.rgr_head=nn.Linear(128,2)
        self.cls_head=nn.Linear(128,1)
    
    def forward(self,x):
        x=x.float()
        x=self.projection(x)
        positions = torch.arange(x.shape[0], device=x.device)
        attn_mask = (positions[:, None] - positions[None, :]).abs() > self.attn_radius
        x=self.encoder(x, mask=attn_mask)
        cls_out=self.cls_head(x)
        rgr_out=self.rgr_head(x)
        return cls_out,rgr_out


def total_duration(intervals, duration):
    total = covered_until = 0.0
    for start, end in sorted(intervals):
        end = min(end, duration)
        total += max(0.0, end - max(start, covered_until))
        covered_until = max(covered_until, end)
    return total


def f1(tp, fp, fn):
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 0.0


if __name__ == '__main__':
    from dataset import get_data

    model = TransformerEncoder()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    videos = get_data(include_duration=True)
    unfocused = sum(total_duration(segments.tolist(), duration) for _, segments, duration in videos)
    focused = sum(duration for _, _, duration in videos) - unfocused
    pos_weight = torch.tensor(focused / unfocused if focused and unfocused else 1.0)

    tp = fp = fn = 0.0
    for i, (x, segments, duration) in enumerate(videos):
        actual = segments.tolist()
        if len(x) == 0:
            fn += total_duration(actual, duration)
            continue

        frames = torch.arange(len(x))
        cls = torch.zeros(len(x))
        rgr = torch.zeros(len(x), 2)
        for start, end in segments:
            overlap = torch.minimum(frames + 1, end) - torch.maximum(frames, start)
            mask = overlap > cls
            cls[mask] = overlap[mask]
            center = frames[mask] + 0.5
            rgr[mask, 0] = center - start
            rgr[mask, 1] = end - center

        optimizer.zero_grad()
        cls_pred, rgr_pred = model(x)
        cls_loss = F.binary_cross_entropy_with_logits(cls_pred.squeeze(-1), cls, pos_weight=pos_weight)
        rgr_loss = cls_loss.new_zeros(())
        positive = cls > 0
        if positive.any():
            rgr_loss = F.smooth_l1_loss(rgr_pred[positive], rgr[positive])
        loss = cls_loss + rgr_loss
        loss.backward()
        optimizer.step()
        predicted = [[j, j + 1] for j in torch.where(cls_pred[:, 0] >= 0)[0].tolist()]
        predicted_time = total_duration(predicted, duration)
        actual_time = total_duration(actual, duration)
        union = total_duration(predicted + actual, duration)
        tp += predicted_time + actual_time - union
        fp += union - actual_time
        fn += union - predicted_time
        print(f'video {i}: loss={loss.item():.4f} cls={cls_loss.item():.4f} '
              f'rgr={rgr_loss.item():.4f} running F1={f1(tp, fp, fn):.4f}')

    torch.save(model.state_dict(), 'model.pt')
