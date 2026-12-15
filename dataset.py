import json
import torch
import numpy as np

def get_data(include_duration=False):
    embeddings=np.load('embeddings.npz')
    with open('train.json') as f:
        f=json.load(f)

    videos=[]

    for entry in f:
        video_embeddings = torch.as_tensor(
            np.asarray(embeddings[entry['id']])
        ).reshape(-1, 512)
        segments = torch.as_tensor(entry['segments'], dtype=torch.float32).reshape(-1, 2)
        video = (video_embeddings, segments)
        videos.append((*video, entry['duration']) if include_duration else video)
    return videos
