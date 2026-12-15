import json
import torch
import numpy as np

def get_data():
    embeddings=np.load('embeddings.npz')
    with open('train.json') as f:
        f=json.load(f)

    videos=[] 

    for entry in f:
        segments=[]
        video_length=np.array(embeddings[entry['id']])
        if entry['segments']:
            for segment in entry['segments']:
                segments.append(segment)
            videos.append((torch.tensor(video_length),torch.tensor(segments)))
        else:
            videos.append((torch.tensor(video_length),None))
    return videos

