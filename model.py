import torch
import torch.nn.functional as F
from torch import nn

from dataset import get_data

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
        self.attn_mask=abs(torch.arange(x.shape[0]).unsqueeze(1)-torch.arange(x.shape[0]).unsqueeze(0))>self.attn_radius
        x=self.encoder(x, mask=self.attn_mask)
        cls_out=self.cls_head(x)
        rgr_out=self.rgr_head(x)
        return cls_out,rgr_out

    def train

def new_dataset():
    dataset=[]
    videos=get_data()

    for i in range(len(videos)):
        count=0
        cls_tensor=torch.zeros(videos[i][0].shape[0],1)
        rgr_tensor=torch.zeros(videos[i][0].shape[0],2)
        try:
            for segment in videos[i][1]:
                count+=1
                cls_tensor[i,0]=max(0,min(i+1,videos[i][1].tolist()[1])-max(i,videos[i][1].tolist()[0]))
                rgr_tensor[i,0]=i-segment[0]
                rgr_tensor[i,1]=segment[1]-i
        except (IndexError,TypeError):
            pass
        dataset.append((videos[i][0],cls_tensor,rgr_tensor,torch.zeros(count,2)))
    return dataset
    
