"""Real local PyTorch models. No random-weight fallback for pretrained experiments."""
from pathlib import Path
from time import perf_counter
import copy

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18

from .data import ROOT, read_rgb, read_mask
from .engine import Inspector, validate_rgb

WEIGHTS = ROOT / 'models/resnet18-f37072fd.pth'


def device_name(requested='auto'):
    if requested == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    if requested.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; verify PyTorch wheel and driver')
    return requested


def synchronize(device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize()


def tensor(images, size=128):
    x = np.stack([cv2.resize(validate_rgb(im), (size,size)) for im in images])
    x = torch.from_numpy(x).permute(0,3,1,2).float()/255
    mean = torch.tensor([.485,.456,.406])[None,:,None,None]
    std = torch.tensor([.229,.224,.225])[None,:,None,None]
    return (x-mean)/std


def backbone(device='auto'):
    if not WEIGHTS.exists():
        raise FileNotFoundError('Pretrained weights missing: run scripts/prepare_models.py')
    net = resnet18(weights=None)
    net.load_state_dict(torch.load(WEIGHTS, map_location='cpu', weights_only=True))
    net.fc = nn.Identity()
    return net.to(device_name(device)).eval()


@torch.inference_mode()
def embeddings(net, images, batch=8):
    device = next(net.parameters()).device
    out = []
    for x in tensor(images).split(batch):
        out.append(net(x.to(device)).cpu().numpy())
    return np.concatenate(out)


class TransferInspector(Inspector):
    name = 'ResNet18 transfer'
    score_kind = 'softmax defect score (not calibrated probability)'

    def __init__(self, device='auto'):
        self.device = device_name(device)
        self.net = backbone(self.device)

    def fit(self, images, labels, valid_images, valid_labels, steps=150):
        torch.manual_seed(42)
        # The ImageNet backbone stays frozen; only a new two-class head is trained.
        x = torch.tensor(embeddings(self.net, images), device=self.device)
        v = torch.tensor(embeddings(self.net, valid_images), device=self.device)
        y = torch.tensor(labels, dtype=torch.long, device=self.device)
        vy = torch.tensor(valid_labels, dtype=torch.long, device=self.device)
        self.head = nn.Linear(512,2).to(self.device)
        optimizer = torch.optim.AdamW(self.head.parameters(), lr=.005, weight_decay=.01)
        weights = torch.bincount(y, minlength=2).float().reciprocal()
        loss_fn = nn.CrossEntropyLoss(weight=weights/weights.mean())
        best, state, history = float('inf'), None, []
        for step in range(steps):
            self.head.train()
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(self.head(x), y)
            loss.backward(); optimizer.step()
            self.head.eval()
            with torch.no_grad():
                val_loss = float(loss_fn(self.head(v),vy))
            if val_loss < best:
                best, state = val_loss, copy.deepcopy(self.head.state_dict())
            if step % 10 == 0 or step == steps-1:
                history.append(dict(step=step, train_loss=float(loss.detach()), val_loss=val_loss))
        self.head.load_state_dict(state)
        self.head.eval()
        return history

    @torch.inference_mode()
    def score_map(self, image):
        x = tensor([image]).to(self.device)
        synchronize(self.device)
        score = float(self.head(self.net(x)).softmax(1)[0,1].cpu())
        return score, None

    def save(self, path):
        torch.save({'head':self.head.cpu().state_dict(), 'threshold':self.threshold,
                    'pretrained':'ResNet18 IMAGENET1K_V1', 'input_size':128}, path)
        self.head.to(self.device)

    @classmethod
    def load(cls, path, device='auto'):
        obj = cls(device)
        saved = torch.load(path, map_location=obj.device, weights_only=True)
        obj.head = nn.Linear(512,2).to(obj.device)
        obj.head.load_state_dict(saved['head']); obj.head.eval()
        obj.threshold = saved['threshold']
        return obj


class TinyUNet(nn.Module):
    def __init__(self):
        super().__init__()
        def block(a,b):
            return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.ReLU(),nn.Conv2d(b,b,3,padding=1),nn.ReLU())
        self.enc = block(3,8)
        self.mid = block(8,16)
        self.dec = block(24,8)
        self.out = nn.Conv2d(8,1,1)

    def forward(self,x):
        skip = self.enc(x)
        z = self.mid(nn.functional.max_pool2d(skip,2))
        z = nn.functional.interpolate(z,size=skip.shape[-2:],mode='bilinear',align_corners=False)
        return self.out(self.dec(torch.cat([skip,z],1)))


def segmentation_train(table, epochs=12, device='auto'):
    torch.manual_seed(42)
    device = device_name(device)
    train = table[table.split=='train']
    valid = table[table.split=='val']
    def arrays(rows):
        x = tensor([read_rgb(r.file) for r in rows.itertuples()],128)
        y = torch.tensor(np.stack([read_mask(r,128) for r in rows.to_dict('records')]))[:,None].float()
        return x,y
    x,y = arrays(train); vx,vy = arrays(valid)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x,y),batch_size=8,shuffle=True,
                                         generator=torch.Generator().manual_seed(42))
    model = TinyUNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=.001)
    weight=min(200.,float((y.numel()-y.sum())/y.sum().clamp_min(1)))
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight,device=device))
    def criterion(logits,target):
        probability=logits.sigmoid()
        dice=1-(2*(probability*target).sum((1,2,3))+1)/(probability.sum((1,2,3))+target.sum((1,2,3))+1)
        return bce(logits,target)+dice.mean()
    history=[]; best=float('inf'); state=None
    for epoch in range(epochs):
        model.train(); losses=[]
        for a,b in loader:
            optimizer.zero_grad(set_to_none=True)
            loss=criterion(model(a.to(device)),b.to(device));loss.backward();optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.inference_mode():
            val=float(criterion(model(vx.to(device)),vy.to(device)))
        if val<best:
            best,state=val,copy.deepcopy(model.state_dict())
        history.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses)),val_loss=val))
    model.load_state_dict(state);model.eval()
    return model,history


@torch.inference_mode()
def segmentation_predict(model,image):
    device=next(model.parameters()).device
    result=model(tensor([image],128).to(device)).sigmoid()[0,0].cpu().numpy()
    return cv2.resize(result,image.shape[1::-1])


def overlap(truth,prediction):
    a,b=np.asarray(truth)>0,np.asarray(prediction)>0
    intersection=int((a&b).sum());union=int((a|b).sum())
    return dict(IoU=intersection/union if union else 1.,Dice=2*intersection/(a.sum()+b.sum()) if a.sum()+b.sum() else 1.)


class DinoFeatures:
    """Local Hugging Face snapshot. Explicitly fails if cache/weights are missing."""
    def __init__(self,device='auto'):
        from transformers import AutoImageProcessor, AutoModel
        path=ROOT/'models/hf_cache/dinov2-small'
        self.processor=AutoImageProcessor.from_pretrained(path,local_files_only=True)
        self.device=device_name(device)
        self.model=AutoModel.from_pretrained(path,local_files_only=True).to(self.device).eval()

    @torch.inference_mode()
    def extract(self,images):
        inputs=self.processor(images=images,return_tensors='pt').to(self.device)
        # GPU convolutions default to TF32, which differs from the stored CPU features by ~1e-2; FP32 keeps it within ~2e-5.
        with torch.backends.cudnn.flags(enabled=True,allow_tf32=False):
            outputs=self.model(**inputs)
        return outputs.last_hidden_state[:,0].cpu().numpy()
