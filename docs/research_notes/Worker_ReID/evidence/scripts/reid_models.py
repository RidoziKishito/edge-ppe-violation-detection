"""Evaluation-only ReID backbones (OSNet-AIN x1.0, ResNet50) for the CMOT study.

OSNet-AIN follows Zhou et al. (TPAMI 2021, torchreid). Not part of the repo.
"""
import cv2
import numpy as np
import torch
import torchvision
from torch import nn
import torch.nn.functional as F

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class ConvLayer(nn.Module):
    def __init__(self, cin, cout, k, stride=1, padding=0, IN=False):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride=stride, padding=padding, bias=False)
        self.bn = nn.InstanceNorm2d(cout, affine=True) if IN else nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class Conv1x1(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 1, bias=False); self.bn = nn.BatchNorm2d(cout); self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class Conv1x1Linear(nn.Module):
    def __init__(self, cin, cout, bn=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 1, bias=False); self.bn = nn.BatchNorm2d(cout) if bn else None

    def forward(self, x):
        x = self.conv(x)
        return self.bn(x) if self.bn is not None else x


class LightConv3x3(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 1, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False, groups=cout)
        self.bn = nn.BatchNorm2d(cout); self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv2(self.conv1(x))))


class LightConvStream(nn.Module):
    def __init__(self, cin, cout, depth):
        super().__init__()
        self.layers = nn.Sequential(*([LightConv3x3(cin, cout)] + [LightConv3x3(cout, cout) for _ in range(depth - 1)]))

    def forward(self, x):
        return self.layers(x)


class ChannelGate(nn.Module):
    def __init__(self, c, reduction=16):
        super().__init__()
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(c, c // reduction, 1, bias=True); self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(c // reduction, c, 1, bias=True); self.gate_activation = nn.Sigmoid()

    def forward(self, x):
        return x * self.gate_activation(self.fc2(self.relu(self.fc1(self.global_avgpool(x)))))


class _AINBase(nn.Module):
    def __init__(self, cin, cout, T=4, inner_in=False):
        super().__init__()
        mid = cout // 4
        self.conv1 = Conv1x1(cin, mid)
        self.conv2 = nn.ModuleList(LightConvStream(mid, mid, t) for t in range(1, T + 1))
        self.gate = ChannelGate(mid)
        self.conv3 = Conv1x1Linear(mid, cout, bn=not inner_in)
        self.downsample = Conv1x1Linear(cin, cout) if cin != cout else None
        self.IN = nn.InstanceNorm2d(cout, affine=True) if inner_in else None

    def forward(self, x):
        identity = x
        x1 = self.conv1(x)
        x2 = 0
        for stream in self.conv2:
            x2 = x2 + self.gate(stream(x1))
        x3 = self.conv3(x2)
        if self.IN is not None:
            x3 = self.IN(x3)
        if self.downsample is not None:
            identity = self.downsample(identity)
        return F.relu(x3 + identity)


class OSBlockAIN(_AINBase):
    def __init__(self, cin, cout):
        super().__init__(cin, cout, inner_in=False)


class OSBlockINin(_AINBase):
    def __init__(self, cin, cout):
        super().__init__(cin, cout, inner_in=True)


class OSNetAIN(nn.Module):
    def __init__(self, channels=(64, 256, 384, 512), feature_dim=512):
        super().__init__()
        c = channels
        self.conv1 = ConvLayer(3, c[0], 7, stride=2, padding=3, IN=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.conv2 = nn.Sequential(OSBlockINin(c[0], c[1]), OSBlockINin(c[1], c[1]))
        self.pool2 = nn.Sequential(Conv1x1(c[1], c[1]), nn.AvgPool2d(2, stride=2))
        self.conv3 = nn.Sequential(OSBlockAIN(c[1], c[2]), OSBlockINin(c[2], c[2]))
        self.pool3 = nn.Sequential(Conv1x1(c[2], c[2]), nn.AvgPool2d(2, stride=2))
        self.conv4 = nn.Sequential(OSBlockINin(c[2], c[3]), OSBlockAIN(c[3], c[3]))
        self.conv5 = Conv1x1(c[3], c[3])
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Linear(c[3], feature_dim), nn.BatchNorm1d(feature_dim), nn.ReLU(inplace=True))

    def forward(self, x):
        x = self.maxpool(self.conv1(x))
        x = self.pool2(self.conv2(x)); x = self.pool3(self.conv3(x))
        x = self.conv5(self.conv4(x))
        return self.fc(self.global_avgpool(x).flatten(1))


class ResNet50ReID(nn.Module):
    """torchreid resnet50: torchvision trunk + global average pool (2048-d)."""

    def __init__(self):
        super().__init__()
        r = torchvision.models.resnet50(weights=None)
        self.conv1, self.bn1, self.relu, self.maxpool = r.conv1, r.bn1, r.relu, r.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = r.layer1, r.layer2, r.layer3, r.layer4

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return F.adaptive_avg_pool2d(x, 1).flatten(1)


def load_state(model, path):
    import numpy
    safe = [(numpy._core.multiarray.scalar, "numpy.core.multiarray.scalar"), numpy.dtype]
    safe += [getattr(numpy.dtypes, n) for n in dir(numpy.dtypes) if n.endswith("DType")]
    with torch.serialization.safe_globals(safe):
        ckpt = torch.load(path, map_location="cpu", weights_only=True, encoding="latin1")
    state = ckpt.get("state_dict", ckpt)
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    state = {k: v for k, v in state.items() if not k.startswith("classifier.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"state mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    return model.eval()


class TorchEmbedder:
    default_threshold = 0.75

    def __init__(self, model, name, device="cuda"):
        self.model = model.to(device); self.device = device; self.name = name

    @torch.no_grad()
    def __call__(self, frame, boxes):
        out, batch, idx = [None] * len(boxes), [], []
        h, w = frame.shape[:2]
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            c = cv2.cvtColor(cv2.resize(frame[y1:y2, x1:x2], (128, 256)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            batch.append(((c - MEAN) / STD).transpose(2, 0, 1)); idx.append(i)
        if batch:
            f = self.model(torch.from_numpy(np.stack(batch)).to(self.device)).float()
            f = F.normalize(f, dim=1).cpu().numpy()
            for i, v in zip(idx, f):
                out[i] = v
        return out


def build(name):
    if name == "osnet_ain_x1_0":
        return TorchEmbedder(load_state(OSNetAIN(), "dl_weights/osnet_ain_x1_0_msmt17.pt"), name)
    if name == "resnet50":
        return TorchEmbedder(load_state(ResNet50ReID(), "dl_weights/resnet50_msmt17.pt"), name)
    raise KeyError(name)
