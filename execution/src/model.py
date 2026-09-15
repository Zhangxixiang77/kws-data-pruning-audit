"""Small-footprint KWS CNN with BC-ResNet-style blocks.

Block design follows BC-ResNet (Kim et al., Interspeech 2021): a 2D conv over
(time, frequency) followed by averaging over the frequency axis and a 1D
temporal conv, broadcast-added to the residual. Channel widths here follow the
BC-ResNet-1 spirit (small); this is a baseline, not a faithful re-implementation
of any specific table row of the paper.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BCResBlock(nn.Module):
    """2D freq conv -> freq-average -> 1D temporal conv -> broadcast add."""

    def __init__(self, cin, cout, stride=(1, 1)):
        super().__init__()
        self.conv2d = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn2d = nn.BatchNorm2d(cout)
        self.conv1d = nn.Conv1d(cout, cout, 3, padding=1, bias=False)
        self.bn1d = nn.BatchNorm1d(cout)
        self.short = None
        if cin != cout or stride != (1, 1):
            self.short = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
                nn.BatchNorm2d(cout))

    def forward(self, x):
        idt = x if self.short is None else self.short(x)
        y = F.relu(self.bn2d(self.conv2d(x)))
        y = y.mean(dim=3)                     # average over frequency
        y = self.bn1d(self.conv1d(y))         # temporal conv
        y = y.unsqueeze(3)                    # broadcast over frequency
        return F.relu(y + idt)


class BCKWSNet(nn.Module):
    def __init__(self, n_classes=12, widths=(16, 24, 32, 40)):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, widths[0], 5, stride=(2, 2), padding=2, bias=False),
            nn.BatchNorm2d(widths[0]), nn.ReLU())
        blocks, cin = [], widths[0]
        for i, w in enumerate(widths):
            stride = (1, 1) if i == 0 else (2, 1)  # downsample time, keep freq
            blocks.append(BCResBlock(cin, w, stride=stride))
            cin = w
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.Conv2d(cin, cin, 5, groups=cin, bias=False),  # depthwise
            nn.BatchNorm2d(cin), nn.ReLU())
        self.fc = nn.Linear(cin, n_classes)

    def forward(self, x):
        # dataset returns (n_mels, n_frames); BC-ResNet conv layout is (time, freq)
        x = x.unsqueeze(1).transpose(2, 3)    # (B, 1, T, F)
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        x = x.mean(dim=(2, 3))                # global average pooling
        return self.fc(x)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
