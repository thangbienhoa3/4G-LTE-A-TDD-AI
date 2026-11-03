# Section 3: convolution comparison validation

Checked on 01/11/2026. This note records the argument check, not a latency or
accuracy experiment. The report's existing journal bibliography is unchanged.

The requested claim is valid for parameter/MAC reduction under stated shape
and kernel assumptions, not universal superiority over Conv2D. Depthwise and
pointwise are themselves Conv2D specializations. The baseline is a dense,
ungrouped spatial convolution; the alternative is one depthwise filter per
input channel followed by a pointwise layer.

Primary sources consulted:

- [MobileNets, section 3.1](https://arxiv.org/html/1704.04861v1#S3.SS1):
  independently checked the filter/channel decomposition and cost formulas.
  This preprint was used for validation, not added to the journal bibliography.
- [Dive into Deep Learning, Convolutions for Images](https://en.d2l.ai/chapter_convolutional-neural-networks/conv-layer.html):
  checked cross-correlation terminology and the edge-detection interpretation.

Independent numerical check with the installed PyTorch 2.12.1+cpu:

```python
import torch
from torch import nn

x = torch.zeros(1, 32, 8, 8)
standard = nn.Conv2d(32, 64, 3, padding=1, bias=False)
separable = nn.Sequential(
    nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=False),
    nn.Conv2d(32, 64, 1, bias=False),
)
assert standard(x).shape == separable(x).shape == (1, 64, 8, 8)
p_standard = sum(p.numel() for p in standard.parameters())
p_separable = sum(p.numel() for p in separable.parameters())
assert (p_standard, p_separable) == (18432, 2336)
assert abs(p_separable / p_standard - (1 / 64 + 1 / 9)) < 1e-12
```

Executed successfully. With bias excluded and stride 1, each weight participates
in one nominal MAC per output spatial location. Remaining cost is
12.6736111%, reduction is 87.3263889%, and the cost ratio standard/separable is
7.89041096. Multiplying both counts by output height and width preserves that
ratio. No accuracy, latency, or energy improvement was measured or claimed.

The representation caveat follows directly by expanding two linear layers:
`W[o,c,a,b] = P[o,c] * D[c,a,b]`. With one depthwise filter per input channel,
this restricts the spatial filters available across output channels. It is not
an exact factorization of every dense convolution. The 1D cost ratio instead
contains `1/q`, because its kernel has q rather than q squared elements.
