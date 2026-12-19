"""Network and float32 reference steps for the two-stream reconstruction."""

import torch
from torch import nn
from torch.nn import functional as F


def box(x, size):
    return F.avg_pool2d(x, size, stride=1, padding=size // 2, count_include_pad=False)


class Layer(nn.Sequential):
    def __init__(self, c, d, stride=1):
        super().__init__(nn.Conv2d(c, d, 3, padding=1, stride=stride), nn.SiLU())


def feature(data):
    a, b, g, an, bn, aw, gw, meta = data.split(3, dim=1)
    inv_w1, inv_w2, sdev = meta.chunk(3, 1)
    m = (a + b) * 0.5
    avg = box(m, 3)
    scale = m.mean(1, keepdim=True)
    floor = 0.025 * avg + 0.003 * scale + 1.0e-10

    def diff(x, y):
        return (x - y) / (x + y + floor)

    return torch.cat(
        [
            diff(a, b),
            diff(a, an),
            diff(b, bn),
            diff(g, gw),
            diff(an, aw),
            diff(an, bn),
            diff(b, g),
            diff(aw, gw),
            diff(m, avg),
            diff(m, scale),
            diff(an, avg),
            diff(gw, avg),
            inv_w1,
            inv_w2,
            sdev / (scale + sdev + 1.0e-9),
            scale / (scale + 0.1),
        ],
        1,
    )


def resolve(data, y):
    a, b, g, an, bn, aw, gw, meta = data.split(3, dim=1)
    base = (a + b) * 0.5
    u = (a - b) * 0.5
    sig = box(u.abs(), 5)
    # Compare at two radii and adjust the amount of detail independently.
    x0, x1, x2, x3, x4, x5, x6, x7 = y[:, :8].softmax(1).split(1, dim=1)
    v = (
        aw * x0
        + an * x1
        + (aw + g - gw) * x2
        + (an + b - bn) * x3
        + base * x4
        + a * x5
        + b * x6
        + ((an + bn) * 0.5) * x7
    )
    k0, k1, k2 = y[:, 8:17].tanh().chunk(3, 1)
    p = v + u * k0 + sig * k1 + (an - aw) * k2
    radius = u.abs() + 2 * sig
    return torch.minimum(torch.maximum(p, base - radius), base + radius).clamp_min(0)


def combine(skip, low):
    return torch.cat([skip, F.interpolate(low, size=skip.shape[2:], mode="nearest")], 1)


class Model(nn.Module):
    """Two network sizes share an output basis. Live pads logits to a multiple of 8."""

    def __init__(self, profile="quality"):
        super().__init__()
        if profile not in ("quality", "live"):
            raise ValueError("Use 'quality' or 'live'")
        quick = profile == "live"
        d = 16 if quick else 32
        e = d * (3 if quick else 2)
        self.first = nn.Sequential(Layer(40, d), Layer(d, d))
        self.mid = nn.Sequential(Layer(d, 2 * d, 2), Layer(d * 2, d * 2))
        self.small = nn.Sequential(Layer(d * 2, e, 2), Layer(e, e), Layer(e, e))
        self.second = nn.Sequential(Layer(2 * d + e, d * 2), Layer(d * 2, d))
        self.last = nn.Sequential(
            Layer(d * 2, d),
            Layer(d, d),
            nn.Conv2d(d, 24 if quick else 17, 3, padding=1),
        )

    def network(self, f, up=combine):
        x = self.first(f)
        y = self.mid(x)
        z = self.small(y)
        y = self.second(up(y, z))
        return self.last(up(x, y))

    def forward(self, data):
        return resolve(data, self.network(feature(data)).float())
