"""Independent small-scale experiment on queryable multi-view geometry memory.

This is a controlled orthographic height-field proxy, not the Memor model.
"""
import argparse
import json
import math
import time

import torch
from torch import nn
from torch.nn import functional as F


def scene(batch, views, side, generator, device):
    """Sample unseen procedural fields and camera translations; observations are RGB."""
    axis = torch.linspace(-1, 1, side, device=device)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    grid = torch.stack((xx, yy), dim=-1).reshape(1, 1, -1, 2)
    def rand(*shape):
        return torch.rand(shape, generator=generator, device=device)
    camera = (rand(batch, views, 3) - 0.5) * 0.8
    world_xy = grid + camera[:, :, None, :2]
    x, y = world_xy.unbind(dim=-1)
    phase = rand(batch, 1, 1) * (2 * math.pi)
    freq = 1.2 + rand(batch, 1, 1) * 1.5
    elevation = 2 + 0.4 * torch.sin(freq * x + phase) * torch.cos(freq * y - phase)
    rgb = torch.stack((torch.sin(3*x+phase), torch.cos(3*y-phase),
                       torch.sin(4*elevation + 0.5*x)), dim=-1)
    local_xy = grid.expand(batch, views, -1, -1)
    local_xyz = torch.cat((local_xy, (elevation-camera[:, :, None, 2]).unsqueeze(-1)), -1)
    # z-translation cannot be inferred from orthographic RGB; camera is fixed on z.
    camera = torch.cat((camera[..., :2], torch.zeros_like(camera[..., 2:])), -1)
    local_xyz = torch.cat((local_xy, elevation.unsqueeze(-1)), -1)
    return torch.cat((rgb, local_xy), -1), local_xyz, camera


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.qnorm = nn.LayerNorm(width)
        self.mnorm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2*width),
                                nn.GELU(), nn.Linear(2*width, width))

    def forward(self, x, memory=None):
        q = self.qnorm(x)
        kv = q if memory is None else torch.cat((self.mnorm(memory), q), dim=1)
        x = x + self.attn(q, kv, kv, need_weights=False)[0]
        return x + self.ff(x)


class SpatialMemory(nn.Module):
    def __init__(self, width, heads, depth):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(5, width), nn.GELU(), nn.Linear(width, width))
        self.local = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.global_ = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.read = nn.ModuleList(Block(width, heads) for _ in range(2))
        self.point = nn.Linear(width, 3)
        self.pose = nn.Linear(width, 3)

    def consolidate(self, x, history=None):
        b, v, p, d = x.shape
        for local, glob in zip(self.local, self.global_):
            x = local(x.reshape(b*v, p, d)).reshape(b, v*p, d)
            x = glob(x, history).reshape(b, v, p, d)
        return x.flatten(1, 2)

    def forward(self, obs, chunk=None):
        query = self.stem(obs)
        chunk = query.shape[1] if chunk is None else chunk
        history = None
        for current in query.split(chunk, dim=1):
            out = self.consolidate(current, history)
            history = out if history is None else torch.cat((history, out), 1)
        b, v, p, d = query.shape
        q = query.reshape(b, v*p, d)
        for block in self.read:
            q = block(q, history)
        tokens = q.reshape(b, v, p, d)
        return self.point(tokens), self.pose(tokens.mean(2))

    def freeze_readout(self):
        for module in (self.stem, self.read, self.point, self.pose):
            module.requires_grad_(False)


def relative(t):
    return t[:, :, None, :] - t[:, None, :, :]


def objective(pred, points, cams):
    p, t = pred
    rel = relative(t)
    ref = relative(cams)
    # T_j^-1 T_i in the translation-only orthographic proxy.
    composed = p[:, :, None, :, :] + rel[:, :, :, None, :]
    target = points[:, :, None, :, :] + ref[:, :, :, None, :]
    return F.mse_loss(p, points) + F.mse_loss(rel, ref) + F.mse_loss(composed, target)


@torch.no_grad()
def evaluate(model, args, chunk):
    g = torch.Generator(device=args.device).manual_seed(args.seed + 10000)
    totals = []
    model.eval()
    for _ in range(args.eval_batches):
        obs, points, cams = scene(args.batch, args.views, args.side, g, args.device)
        pred, pos = model(obs, chunk)
        totals.append(torch.stack((objective((pred, pos), points, cams),
                                  (pred[..., 2]-points[..., 2]).abs().mean(),
                                  (relative(pos)-relative(cams)).square().mean().sqrt())))
    values = torch.stack(totals).mean(0).tolist()
    return dict(zip(("loss", "depth_mae", "relative_translation_rmse"), values))


def fit(model, args, generator, steps, rolling):
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    model.train()
    for step in range(steps):
        obs, points, cams = scene(args.batch, args.views, args.side, generator, args.device)
        chunk = args.chunk if rolling and step % 2 else None
        loss = objective(model(obs, chunk), points, cams)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % max(1, steps//4) == 0:
            print(json.dumps(dict(stage="readout_forcing" if rolling else "geometry",
                                  step=step, loss=loss.item())), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in dict(seed=123, steps=128, batch=6, views=4, side=8,
                              width=96, heads=4, depth=2, chunk=2, eval_batches=8).items():
        parser.add_argument("--"+name.replace("_", "-"), type=int, default=default)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        assert torch.cuda.is_available()
    model = SpatialMemory(args.width, args.heads, args.depth).to(device)
    generator = torch.Generator(device=device).manual_seed(args.seed+1)
    print(json.dumps(dict(config=vars(args), torch=torch.__version__,
                         device=torch.cuda.get_device_name(device) if device.type=="cuda" else "cpu",
                         parameters=sum(p.numel() for p in model.parameters()))), flush=True)
    start = time.monotonic()
    initial = evaluate(model, args, None)
    fit(model, args, generator, args.steps, False)
    offline = evaluate(model, args, None)
    streaming_before = evaluate(model, args, args.chunk)
    # Independent permutation check: unordered offline views are equivariant.
    obs, _, _ = scene(2, args.views, args.side, generator, device)
    model.eval()
    with torch.no_grad():
        p, t = model(obs)
        pp, tt = model(obs.flip(1))
        permutation_error = max((p-pp.flip(1)).abs().max().item(),
                                (t-tt.flip(1)).abs().max().item())
    model.freeze_readout()
    fit(model, args, generator, args.steps, True)
    offline_after = evaluate(model, args, None)
    streaming_after = evaluate(model, args, args.chunk)
    print(json.dumps(dict(initial=initial, offline=offline, streaming_before=streaming_before,
                         offline_after=offline_after, streaming_after=streaming_after,
                         permutation_max_abs=permutation_error,
                         elapsed_seconds=time.monotonic()-start)), flush=True)
    assert math.isfinite(streaming_after["loss"])
    assert offline["loss"] < initial["loss"], "geometry training failed to improve"
    assert permutation_error < 1e-4, "offline permutation equivariance failed"


if __name__ == "__main__":
    main()
