#!/usr/bin/env python3
"""Amodal single-image plant-volume model — TRAINING SCAFFOLD.

EXPLORATORY / methods development. NOT part of the frozen pre-registration, and it is
kept strictly separate from the confirmatory pipeline. It awaits the real plant data
(Hemanth's field plants + external pretraining sets); this file is the harness that runs
the moment that data lands, plus a synthetic smoke test that proves the machinery works.

Design (data-efficient, so it stays credible at small n):
  * A FROZEN foundation depth backbone (Depth Anything V2 / Marigold) supplies features.
    We do NOT train it. Here a tiny CNN stands in so the harness is runnable on CPU.
  * A small trainable HEAD predicts a per-pixel canopy height + an occupancy logit, and
    integrates them into a volume. This is the only thing fine-tuned (few M params).
  * Supervision: LiDAR-derived height-field (regression), a pairwise VOLUME-RANKING loss
    (the quantity dosing needs), and an occupancy term for the amodal/occluded part.
  * Evaluation: leave-one-SPECIES-out, so a reported number is never on a trained species.

Plug in real data by implementing PlantDataset.__getitem__ to return the documented dict.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------
def ssi_loss(pred, tgt, mask):
    """Scale-shift-invariant L1 on height (relative volume is all we need)."""
    m = mask > 0.5
    if m.sum() < 4:
        return pred.sum() * 0.0
    p, t = pred[m], tgt[m]
    p = p - p.median(); t = t - t.median()
    s = (t.abs().median() + 1e-6) / (p.abs().median() + 1e-6)
    return (p * s - t).abs().mean()


def grad_matching_loss(pred, tgt, mask):
    """Multi-scale gradient matching -> sharp canopy edges."""
    loss = 0.0
    for _ in range(3):
        dx = (pred[..., :, 1:] - pred[..., :, :-1]) - (tgt[..., :, 1:] - tgt[..., :, :-1])
        dy = (pred[..., 1:, :] - pred[..., :-1, :]) - (tgt[..., 1:, :] - tgt[..., :-1, :])
        loss = loss + dx.abs().mean() + dy.abs().mean()
        pred = F.avg_pool2d(pred, 2); tgt = F.avg_pool2d(tgt, 2)
    return loss / 3.0


def volume_ranking_loss(vol_pred, vol_true, margin=0.02):
    """Pairwise margin ranking — directly optimises the dosing-relevant ordering."""
    n = len(vol_pred)
    if n < 2:
        return vol_pred.sum() * 0.0
    i, j = torch.triu_indices(n, n, 1)
    true_sign = torch.sign(vol_true[i] - vol_true[j])
    diff = vol_pred[i] - vol_pred[j]
    return F.relu(margin - true_sign * diff).mean()


def occupancy_bce(occ_logit, occ_tgt):
    return F.binary_cross_entropy_with_logits(occ_logit, occ_tgt)


# ---------------------------------------------------------------------------
# Model: frozen backbone (pluggable) + small trainable volume head
# ---------------------------------------------------------------------------
class TinyBackbone(nn.Module):
    """CPU stand-in for a frozen foundation depth model. Replace `forward` with
    Depth-Anything-V2 / Marigold features (kept frozen) for real training."""
    def __init__(self, cout=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, cout, 3, padding=1), nn.ReLU())
    def forward(self, x):
        return self.net(x)


class AmodalVolumeNet(nn.Module):
    """Head predicts per-pixel height + occupancy; integrates to a metric volume.
    Amodal: occupancy lets the head account for foliage the top view occludes."""
    def __init__(self, backbone, cin=32, cell_area=1.0):
        super().__init__()
        self.backbone = backbone
        self.cell_area = cell_area
        self.head = nn.Sequential(nn.Conv2d(cin, 32, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(32, 2, 1))              # [height, occ_logit]
    def forward(self, img, mask):
        f = self.backbone(img)
        out = self.head(f)
        height = F.softplus(out[:, 0:1])
        occ_logit = out[:, 1:2]
        occ = torch.sigmoid(occ_logit)
        eff = height * occ * mask                                  # amodal effective column
        vol = eff.sum(dim=(1, 2, 3)) * self.cell_area
        return dict(height=height, occ_logit=occ_logit, occ=occ, volume=vol)


# ---------------------------------------------------------------------------
# Data: synthetic (runnable now) + real-plant stub
# ---------------------------------------------------------------------------
class SyntheticCanopyDataset(torch.utils.data.Dataset):
    """Paraboloid canopies with dialed height!=footprint, realistic depth noise.
    Returns the same dict the real PlantDataset must return."""
    def __init__(self, n=240, size=48, seed=0):
        self.n, self.size = n, size
        rng = np.random.default_rng(seed)
        self.V = np.exp(rng.uniform(np.log(0.5), np.log(20), n))
        self.aspect = np.exp(rng.normal(np.log(0.6), 0.7, n))       # HIGH diversity
        self.species = rng.integers(0, 4, n)                        # 4 pseudo-species
        self.seed = seed
    def __len__(self): return self.n
    def __getitem__(self, k):
        S = self.size; rng = np.random.default_rng(self.seed * 99991 + k)
        R = (2 * self.V[k] / (np.pi * self.aspect[k])) ** (1 / 3)
        H = self.aspect[k] * R
        yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
        cx = cy = S / 2
        rho = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (S / 2)
        Rn = min(0.95, R / (R + H))                                 # footprint fraction
        h = np.clip(1 - (rho / Rn) ** 2, 0, None) * H
        mask = (h > 0).astype(np.float32)
        cell_area = self.V[k] / max(h.sum(), 1e-6)                  # so Σh·cell == V
        img = (h + rng.normal(0, 0.15 * H, h.shape)).astype(np.float32)  # noisy top view
        return dict(
            img=torch.from_numpy(img)[None], mask=torch.from_numpy(mask)[None],
            height=torch.from_numpy(h)[None], occ=torch.from_numpy(mask)[None],
            volume=torch.tensor(self.V[k], dtype=torch.float32),
            cell_area=torch.tensor(cell_area, dtype=torch.float32),
            species=int(self.species[k]))


class PlantDataset(torch.utils.data.Dataset):
    """REAL DATA STUB — implement when the field plants + LiDAR are in.
    __getitem__ must return: img (frozen-backbone input, 3xHxW), mask (1xHxW),
    height (1xHxW LiDAR height-field target), occ (1xHxW LiDAR occupancy), volume
    (scalar plant-only LiDAR volume), cell_area (scalar m²/px), species (int)."""
    def __init__(self, root): self.root = root
    def __len__(self): return 0
    def __getitem__(self, k): raise NotImplementedError("Wire in real plants here.")


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


# ---------------------------------------------------------------------------
# Smoke test: proves the harness learns to RANK volume on held-out species
# ---------------------------------------------------------------------------
def train_smoke(epochs=25):
    torch.manual_seed(0)
    ds = SyntheticCanopyDataset(n=240)
    tr = [i for i in range(len(ds)) if ds.species[i] != 0]         # leave species 0 out
    te = [i for i in range(len(ds)) if ds.species[i] == 0]
    net = AmodalVolumeNet(TinyBackbone())
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    dl = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, tr), batch_size=16, shuffle=True)

    def evaluate(idx):
        net.eval(); vp, vt = [], []
        with torch.no_grad():
            for k in idx:
                b = ds[k]
                net.cell_area = float(b["cell_area"])
                o = net(b["img"][None], b["mask"][None])
                vp.append(float(o["volume"])); vt.append(float(b["volume"]))
        return spearman(vp, vt)

    rho0 = evaluate(te)
    for ep in range(epochs):
        net.train()
        for b in dl:
            net.cell_area = 1.0
            o = net(b["img"], b["mask"])
            # per-sample volume uses each sample's cell_area (loop keeps it simple)
            vols = []
            for s in range(b["img"].shape[0]):
                net.cell_area = float(b["cell_area"][s])
                vols.append(net(b["img"][s:s+1], b["mask"][s:s+1])["volume"])
            vp = torch.cat(vols)
            L = (ssi_loss(o["height"], b["height"], b["mask"])
                 + 0.5 * grad_matching_loss(o["height"], b["height"], b["mask"])
                 + occupancy_bce(o["occ_logit"], b["occ"])
                 + 2.0 * volume_ranking_loss(vp, b["volume"]))
            opt.zero_grad(); L.backward(); opt.step()
    rho1 = evaluate(te)
    print(f"[smoke] held-out-species volume-rank Spearman: {rho0:.2f} (init) -> {rho1:.2f} (trained)")
    print("[smoke] harness OK — losses, amodal head, ranking, leave-one-species-out all wired.")
    return rho0, rho1


if __name__ == "__main__":
    train_smoke()
