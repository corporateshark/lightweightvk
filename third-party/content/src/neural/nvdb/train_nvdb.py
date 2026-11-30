# LightweightVK
#
# Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Trains the neural clouds of `ARM_004_NeuralClouds` on `content/nvdb_train/*.npz`.

Per cloud a latent grid (one node per leaf corner), shared by all clouds a tiling detail texture (sampled at `--periods` through
fixed rotations, shifted by the latents) and an MLP to the density, faded out at leaf faces with no neighbour. Loss: MSE of
4^3 averages, sliced Wasserstein of random 3D filter responses, a small plain MSE, and MSE of 2^lod averages decoded directly.
`--init` continues a checkpoint. Needs PyTorch with CUDA."""
import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

TRAIN = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'nvdb_train'))
LEAF = 8
dev = 'cuda'


class Cloud:
    def __init__(self, index):
        self.name = f'cloud_{index + 1:02d}'
        data = np.load(os.path.join(TRAIN, self.name + '.npz'))
        coords = data['coords']
        self.dimsLeaves = data['dimsLeaves']
        self.dims = self.dimsLeaves * LEAF
        dense = np.zeros(tuple(self.dims), np.float32)
        for (x, y, z), values in zip(coords, data['values']):
            dense[x * 8:x * 8 + 8, y * 8:y * 8 + 8, z * 8:z * 8 + 8] = values
        self.vol = torch.from_numpy(dense).to(dev)
        self.leaves = torch.from_numpy(coords).to(dev)
        self.numLeaves = len(coords)
        r = torch.arange(LEAF, device=dev)
        offsets = torch.stack(torch.meshgrid(r, r, r, indexing='ij'), -1).reshape(-1, 3)
        self.voxels = (self.leaves[:, None, :] * LEAF + offsets[None]).reshape(-1, 3)
        self.target = self.vol[self.voxels[:, 0], self.voxels[:, 1], self.voxels[:, 2]]
        self.mask = torch.zeros(tuple(self.dims), dtype=torch.bool, device=dev)
        self.mask[self.voxels[:, 0], self.voxels[:, 1], self.voxels[:, 2]] = True
        self.pooled = {lod: F.avg_pool3d(self.vol[None, None], 2 ** lod)[0, 0] for lod in (1, 2, 3)}
        self.occupancy = torch.zeros(tuple(int(v) + 2 for v in self.dimsLeaves), device=dev)
        self.occupancy[self.leaves[:, 0] + 1, self.leaves[:, 1] + 1, self.leaves[:, 2] + 1] = 1.0
        self.grid = [int(v) + 1 for v in self.dimsLeaves]


def sampleGrid(grid, coords):
    """Trilinear samples of a [C, X, Y, Z] grid, coordinates in [-1, 1]."""
    return F.grid_sample(grid[None], coords.flip(-1)[None, :, None, None, :], mode='bilinear', align_corners=True)[0, :, :, 0, 0].T


def pyramid(texture):
    levels = [texture]
    while levels[-1].shape[-1] > 1:
        levels.append(F.avg_pool3d(levels[-1][None], 2)[0])
    return levels


def sampleLevel(texture, position):
    """Samples a tiling texture, texel i centred on i."""
    size = texture.shape[-1]
    padded = F.pad(texture[None], (0, 1, 0, 1, 0, 1), mode='circular')[0]
    return sampleGrid(padded, torch.remainder(position, size) / size * 2 - 1)


def sampleDetail(levels, position, lod):
    """`textureLod()` of the detail texture."""
    lod = min(max(lod, 0.0), len(levels) - 1.0)
    level = int(math.floor(lod))
    fraction = lod - level
    a = sampleLevel(levels[level], (position + 0.5) / 2 ** level - 0.5)
    if fraction < 1e-6:
        return a
    return a + (sampleLevel(levels[level + 1], (position + 0.5) / 2 ** (level + 1) - 0.5) - a) * fraction


class Model:
    def __init__(self, args, clouds):
        torch.manual_seed(0)
        self.args = args
        self.clouds = clouds
        self.periods = [float(v) for v in args.periods.split(',')]
        self.latents = [torch.nn.Parameter(torch.randn(args.channels, *c.grid, device=dev) * 0.1) for c in clouds]
        self.detail = torch.nn.Parameter(torch.randn(args.detail_channels, *[args.detail_size] * 3, device=dev) * 0.5)
        self.rotations = [torch.linalg.qr(torch.randn(3, 3, device=dev))[0] for _ in self.periods]
        numInputs = args.channels + len(self.periods) * args.detail_channels
        self.mlp = torch.nn.Sequential(torch.nn.Linear(numInputs, args.hidden), torch.nn.ReLU(),
                                       torch.nn.Linear(args.hidden, args.hidden), torch.nn.ReLU(),
                                       torch.nn.Linear(args.hidden, 1)).to(dev)

    def load(self, path):
        checkpoint = torch.load(path, map_location=dev)
        with torch.no_grad():
            for latent, saved in zip(self.latents, checkpoint['latents']):
                latent.copy_(saved)
            self.detail.copy_(checkpoint['detail'])
        self.mlp.load_state_dict(checkpoint['mlp'])
        self.rotations = [r.to(dev) for r in checkpoint['rotations']]

    def save(self, path):
        torch.save({'args': vars(self.args), 'latents': [l.detach().cpu() for l in self.latents], 'detail': self.detail.detach().cpu(),
                    'mlp': self.mlp.state_dict(), 'rotations': [r.cpu() for r in self.rotations], 'periods': self.periods}, path)

    def decode(self, k, p, levels, lod=0):
        """Density of cloud k at voxels p, averaged over 2^lod voxels."""
        cloud = self.clouds[k]
        z = sampleGrid(self.latents[k], (p / LEAF) / (torch.tensor(cloud.grid, device=dev).float() - 1) * 2 - 1)
        x = p + 0.5 + torch.tanh(z[:, :3]) * self.args.warp
        features = [z]
        for i, period in enumerate(self.periods):
            features.append(sampleDetail(levels, (x @ self.rotations[i]) / period + 7.3 * i, lod - math.log2(period)))
        u = ((p + 0.5) / LEAF + 1) / torch.tensor(cloud.occupancy.shape, device=dev).float() * 2 - 1
        occupancy = F.grid_sample(cloud.occupancy[None, None], u.flip(-1)[None, :, None, None, :], mode='bilinear',
                                  align_corners=False)[0, 0, :, 0, 0]
        return self.mlp(torch.cat(features, -1))[:, 0] * (2 * occupancy - 1).clamp(0, 1)


def makeFilters():
    filters = []
    for size in (3, 5):
        f = torch.randn(24, 1, size, size, size, device=dev)
        f = f - f.mean(dim=(2, 3, 4), keepdim=True)
        filters.append(f / f.flatten(1).norm(dim=1)[:, None, None, None, None])
    return filters


def slicedWasserstein(filters, a, b):
    total = 0.0
    for scale in (1, 2):
        x = a if scale == 1 else F.avg_pool3d(a, scale)
        y = b if scale == 1 else F.avg_pool3d(b, scale)
        for f in filters:
            total = total + ((F.conv3d(x, f).flatten(2).sort(dim=2)[0] - F.conv3d(y, f).flatten(2).sort(dim=2)[0]) ** 2).mean()
    return total


def report(model):
    """Per cloud error of the voxels and of every level of detail."""
    with torch.no_grad():
        levels = pyramid(model.detail)
        for k, cloud in enumerate(model.clouds):
            chunks = [model.decode(k, cloud.voxels[i:i + (1 << 21)].float(), levels) for i in range(0, len(cloud.voxels), 1 << 21)]
            prediction = torch.cat(chunks).clamp(min=0)
            full = torch.zeros_like(cloud.vol)
            full[cloud.voxels[:, 0], cloud.voxels[:, 1], cloud.voxels[:, 2]] = prediction
            text = f'{cloud.name}: rmse {float(((prediction - cloud.target) ** 2).mean()) ** 0.5:.4f}'
            for lod in (1, 2, 3):
                n = LEAF >> lod
                r = torch.arange(n, device=dev)
                offsets = torch.stack(torch.meshgrid(r, r, r, indexing='ij'), -1).reshape(-1, 3)
                blocks = (cloud.leaves[:, None] * n + offsets[None]).reshape(-1, 3)
                target = cloud.pooled[lod][blocks[:, 0], blocks[:, 1], blocks[:, 2]]
                direct = model.decode(k, (blocks.float() + 0.5) * 2 ** lod - 0.5, levels, lod).clamp(min=0)
                averaged = F.avg_pool3d(full[None, None], 2 ** lod)[0, 0][blocks[:, 0], blocks[:, 1], blocks[:, 2]]
                text += (f', lod {lod} {float(((direct - target) ** 2).mean()) ** 0.5:.4f}'
                         f' (averaged voxels {float(((averaged - target) ** 2).mean()) ** 0.5:.4f})')
            print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', default=os.path.join(TRAIN, 'nvdb.pt'))
    parser.add_argument('--init', default='')
    parser.add_argument('--clouds', type=int, default=10)
    parser.add_argument('--steps', type=int, default=12000)
    parser.add_argument('--lr-scale', type=float, default=1.0)
    parser.add_argument('--channels', type=int, default=4)
    parser.add_argument('--detail-size', type=int, default=32)
    parser.add_argument('--detail-channels', type=int, default=4)
    parser.add_argument('--periods', default='1,2.7,6.1')
    parser.add_argument('--warp', type=float, default=6.0)
    parser.add_argument('--hidden', type=int, default=32)
    parser.add_argument('--crop', type=int, default=32)
    parser.add_argument('--crops', type=int, default=8)
    parser.add_argument('--weight-low', type=float, default=1.0)
    parser.add_argument('--weight-mse', type=float, default=0.05)
    parser.add_argument('--weight-statistics', type=float, default=1.0)
    parser.add_argument('--weight-lods', type=float, default=1.0)
    args = parser.parse_args()

    clouds = [Cloud(i) for i in range(args.clouds)]
    model = Model(args, clouds)
    if args.init:
        model.load(args.init)
    filters = makeFilters()
    scale = args.lr_scale
    optimizer = torch.optim.Adam([{'params': model.latents, 'lr': 1e-2 * scale}, {'params': [model.detail], 'lr': 1e-2 * scale},
                                  {'params': model.mlp.parameters(), 'lr': 2e-3 * scale}])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps)
    K = args.crop
    r = torch.arange(K, device=dev)
    cropOffsets = torch.stack(torch.meshgrid(r, r, r, indexing='ij'), -1).reshape(-1, 3)
    start = time.time()
    for step in range(args.steps):
        k = step % len(clouds)
        cloud = clouds[k]
        corner = cloud.leaves[torch.randint(0, cloud.numLeaves, (args.crops,), device=dev)] * LEAF
        corner = corner + torch.randint(-K // 2, LEAF, (args.crops, 3), device=dev)
        corner = torch.minimum(corner.clamp(min=0), torch.tensor(cloud.dims, device=dev) - K)
        p = (corner[:, None, :] + cropOffsets[None]).reshape(-1, 3)
        shape = (args.crops, 1, K, K, K)
        target = cloud.vol[p[:, 0], p[:, 1], p[:, 2]].reshape(shape)
        levels = pyramid(model.detail)
        prediction = model.decode(k, p.float(), levels).reshape(shape) * cloud.mask[p[:, 0], p[:, 1], p[:, 2]].reshape(shape)
        low = F.mse_loss(F.avg_pool3d(prediction, 4), F.avg_pool3d(target, 4))
        mse = F.mse_loss(prediction, target)
        statistics = slicedWasserstein(filters, prediction, target)
        coarse = torch.zeros((), device=dev)
        for lod in (1, 2, 3):
            n = LEAF >> lod
            blocks = cloud.leaves[torch.randint(0, cloud.numLeaves, (65536,), device=dev)] * n + torch.randint(0, n, (65536, 3), device=dev)
            coarse = coarse + F.mse_loss(model.decode(k, (blocks.float() + 0.5) * 2 ** lod - 0.5, levels, lod),
                                         cloud.pooled[lod][blocks[:, 0], blocks[:, 1], blocks[:, 2]])
        loss = args.weight_low * low + args.weight_mse * mse + args.weight_statistics * statistics + args.weight_lods * coarse
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % 500 == 0 or step == args.steps - 1:
            print(f'{step}: low {low.item():.6f} mse {mse.item():.6f} statistics {statistics.item():.6f} lods {coarse.item():.6f} '
                  f'({time.time() - start:.0f}s)', flush=True)
    model.save(args.out)
    report(model)


if __name__ == '__main__':
    main()
