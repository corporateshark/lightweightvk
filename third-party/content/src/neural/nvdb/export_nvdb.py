# LightweightVK
#
# Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Writes a `train_nvdb.py` checkpoint as `clouds.nvdb`: 8-bit latents and detail with one range per channel, and the float
network. `ARM_004_NeuralClouds` quantizes the network to int8 TOSA itself (the ranges folded into its first layer, calibrated on
these clouds, fine-tuned with the rounding in the loop) and caches it next to the content as `nvdb_int8.bin`.

Little-endian: `LVKN`, version 3, clouds, voxels per latent node, latent channels, detail texels, detail channels, periods,
hidden neurons (uint32), warp (float); periods; a 3x3 rotation per period; lower bounds and ranges of detail and latents; detail
bytes, x innermost; float layers; per cloud size in leaves, number of leaves, a bit per leaf (x innermost), latent nodes per
leaf and their bytes.

`python export_nvdb.py [checkpoint] [output]`, by default `content/nvdb_train/nvdb.pt` and `content/src/nvdb/clouds.nvdb`."""
import os
import struct
import sys

import numpy as np
import torch

TOOLS = os.path.dirname(os.path.abspath(__file__))
NVDB = os.path.abspath(os.path.join(TOOLS, '..', '..', 'nvdb'))
SRC = os.path.abspath(os.path.join(TOOLS, '..', '..', '..', 'nvdb_train'))


def main():
    ck = torch.load(sys.argv[1] if len(sys.argv) > 1 else os.path.join(SRC, 'nvdb.pt'), map_location='cpu')
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(NVDB, 'clouds.nvdb')
    a = ck['args']
    S, C, P, Cd = a.get('spacing', 8), a['channels'], a['detail_size'], a['detail_channels']
    periods = ck['periods']
    assert S == 8 and C == 4 and Cd == 4

    lats = ck['latents']
    lo = torch.stack([l.amin(dim=(1, 2, 3)) for l in lats]).amin(0)
    hi = torch.stack([l.amax(dim=(1, 2, 3)) for l in lats]).amax(0)
    latLo, latRange = lo, hi - lo
    latQ = [torch.round((l - lo[:, None, None, None]) / latRange[:, None, None, None] * 255).to(torch.uint8) for l in lats]
    detail = ck['detail']
    dLo = detail.amin(dim=(1, 2, 3))
    dRange = detail.amax(dim=(1, 2, 3)) - dLo
    detailQ = torch.round((detail - dLo[:, None, None, None]) / dRange[:, None, None, None] * 255).to(torch.uint8)

    leafData = []
    for k in range(len(lats)):
        d = np.load(f'{SRC}/cloud_{k + 1:02d}.npz')
        leafData.append((d['coords'], d['dimsLeaves']))

    total = 0
    with open(out, 'wb') as f:
        f.write(struct.pack('<4s8If', b'LVKN', 3, len(lats), S, C, P, Cd, len(periods), a['hidden'], a['warp']))
        f.write(np.array(periods, '<f4').tobytes())
        for r in ck['rotations']:
            f.write(r.numpy().astype('<f4').tobytes())
        f.write(dLo.numpy().astype('<f4').tobytes())
        f.write(dRange.numpy().astype('<f4').tobytes())
        f.write(latLo.numpy().astype('<f4').tobytes())
        f.write(latRange.numpy().astype('<f4').tobytes())
        f.write(detailQ.permute(3, 2, 1, 0).contiguous().numpy().tobytes())
        sd = ck['mlp']
        for key in ('0.weight', '0.bias', '2.weight', '2.bias', '4.weight', '4.bias'):
            f.write(sd[key].numpy().astype('<f4').tobytes())
        shared = f.tell()
        for k, (coords, dl) in enumerate(leafData):
            leaves = np.zeros(tuple(dl), bool)
            leaves[tuple(coords.T)] = True
            nodes = np.zeros(tuple(dl + 1), bool)
            for dx in (0, 1):
                for dy in (0, 1):
                    for dz in (0, 1):
                        nodes[dx:dx + dl[0], dy:dy + dl[1], dz:dz + dl[2]] |= leaves
            start = f.tell()
            f.write(struct.pack('<4I', int(dl[0]), int(dl[1]), int(dl[2]), len(coords)))
            f.write(np.packbits(leaves.transpose(2, 1, 0).reshape(-1), bitorder='little').tobytes())
            values = latQ[k].permute(3, 2, 1, 0).numpy()[nodes.transpose(2, 1, 0)]
            f.write(struct.pack('<I', len(values)))
            f.write(values.tobytes())
            total += len(coords) * 1024
        size = f.tell()
    print(f'{out}: {size / 1e6:.3f} MB ({shared / 1e3:.0f} KB shared), x{total / size:.0f} vs float16 leaves')


if __name__ == '__main__':
    main()
