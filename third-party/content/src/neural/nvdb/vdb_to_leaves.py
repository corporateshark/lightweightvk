# LightweightVK
#
# Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Converts the `density` grids of OpenVDB files (by default the CloudPack in `content/src/CloudPackVDB`) into 8x8x8 leaves:
`<name>.leaves` into `--out` (`content/src/nvdb`) and `<name>.npz` into `--train` (`content/nvdb_train`).

`.leaves`: uint32 `LVKL`, version 1, size in leaves x, y, z, number of leaves; int32 x, y, z per leaf; 512 float16 per leaf,
z innermost."""
import argparse
import glob
import os
import struct
import sys

import numpy as np

try:
    import openvdb as vdb
except ImportError:
    import pyopenvdb as vdb


def convert(path, outDir, trainDir):
    grids, _ = vdb.readAll(path)
    grid = next((g for g in grids if g.name == 'density'), grids[0])
    lo, hi = grid.evalActiveVoxelBoundingBox()
    origin = np.array(lo) // 8 * 8
    dimsLeaves = (np.array(hi) - origin) // 8 + 1
    dense = np.zeros(tuple(dimsLeaves * 8), dtype=np.float32)
    grid.copyToArray(dense, ijk=tuple(int(v) for v in origin))
    blocks = dense.reshape(dimsLeaves[0], 8, dimsLeaves[1], 8, dimsLeaves[2], 8).transpose(0, 2, 4, 1, 3, 5)
    occupied = blocks.reshape(*dimsLeaves, 512).max(axis=-1) > 0
    coords = np.argwhere(occupied).astype(np.int32)
    values = blocks[occupied].astype(np.float32)
    name = os.path.splitext(os.path.basename(path))[0].replace('_variant_0000', '')
    np.savez_compressed(os.path.join(trainDir, name + '.npz'), origin=origin.astype(np.int32), dimsLeaves=dimsLeaves.astype(np.int32),
                        coords=coords, values=values, voxelSize=np.float32(grid.transform.voxelSize()[0]))
    with open(os.path.join(outDir, name + '.leaves'), 'wb') as f:
        f.write(struct.pack('<4s5I', b'LVKL', 1, *(int(v) for v in dimsLeaves), len(coords)))
        f.write(coords.astype('<i4').tobytes())
        f.write(values.astype('<f2').tobytes())
    active = int((values > 0).sum())
    print(f'{name}: leaves {len(coords)} of {int(np.prod(dimsLeaves))}, active {active} (openvdb {grid.activeVoxelCount()}), '
          f'max {values.max():.4f}, mean active {values[values > 0].mean():.4f}')


def main():
    content = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=os.path.join(content, 'src', 'nvdb'))
    parser.add_argument('--train', default=os.path.join(content, 'nvdb_train'))
    parser.add_argument('vdbs', nargs='*')
    args = parser.parse_args()
    vdbs = args.vdbs or sorted(glob.glob(os.path.join(content, 'src', 'CloudPackVDB', 'CloudPack', 'CloudPackVDB', '*.vdb')))
    if not vdbs:
        sys.exit('No VDB files: run deploy_content.py first')
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.train, exist_ok=True)
    for path in vdbs:
        convert(path, args.out, args.train)


if __name__ == '__main__':
    sys.exit(main())
