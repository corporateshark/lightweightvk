# LightweightVK
#
# Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Makes `content/src/nvdb` out of the CloudPack, over the downloaded files: `vdb_to_leaves.py` (needs OpenVDB:
`--vdb-python`), `train_nvdb.py` without and then twice with levels of detail, `export_nvdb.py`. Existing outputs are skipped,
`--force` redoes all. Training takes about 1.6 hours on an RTX 4090."""
import argparse
import os
import subprocess
import sys

TOOLS = os.path.dirname(os.path.abspath(__file__))
NVDB = os.path.abspath(os.path.join(TOOLS, '..', '..', 'nvdb'))
TRAIN = os.path.abspath(os.path.join(TOOLS, '..', '..', '..', 'nvdb_train'))


def run(python, script, *args):
    command = [python, '-u', os.path.join(TOOLS, script), *args]
    print('>', ' '.join(command), flush=True)
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--vdb-python', default=sys.executable)
    parser.add_argument('--steps', type=int, default=12000)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()

    leaves = [os.path.join(NVDB, f'cloud_{i:02d}.leaves') for i in range(1, 11)]
    samples = [os.path.join(TRAIN, f'cloud_{i:02d}.npz') for i in range(1, 11)]
    if args.force or not all(os.path.isfile(f) for f in leaves + samples):
        run(args.vdb_python, 'vdb_to_leaves.py', '--out', NVDB, '--train', TRAIN)
    checkpoint = os.path.join(TRAIN, 'nvdb.pt')
    model = os.path.join(NVDB, 'clouds.nvdb')
    isTrained = args.force or not os.path.isfile(checkpoint)
    if isTrained:
        base = os.path.join(TRAIN, 'nvdb_base.pt')
        lods = os.path.join(TRAIN, 'nvdb_lods.pt')
        run(sys.executable, 'train_nvdb.py', '--weight-lods', '0', '--steps', str(args.steps), '--out', base)
        run(sys.executable, 'train_nvdb.py', '--init', base, '--lr-scale', '0.3', '--steps', str(max(1, args.steps // 3)), '--out', lods)
        run(sys.executable, 'train_nvdb.py', '--init', lods, '--lr-scale', '0.3', '--steps', str(max(1, args.steps * 5 // 6)), '--out',
            checkpoint)
    if isTrained or not os.path.isfile(model):
        run(sys.executable, 'export_nvdb.py', checkpoint, model)


if __name__ == '__main__':
    sys.exit(main())
