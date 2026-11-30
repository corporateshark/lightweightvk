# Neural clouds

The neural representation of the clouds of `samples/ARM_004_NeuralClouds.cpp`: the ten clouds of the JangaFX CloudPack
(https://jangafx.com/software/embergen/download/free-vdb-animations/, CC0), 154 MB as float16 leaves, as a 1 MB `clouds.nvdb`.
`train_nvdb.py` describes the representation and its loss, `export_nvdb.py` the file.

## How to make it

`deploy_content.py` downloads `clouds.nvdb` and the leaves (`nvdb.zip`) into `third-party/content/src/nvdb` and the CloudPack into
`third-party/content/src/CloudPackVDB`, all from https://github.com/rokuz/oss_assets (both release assets, the CloudPack unchanged). `python make_nvdb.py` makes the first two again out of the third, in place:

1. `vdb_to_leaves.py` with OpenVDB's Python module (`--vdb-python` if it lives in another interpreter than PyTorch): the 8x8x8
   leaves of every `density` grid, as `cloud_NN.leaves` for the sample and `third-party/content/nvdb_train/cloud_NN.npz` for training.
2. `train_nvdb.py --weight-lods 0`: 12000 steps without the levels of detail.
3. `train_nvdb.py --init`: 4000 steps with them, at 0.3 of the learning rates, and then 10000 more the same way.
4. `export_nvdb.py`: quantizes the latents and the detail texture to 8 bits and writes `clouds.nvdb` with the float network.

Steps 2 to 4 need PyTorch, steps 2 and 3 with CUDA; they took about an hour and 40 minutes on an RTX 4090 that was shared with another renderer.
The network is in `clouds.nvdb` as float weights. The sample quantizes it to int8 itself the first time it decodes the clouds
(the ranges of the 8-bit inputs folded into the first layer, the activations calibrated on the voxels of every cloud at every level
of detail, a few epochs of quantization-aware fine-tuning on the CPU against the float network) and caches the result as
`third-party/content/nvdb_int8.bin`, keyed by the file (`--requantize` makes it again); its data graph and its cooperative matrix
layers are built out of that. Version 2 files, which carried an int8 network of their own, still load: the sample logs how far that
network is from the float one next to its own.
`deploy_content_android.py` leaves the VDBs and `nvdb_train` out.

## What it measures

The real-time renderer of the sample at 1280x720 on a Radeon RX 9060 XT, the clouds decoded with cooperative matrices, against
the uncompressed clouds in the same renderer:

| Clouds | Voxels on the GPU | Clouds pass, a middle / a far view | PSNR, a middle / a far view |
|---|---|---|---|
| uncompressed | 477 MB | 3.70 / 2.62 ms | |
| level 0 | 238.5 MB | 3.10 / 1.73 ms | 43.8 / 45.1 dB |
| levels by distance | 92.1 / 41.1 MB | 2.85 / 1.47 ms | 43.7 / 45.0 dB |
| level 1 | 29.8 MB | 2.01 / 1.26 ms | 43.8 / 45.0 dB |
| level 2 | 3.7 MB | 1.34 / 0.88 ms | 42.6 / 43.8 dB |
| level 3 | 0.5 MB | 0.97 / 0.64 ms | 38.8 / 39.9 dB |

The table above decodes whole clouds, which the real-time renderer no longer does. Its cache decodes only the leaves the ray marcher samples, as
bricks at levels 0 and 1 over every cloud at level 2: 50.3 MB whatever the number of clouds (46.6 MB of atlases and 3.7 MB of
level 2), with 6 to 22 thousand level 0 bricks and 20 to 48 thousand level 1 bricks in use out of 157 thousand leaves. Against
every cloud at level 0 it measures 49.1 dB in the middle view, 49.8 dB in the far one and 43.0 dB in a near one, and the same
(43.3 to 49.4 dB) on frames taken while the camera flies into a cloud or pans across the scene in a second; the clouds pass
takes 3.81 ms against 3.30 ms in the middle view, since every cell marched reads the brick table and writes its feedback.

A level decoded directly is as close to the averaged original as the average of the decoded voxels (cloud 1, voxel RMSE: level 1
0.0208 against 0.0254, level 2 0.0092 against 0.0100, level 3 0.0041 against 0.0039). Decoding 1.05 million voxels takes 0.64 ms
as cooperative matrices and 1.56 ms through the data graph under the Arm ML Emulation Layer on that GPU, with identical voxels.
The synthesized detail is plausible rather than exact, which a PSNR penalizes more than blur: downsampling the voxels 4 times
(128 times smaller) measures 45.2 dB in the middle view and looks washed out next to the network.
