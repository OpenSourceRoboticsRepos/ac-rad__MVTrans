---
venue: ICRA
year: 2023
repo: ac-rad__MVTrans
url: https://github.com/ac-rad/MVTrans
commit: 8698a19
paper: "MVTrans: Multi-View Perception of Transparent Objects"
languages: Python
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, .dockerignore, docker/eval_syntodd.py, docker/make_groups.py, docker/fetch_data.sh
base_image: pytorch/pytorch:1.8.1-cuda11.1-cudnn8-runtime
gpu_required: "yes"
data: downloaded Syn-TODD test split (2.05 GB zip) and released 2-view and 5-view checkpoints (0.58 GB each)
demo: evaluate released 2-view and 5-view checkpoints on the Syn-TODD test split and print Table IV metrics (masked depth, segmentation, 3D box)
run_command: docker build -t osrr/ac-rad__mvtrans:demo . && docker run --rm --gpus all --shm-size=8g -v <data>/blender_dataset_test_pkl_v2:/data/test:ro -v <data>:/weights:ro -e MVTRANS_CKPT=/weights/views=2-epoch=112-step=411998.ckpt -e MVTRANS_VIEWS=2 -e MVTRANS_NUM_SAMPLES=43 -e MVTRANS_STRIDE=43 -e MVTRANS_MAX_SAMPLES=10 osrr/ac-rad__mvtrans:demo
result: partial
result_detail: "released weights run on full Syn-TODD test split but far below Table IV: 2-view (5375 groups, BN train) depth RMSE 0.336 vs 0.134, seg IoU 58.4 vs 79.5, 3D mAP@0.25 8.6 vs 40.8; 5-view (2566 groups) RMSE 0.323 vs 0.124, seg IoU 57.1 vs 81.3, 3D mAP 18.3 vs 47.0"
fixes: added missing deps (boto3, IPython, colour, scikit-learn, OpenEXR); pinned urllib3 1.26 and cryptography 3.4.8 for botocore/pyOpenSSL; 3D box metrics rebuilt (PoseOutput.compute_metrics truncated upstream); 5-view groupings generated (only 2_43.json shipped); resnet50 ImageNet weights cached at build
image_size: 8.4 GB
build_minutes: 20
work_minutes: 260
date: "2026-12-14"
---

## Summary

MVTrans is a multi-view network that predicts depth, segmentation and 3D oriented boxes of
transparent objects. It is trained and evaluated on the authors' Syn-TODD dataset. The repository
has a Lightning training script, no standalone evaluation script, and released checkpoints for 2, 3
and 5 views. I built a CUDA 11.1 / PyTorch 1.8.1 image and wrote `docker/eval_syntodd.py`. The
script loads a released checkpoint, runs it on the Syn-TODD test split and computes the Table IV
metrics with the repository's own metric code.

Runs:
- 2-view: all 5375 test groups from the shipped `2_43.json`.
- 5-view: 2566 groups that I generated with the repository's neighbour-sampling rule.
- Both checkpoints in two BatchNorm modes, about 2.4 GPU-hours in total.

Everything runs end to end, and more views help, as the paper says. But every metric is well below
Table IV. Depth error is 2.5-3.3x the paper's. Segmentation IoU is 57-58 against about 80. 3D box
mAP@0.25 is 9-18 against 41-47. No training was run: released weights exist, and the claim is
about evaluation.

## Repository

- `net_train_multiview.py` plus `config/*_eval.txt`: the "evaluation" config runs the training
  loop with `train_path` set to the evaluation set. It writes metrics from `training_step`, and
  resumes from the newest checkpoint in the output folder. In practice it would fine-tune on the
  test set, and it crashes anyway: `PoseOutput.compute_metrics` is truncated and returns `None`,
  so its 8-tuple unpack fails. It also calls `wandb.login(key='YOUR_KEY')`.
- `inference.ipynb`: visualises one batch.
- Borealis Dataverse doi:10.5683/SP3/LQKTXE: test split 2.05 GB, train 35.7 GB, val 10 GB,
  checkpoints 0.58 GB each. The test zip unpacks to `blender_dataset_test_pkl_v2/` (5263
  `*.pickle.zstd` and a single `2_43.json` grouping file).

## Steps

1. Downloads from Borealis ran at about 1 MB/s per connection. I wrote a ranged parallel `curl`
   to fetch the test zip and the 5-view checkpoint. md5 sums of the test zip and both checkpoints
   match the Dataverse values.
2. Dockerfile on `pytorch/pytorch:1.8.1-cuda11.1-cudnn8-runtime` (sm_86 works). Imports failed
   in turn:
   - `boto3`, `IPython`, `colour` and `sklearn` are imported at module level: added them.
   - `ImportError: cannot import name 'DEFAULT_CIPHERS' from 'urllib3.util.ssl_'`: pinned urllib3 1.26.6.
   - `AttributeError: module 'lib' has no attribute 'X509_V_FLAG_NOTIFY_POLICY'` (old pyOpenSSL
     with cryptography 47): pinned cryptography 3.4.8.
   - `OpenEXR` 1.3.8 builds against `libopenexr-dev`.
   - torchvision resnet50 ImageNet weights are fetched at model construction, so they are cached
     at build time.
   - The image runs as a non-root user with `WANDB_MODE=disabled`.
3. `docker/eval_syntodd.py`:
   - builds `res_fpn` and loads the checkpoint (1204 tensors, 0 missing, 0 unexpected);
   - iterates the test groups with batch 1, without shuffling;
   - depth: `DepthOutput.compute_metrics` with the object mask (`seg == 2`), as in the trainer;
   - segmentation: `SegmentationOutput.compute_metrics`;
   - 3D boxes: `measure_3d_iou` and `EvalMetrics` (IoU 0.25), reported both per sample and pooled;
   - 3D IoU: reported both as the trainer's `overlaps[0][0]` and as the mean best IoU per GT box.
   - `MVTRANS_BN_TRAIN=1` keeps BatchNorm in train mode, as `validation_step` does
     (`self.model.train()`).
4. Debug on two scenes: predicted object counts match the GT (6/6, 5/5) and object centres are
   within about 5-10 cm. Predicted box scales are often wrong, sometimes negative from the EPnP
   9-D solve. This explains the near-zero 3D IoU. Note that the input pipeline divides images by
   255 twice (dataset, then model). Training used the same path, so this is consistent with the
   weights.
5. `docker/make_groups.py` reproduces the `neighbour` mode of `dataloaders/group_multiview.py`,
   because the test split ships only 2-view groups. It produced `5_43.json` with 2566 groups.
6. A first pass on 10 groups was cut short when the session had to hand back. After resuming,
   I ran the full 2-view split (5375 groups, 35-42 min per mode) and the 5-view groups (2566
   groups, 28-33 min per mode). Each mode was run with BatchNorm in eval mode and in train mode.
   Peak VRAM was about 3.4 GB.

## Result

Full test-split means. The table shows BN eval mode / BN train mode; the paper's Table IV value is
in the last column of each block.

| metric | 2-view (5375 groups) | paper 2-view | 5-view (2566 groups) | paper 5-view |
|---|---|---|---|---|
| depth RMSE (m) | 0.436 / 0.336 | 0.134 | 0.332 / 0.323 | 0.124 |
| depth MAE (m) | 0.369 / 0.272 | 0.089 | 0.265 / 0.262 | 0.080 |
| depth REL | 0.680 / 0.456 | 0.135 | 0.411 / 0.487 | 0.117 |
| 3D mAP@0.25, per sample | 4.2 / 8.6 | 40.79 | 12.4 / 18.3 | 46.99 |
| 3D mAP@0.25, pooled | 0.7 / 1.6 | 40.79 | 4.7 / 8.2 | 46.99 |
| 3D IoU, best match | 3.5 / 7.1 | 45.95 | 8.2 / 12.5 | 48.44 |
| seg mAP | 34.1 / 60.1 | 84.94 | 52.7 / 58.6 | 87.24 |
| seg IoU | 35.7 / 58.4 | 79.52 | 51.2 / 57.1 | 81.30 |

- Per-sample medians with BN in train mode: depth RMSE 0.309 m (2-view) and 0.251 m (5-view);
  segmentation IoU 0.71 and 0.66.
- The share of groups with RMSE below the paper's mean is 18 % (2-view) and 32 % (5-view).
- The trend in the paper holds: 5 views beat 2 views on depth and on 3D boxes.
- The absolute values are far from Table IV in both BN modes.

Excerpt (2-view, BN train mode):

```
[eval] 5375 groups of 2 views in /data/test; evaluating 5375
[eval] loaded /weights/views=2-epoch=112-step=411998.ckpt: 1204 tensors, missing=0 unexpected=0
[eval] 2-view MVTrans on 5375 Syn-TODD test groups (paper Table IV in brackets)
[eval]   RMSE                 0.336   [0.134]
[eval]   MAE                  0.272   [0.089]
[eval]   REL                  0.456   [0.135]
[eval]   mAP3d_per_sample     8.595   [40.79]
[eval]   IoU3d_best           7.133   [45.95]
[eval]   seg_mAP             60.124   [84.94]
[eval]   seg_IoU             58.428   [79.52]
[demo] RESULT: PASS
```

Note on the earlier 10-group pass (first group of each of 10 scenes, 2-view). It gave depth RMSE
0.227 / 0.190, segmentation IoU 52.3 / 68.8, and 3D mAP 2.4 / 1.4 (BN eval / train). Those scenes
were easier than the split average: one scene reached RMSE 0.080 m and segmentation IoU 0.95.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/ac-rad__MVTrans.git
cd ac-rad__MVTrans
docker build -t osrr/ac-rad__mvtrans:demo .
docker/fetch_data.sh <data> 2
docker run --rm --gpus all --shm-size=8g \
  -v <data>/blender_dataset_test_pkl_v2:/data/test:ro -v <data>:/weights:ro \
  -e MVTRANS_CKPT=/weights/views=2-epoch=112-step=411998.ckpt -e MVTRANS_VIEWS=2 \
  -e MVTRANS_NUM_SAMPLES=43 -e MVTRANS_STRIDE=43 -e MVTRANS_MAX_SAMPLES=10 \
  [-e MVTRANS_BN_TRAIN=1] osrr/ac-rad__mvtrans:demo
```

Drop `MVTRANS_MAX_SAMPLES` and `MVTRANS_STRIDE` for the full test split. For 5 views, run
`PYTHONPATH=. python3 docker/make_groups.py <data>/blender_dataset_test_pkl_v2 5` first.

## Limitations / notes

- The 5-view groups come from `docker/make_groups.py` (seed 10, the repository's neighbour rule),
  not from the authors' file, which is not released. The 3-view checkpoint was not evaluated.
- The paper's evaluation protocol cannot be run from the released code (truncated pose metrics, an
  eval config that trains on the evaluation set). So the gap may come partly from protocol
  differences: BN mode, 144x256 resize, how 3D mAP and 3D IoU are averaged. It may also mean the
  released weights do not reach the paper's numbers.
- GPU only: the code calls `.cuda()` directly. Peak VRAM is about 3.4 GB with batch 1.
- No training was run (the training split is 46 GB).
