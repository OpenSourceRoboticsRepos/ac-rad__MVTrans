# CLAUDE.md

## What this is

MVTrans (ICRA 2023, "MVTrans: Multi-View Perception of Transparent Objects"): an end-to-end
multi-view network that, from 2/3/5 posed RGB views, predicts a full-resolution depth map,
semantic segmentation and 3D oriented bounding boxes (SimNet-style heatmap / vertex / z-centroid
heads) of transparent objects. Trained and evaluated on Syn-TODD, the authors' synthetic
Blender dataset (Borealis Dataverse, doi:10.5683/SP3/LQKTXE).

## Layout

- `net_train_multiview.py` - PyTorch Lightning training entry point (`runner.sh net_train_multiview.py @config/...`).
- `config/net_config_blender_multiview_2view_{train,eval}.txt` - argparse flag files (paths are placeholders).
- `model/multiview_net.py` - `MultiviewNet` (`res_fpn`): PSM matching features + ResNet-50 semantic
  encoder, plane-sweep cost volume over the support views, transformer fusion
  (`model/transformer`), hybrid depth decoder, SimNet heads (`src/lib/net/models/panoptic_net.py`).
- `src/lib/net/panoptic_trainer.py` - LightningModule; losses and metrics.
- `src/lib/net/post_processing/` - depth / segmentation / OBB outputs, metrics, EPnP, NMS, 3D IoU (`eval3d.py`).
- `dataloaders/dataset_blender.py` - Syn-TODD reader (raw Blender output or `*.pickle.zstd`);
  multi-view groups come from `<views>_<samples>.json` inside the split folder
  (written by `dataloaders/group_multiview.py`).
- `inference.ipynb` - single-batch visualisation notebook.

## Build and run (Docker)

```
docker build -t osrr/ac-rad__mvtrans:demo .
docker/fetch_data.sh <data> 2          # test split (2.05 GB) + 2-view checkpoint (0.58 GB)
docker run --rm --gpus all --shm-size=8g \
  -v <data>/synthetic_dataset_test_pkl:/data/test:ro -v <data>:/weights:ro \
  -e MVTRANS_CKPT=/weights/views=2-epoch=112-step=411998.ckpt -e MVTRANS_VIEWS=2 \
  -e MVTRANS_MAX_SAMPLES=200 osrr/ac-rad__mvtrans:demo
```

`docker/eval_syntodd.py` loads the checkpoint, runs the network in eval mode on the test groups
and prints Table IV metrics (masked depth RMSE/MAE/REL, segmentation IoU/mAP, 3D box mAP@0.25 and
3D IoU) with the paper values, then `[demo] RESULT: PASS|FAIL`. `MVTRANS_STRIDE=k` spreads a subset
over more scenes; `MVTRANS_BN_TRAIN=1` keeps BatchNorm in training mode as `validation_step` does.
wandb is disabled in the image (`WANDB_MODE=disabled`).

GPU required (CUDA 11.1 / PyTorch 1.8.1; works on Ampere). There is no CPU path: the model and
trainer call `.cuda()` directly.

## Notes / gotchas

- `PoseOutput.compute_metrics` is truncated upstream (returns `None`), so the trainer's
  stats-to-CSV code would crash; the eval script rebuilds the 3D box metrics from `measure_3d_iou`
  and `EvalMetrics`.
- The masked-depth path in the trainer is chosen by the substring `synthetic` in `train_path`;
  the eval script symlinks the data folder to a name containing it.
- `ResnetEncoder(50, "pretrained")` downloads torchvision ImageNet weights at construction; the
  image caches them at build time.
- Training needs the 46 GB training split (`synthetic_dataset_train_pkl_split.z01..zip`) and
  ~400k steps (paper: 70 epochs on Syn-TODD).
