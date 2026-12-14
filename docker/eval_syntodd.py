"""Evaluate a released MVTrans checkpoint on the Syn-TODD test split (headless).

Reproduces the metrics of Table IV of the paper with the repository's own metric code:
depth RMSE / MAE / REL (masked to the object class, as in panoptic_trainer.py),
segmentation IoU / mAP (SegmentationOutput.compute_metrics) and 3D box mAP@0.25 / 3D IoU
(eval3d.measure_3d_iou + EvalMetrics; PoseOutput.compute_metrics in the repository is
truncated and returns nothing, so the 3D box part is assembled here from the same helpers).

Environment variables:
  MVTRANS_CKPT         checkpoint (.ckpt) path (required)
  MVTRANS_VIEWS        number of views of the checkpoint (2, 3 or 5; default 2)
  MVTRANS_DATA         Syn-TODD test split folder with *.pickle.zstd and <V>_<S>.json
  MVTRANS_NUM_SAMPLES  S in the grouping file name <V>_<S>.json (default 10)
  MVTRANS_MAX_SAMPLES  evaluate only the first N multi-view groups (default: all)
  MVTRANS_STRIDE       take every k-th group (default 1), to spread a subset over scenes
  MVTRANS_BN_TRAIN     1: keep BatchNorm in training mode, as validation_step() does
  MVTRANS_OUT          output folder for per-sample CSV and summary JSON
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.lib import camera, datapoint
from src.lib.net import common
from src.lib.net.dataset import Dataset
from src.lib.net.init.default_init import default_init
from src.lib.net.post_processing.eval3d import EvalMetrics, measure_3d_iou
from model import multiview_net

PAPER = {  # Table IV, Syn-TODD
    2: dict(RMSE=0.134, MAE=0.089, REL=0.135, mAP3d=40.79, IoU3d=45.95, seg_mAP=84.94, seg_IoU=79.52),
    3: dict(RMSE=0.125, MAE=0.083, REL=0.125, mAP3d=42.53, IoU3d=46.17, seg_mAP=87.75, seg_IoU=81.89),
    5: dict(RMSE=0.124, MAE=0.080, REL=0.117, mAP3d=46.99, IoU3d=48.44, seg_mAP=87.24, seg_IoU=81.30),
}


def build_hparams(views, data, num_samples, out):
  parser = argparse.ArgumentParser(fromfile_prefix_chars='@')
  common.add_train_args(parser)
  hparams = parser.parse_args(['@config/net_config_blender_multiview_2view_eval.txt'])
  hparams.num_multiview = views
  hparams.num_samples = num_samples
  hparams.train_path = 'file://' + data  # 'synthetic' in the path selects the object mask
  hparams.val_path = 'file://' + data
  hparams.val_batch_size = 1
  hparams.output = out
  return hparams


def load_model(hparams, ckpt):
  model = multiview_net.res_fpn(hparams)
  model.apply(default_init)
  state = torch.load(ckpt, map_location='cpu')['state_dict']
  state = {k[len('model.'):] if k.startswith('model.') else k: v for k, v in state.items()}
  missing, unexpected = model.load_state_dict(state, strict=False)
  print(f'[eval] loaded {ckpt}: {len(state)} tensors, missing={len(missing)} unexpected={len(unexpected)}')
  return model.cuda()


def main():
  ckpt = os.environ.get('MVTRANS_CKPT')
  views = int(os.environ.get('MVTRANS_VIEWS', '2'))
  data = os.environ.get('MVTRANS_DATA', '/data/test')
  num_samples = int(os.environ.get('MVTRANS_NUM_SAMPLES', '10'))
  max_samples = int(os.environ.get('MVTRANS_MAX_SAMPLES', '0'))
  stride = int(os.environ.get('MVTRANS_STRIDE', '1'))
  bn_train = os.environ.get('MVTRANS_BN_TRAIN', '0') == '1'
  out = os.environ.get('MVTRANS_OUT', os.path.join(os.getcwd(), 'mvtrans_out'))
  os.makedirs(out, exist_ok=True)
  if not ckpt or not os.path.isfile(ckpt) or not torch.cuda.is_available():
    print('[demo] RESULT: FAIL (need MVTRANS_CKPT and a CUDA GPU)')
    return 1

  # The repository decides on the object mask by looking for 'synthetic' in the path.
  link = os.path.join(out, 'synthetic_test_pkl')
  if not os.path.exists(link):
    os.symlink(os.path.abspath(data), link)
  hparams = build_hparams(views, link, num_samples, out)

  ds = datapoint.make_dataset(hparams.val_path, dataset='blender', multiview=True,
                              num_multiview=views, num_samples=num_samples)
  full = Dataset(hparams.val_path, hparams, datapoint_dataset=ds)
  idx = list(range(0, len(full), stride))
  if max_samples > 0:
    idx = idx[:max_samples]
  loader = DataLoader(Subset(full, idx), batch_size=1, shuffle=False, num_workers=4,
                      collate_fn=common.multiview_collate)
  print(f'[eval] {len(full)} groups of {views} views in {data}; evaluating {len(idx)}')

  model = load_model(hparams, ckpt)
  model.train() if bn_train else model.eval()
  cam = camera.BlenderCamera()
  ap_all = EvalMetrics()
  rows = []
  t0 = time.time()
  for n, batch in enumerate(loader):
    image, cam_poses, cam_intr, seg_t, depth_t, pose_t, _, uid = batch
    with torch.no_grad():
      seg_o, depth_o, _, pose_o, _, _ = model(imgs=image.cuda(), cam_poses=cam_poses.cuda(),
                                              cam_intr=[c.cuda() for c in cam_intr], mode='val')
    mask = seg_t[0].seg_pred == 2
    mae, _, rmse, _, rel, _ = depth_o.compute_metrics(depth_t, {}, masks=mask)
    seg_iou, seg_map = seg_o.compute_metrics(seg_t, {})
    row = dict(uid=int(uid[0][0]), RMSE=float(rmse), MAE=float(mae), REL=float(rel),
               seg_IoU=float(seg_iou), seg_mAP=float(seg_map), IoU3d=np.nan, AP3d=np.nan,
               n_gt=0, n_pred=0)
    if pose_t[0] is not None:
      dets = pose_o.get_detections(cam)
      gts = pose_t[0].get_detections(cam)
      row['n_gt'], row['n_pred'] = len(gts), len(dets)
      if len(gts) > 0 and len(dets) > 0:
        tm, pm, ps, _, _, _, ov = measure_3d_iou(dets, gts)
        ap_all.process_sample(tm, pm, ps)
        one = EvalMetrics()
        one.process_sample(tm, pm, ps)
        row['AP3d'] = float(one.process_dataset()[0])
        row['IoU3d'] = float(ov[0][0]) if len(ov) else 0.0  # as in PoseOutput.compute_metrics
        row['IoU3d_best'] = float(np.max(ov, axis=0).mean()) if np.size(ov) else 0.0
      elif len(gts) > 0:
        ap_all.process_sample(np.full((1, len(gts)), -1), np.zeros((1, 0)), np.zeros(0))
        row['AP3d'], row['IoU3d'], row['IoU3d_best'] = 0.0, 0.0, 0.0
    rows.append(row)
    if n % 25 == 0:
      print(f'[eval] {n + 1}/{len(idx)} uid={row["uid"]} RMSE={row["RMSE"]:.3f} '
            f'segIoU={row["seg_IoU"]:.3f} AP3d={row["AP3d"]:.3f} ({time.time() - t0:.0f} s)', flush=True)

  keys = ['uid', 'RMSE', 'MAE', 'REL', 'seg_IoU', 'seg_mAP', 'IoU3d', 'IoU3d_best', 'AP3d', 'n_gt', 'n_pred']
  with open(os.path.join(out, f'per_sample_{views}view.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore')
    w.writeheader()
    w.writerows(rows)
  m = lambda k: float(np.nanmean([r.get(k, np.nan) for r in rows]))
  summary = dict(views=views, n=len(rows), bn_train=bn_train,
                 RMSE=m('RMSE'), MAE=m('MAE'), REL=m('REL'),
                 seg_IoU=100 * m('seg_IoU'), seg_mAP=100 * m('seg_mAP'),
                 IoU3d=100 * m('IoU3d'), IoU3d_best=100 * m('IoU3d_best'),
                 mAP3d_per_sample=100 * m('AP3d'),
                 mAP3d_pooled=100 * float(ap_all.process_dataset()[0]) if ap_all.pred_scores else float('nan'),
                 seconds=time.time() - t0)
  with open(os.path.join(out, f'summary_{views}view.json'), 'w') as fh:
    json.dump(summary, fh, indent=1)
  paper = PAPER.get(views, {})
  print(f'[eval] {views}-view MVTrans on {len(rows)} Syn-TODD test groups (paper Table IV in brackets)')
  for k, pk in [('RMSE', 'RMSE'), ('MAE', 'MAE'), ('REL', 'REL'), ('mAP3d_per_sample', 'mAP3d'),
                ('mAP3d_pooled', 'mAP3d'), ('IoU3d', 'IoU3d'), ('IoU3d_best', 'IoU3d'),
                ('seg_mAP', 'seg_mAP'), ('seg_IoU', 'seg_IoU')]:
    print(f'[eval]   {k:17s} {summary[k]:8.3f}   [{paper.get(pk, float("nan"))}]')
  ok = len(rows) > 0 and np.isfinite(summary['RMSE']) and np.isfinite(summary['seg_IoU'])
  print(f'[demo] RESULT: {"PASS" if ok else "FAIL"}')
  return 0 if ok else 1


if __name__ == '__main__':
  sys.exit(main())
