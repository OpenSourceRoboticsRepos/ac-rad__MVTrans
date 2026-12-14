"""Write <views>_<samples>.json multi-view groupings for a Syn-TODD pickle split.

The test split on Borealis ships only 2_43.json (2-view groups). This reproduces the
'neighbour' mode of dataloaders/group_multiview.py (anchor view not parallel to the table,
support views sampled among its grid neighbours) for other view counts.
Usage: python docker/make_groups.py <split_dir> <views> [samples=43] [reduction=2] [seed=10]
"""
import glob
import json
import os
import random
import sys
from collections import defaultdict

from dataloaders import group_multiview


def main():
  root = sys.argv[1]
  views = int(sys.argv[2])
  samples = int(sys.argv[3]) if len(sys.argv) > 3 else 43
  reduction = int(sys.argv[4]) if len(sys.argv) > 4 else 2
  random.seed(int(sys.argv[5]) if len(sys.argv) > 5 else 10)
  scenes = defaultdict(list)
  for p in sorted(glob.glob(os.path.join(root, '*.pickle.zstd')),
                  key=lambda x: int(os.path.basename(x).split('.')[0])):
    scenes[int(int(os.path.basename(p).split('.')[0]) / 100)].append(p)
  data, skipped = [], 0
  for scene, paths in scenes.items():
    for _ in range(int(len(paths) / reduction)):
      cam_num = 43
      while cam_num > 42:
        anchor = random.choice(paths)
        cam_num = int(os.path.basename(anchor).split('.')[0]) % 100
      combo = group_multiview.get_neighbours(anchor, num_multiview=views, scene_num=scene,
                                             scene_paths_list=paths)
      if combo:
        data.append(combo)
      else:
        skipped += 1
  out = os.path.join(root, f'{views}_{samples}.json')
  with open(out, 'w') as fh:
    json.dump({'data': data, 'num_multiview': views, 'num_samples': samples}, fh)
  print(f'{out}: {len(data)} groups, {skipped} skipped')


if __name__ == '__main__':
  main()
