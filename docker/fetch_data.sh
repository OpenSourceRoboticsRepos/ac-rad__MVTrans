#!/bin/bash
# Download the Syn-TODD test split (2.05 GB zip) and a released MVTrans checkpoint
# (0.58 GB each) from Borealis Dataverse (doi:10.5683/SP3/LQKTXE) into <dest>.
# Usage: docker/fetch_data.sh <dest> [views: 2|3|5, default 2]
set -euo pipefail
dest=${1:?usage: fetch_data.sh <dest> [views]}
views=${2:-2}
api=https://borealisdata.ca/api/access/datafile
case $views in
  2) ckpt_id=632196; ckpt='views=2-epoch=112-step=411998.ckpt';;
  3) ckpt_id=632197; ckpt='views=3-epoch=117-step=645224.ckpt';;
  5) ckpt_id=632195; ckpt='views=5-epoch=100-step=734169.ckpt';;
  *) echo "views must be 2, 3 or 5" >&2; exit 1;;
esac
mkdir -p "$dest"
cd "$dest"
[ -f "$ckpt" ] || curl -fL --retry 5 -o "$ckpt" "$api/$ckpt_id"
if [ ! -d synthetic_dataset_test_pkl ]; then
  [ -f synthetic_dataset_test_pkl.zip ] || curl -fL --retry 5 -o synthetic_dataset_test_pkl.zip "$api/474675"
  unzip -q synthetic_dataset_test_pkl.zip
fi
echo "checkpoint: $dest/$ckpt"
echo "test split: $(find "$dest" -name '*.json' -path '*test*' -printf '%h\n' | head -1)"
