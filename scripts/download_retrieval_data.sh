#!/usr/bin/env bash
# Download one IPC=20 distilled experiment and the matching retrieval test set.
set -euo pipefail
dataset="${1:-VGG_subset}"
experiment="${2:-0}"
data_dir="${3:-data}"
case "$experiment" in 0|1|2) ;; *) echo "Experiment must be 0, 1, or 2" >&2; exit 1;; esac
case "$dataset" in
  VGG_subset) archive="VGG_subset_ipc20"; subset="vgg_subset_5_per_class.pt";;
  AVE) archive="ave_ipc20"; subset="ave_5_per_class.pt";;
  VGG) archive="vgg_ipc20"; subset="vgg_5_per_class.pt";;
  *) echo "Dataset must be VGG_subset, AVE, or VGG; MUSIC-21 retrieval data are unavailable" >&2; exit 1;;
esac
base="https://huggingface.co/datasets/sakshamsingh1/AVDD_data/resolve/main"
syn_dir="$data_dir/syn_data/$archive"
mkdir -p "$syn_dir" "$data_dir/retrieval_data"
if [[ ! -f "$syn_dir/exp_${experiment}_audSyn_5000.pth" || ! -f "$syn_dir/exp_${experiment}_imgSyn_5000.pth" ]]; then
  wget -c "$base/syn_data/$archive.zip" -O "$syn_dir/$archive.zip"
  unzip -jo "$syn_dir/$archive.zip" \
    "$archive/exp_${experiment}_audSyn_5000.pth" \
    "$archive/exp_${experiment}_imgSyn_5000.pth" -d "$syn_dir"
  rm "$syn_dir/$archive.zip"
fi
wget -c "$base/retrieval_data/$subset" -O "$data_dir/retrieval_data/$subset"
