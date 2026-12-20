#!/usr/bin/env bash
# Download the three Indy sessions of the NeuroBench primate-reaching benchmark (O'Doherty et al., Zenodo record 583331,
# CC-BY 4.0; about 1.5 GB) into data/raw/ and check them against the MD5 sums published by Zenodo.
# Usage: data/download.sh
set -euo pipefail
usage() {          # <exit status>
  cat << 'EOF'
usage: data/download.sh
Downloads the three sessions (about 1.5 GB) into data/raw/ and checks their MD5 sums.
EOF
  exit "$1"
}
case "${1:-}" in -h|--help) usage 0 ;; esac
[[ $# -eq 0 ]] || usage 2
cd "$(dirname "$0")"
mkdir -p raw
declare -A MD5=(
  [indy_20160622_01]=c33d5fff31320d709d23fe445561fb6e
  [indy_20160630_01]=197413a5339630ea926cbd22b8b43338
  [indy_20170131_02]=2790b1c869564afaa7772dbf9e42d784
)
for f in indy_20160622_01 indy_20160630_01 indy_20170131_02; do
  if [[ ! -f "raw/$f.mat" ]]; then
    curl -fL --retry 3 -o "raw/$f.mat.part" "https://zenodo.org/record/583331/files/$f.mat?download=1"
    mv "raw/$f.mat.part" "raw/$f.mat"
  fi
  sum=$(md5sum "raw/$f.mat" | cut -d' ' -f1)
  [[ "$sum" == "${MD5[$f]}" ]] ||
    { echo "raw/$f.mat: MD5 $sum differs from Zenodo's ${MD5[$f]}; delete it and rerun"; exit 1; }
  echo "raw/$f.mat: MD5 ok"
done
