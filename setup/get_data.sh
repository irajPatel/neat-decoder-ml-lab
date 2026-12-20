#!/usr/bin/env bash
# Get the recordings and make the three data folders. Works on a laptop and in Google Colab.
#   setup/get_data.sh                      download from Zenodo (1.5 GB, a few minutes), then prepare (about 1 minute)
#   setup/get_data.sh --from <challenge>   copy data/prepared from a local clone of the NEAT challenge repository
# Result (data/ is not in git):
#   data/prepared   all blocks with labels       -> scoring only
#   data/sandbox    test block hidden            -> final training, exactly what the judges train on
#   data/trainonly  validation and test hidden   -> fair experiments (choose settings without seeing validation)
# Data: O'Doherty et al., Zenodo 583331, CC-BY 4.0. The preparation scripts are the NEAT organisers' (Apache-2.0).
set -euo pipefail
R="$(cd "$(dirname "$0")/.." && pwd)"; PY="${PY:-python3}"; D="$R/data"; mkdir -p "$D"
S="indy_20160622_01 indy_20160630_01 indy_20170131_02"
if [[ "${1:-}" == "--from" ]]; then
  mkdir -p "$D/prepared"; cp "${2:?--from <challenge repo>}"/data/prepared/indy_*.npz "$D/prepared/"
else
  declare -A MD5=([indy_20160622_01]=c33d5fff31320d709d23fe445561fb6e [indy_20160630_01]=197413a5339630ea926cbd22b8b43338
                  [indy_20170131_02]=2790b1c869564afaa7772dbf9e42d784)
  mkdir -p "$D/raw"
  for s in $S; do
    [[ -f "$D/prepared/$s.npz" ]] && continue
    if [[ ! -f "$D/raw/$s.mat" ]]; then
      curl -fL --retry 3 -o "$D/raw/$s.mat.part" "https://zenodo.org/record/583331/files/$s.mat?download=1"
      mv "$D/raw/$s.mat.part" "$D/raw/$s.mat"
    fi
    [[ "$(md5sum "$D/raw/$s.mat" | cut -d' ' -f1)" == "${MD5[$s]}" ]] || { echo "$s.mat: bad MD5, delete it and rerun"; exit 1; }
    "$PY" "$R/data_tools/prepare_data.py" "$D/raw/$s.mat" --out "$D/prepared"
  done
  echo "You may delete data/raw (1.5 GB) now."
fi
for s in $S; do "$PY" "$R/data_tools/make_sandbox.py" "$D/prepared/$s.npz" -o "$D/sandbox/$s.npz"; done
"$PY" "$R/data_tools/make_trainonly.py" "$D/sandbox" "$D/trainonly"
"$PY" "$R/setup/check_env.py"
