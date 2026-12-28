#!/usr/bin/env bash
# Compare the H3 writer against a baseline checkout. Use an isolated output tree.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(dirname -- "$here")
base=$(cd -- "${1:?provide the baseline OminiX-Ascend checkout}" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/h3-outputs.XXXXXXXX")
echo "Saving builds and clips under $work"
cd "$work"
mkdir old new
cp "$base/minimax_h3/h3_lanczos_sr.h" old/
cp "$root/minimax_h3/h3_lanczos_sr.h" new/
for kind in old new; do
    cp "$here/compare_h3_outputs.cpp" "$kind/"
    "${CXX:-c++}" -O3 -std=c++17 -pthread -fopenmp -I"$root/third_party" \
        "$kind/compare_h3_outputs.cpp" -o "$kind/check"
done
ffmpeg -hide_banner -loglevel error -y -f lavfi -i anullsrc=r=32000:cl=stereo -t 2.0 silence.wav
run_case() {
  local d=$1 n=$2 kind=$3
  mkdir -p "$d"
  cp silence.wav "$d/audio.wav"
  "$kind/check" "$d" "$n"
  ffprobe -hide_banner -loglevel error -select_streams v:0 -show_entries stream=nb_frames -of csv=p=0 "$d/video.mp4"|grep -x "$n"
}
for n in 1 5 48; do
  run_case "old/$n" "$n" old
  run_case "new/$n" "$n" new
  run_case "new/a b'\"\$&($n)" "$n" new
  for f in "old/$n/"*.png "old/$n/"*.mp4; do
    cmp "$f" "new/$n/${f##*/}"
    cmp "$f" "new/a b'\"\$&($n)/${f##*/}"
  done
done
mkdir -p new/no_audio new/no_encoder
if new/check new/no_audio 5; then
    echo 'Expected an error when the audio file is missing' >&2
    exit 2
fi
PATH="$PWD/new/no_encoder" new/check new/no_encoder 5
test -s new/no_encoder/storyboard.png
test ! -f new/no_encoder/video.mp4

echo OUTPUTS_OK
