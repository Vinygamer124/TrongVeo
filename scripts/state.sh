#!/usr/bin/env bash
# Lưu/khôi phục tiến trình trong GitHub Release "training-state" (không hết hạn như artifact).
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=training-state
mkdir -p work/teacher
case "$1" in
  pull)
    if gh release view $TAG >/dev/null 2>&1; then
      assets=$(gh release view $TAG --json assets -q '.assets[].name')
      for f in state.pt best.json; do
        if grep -qx "$f" <<<"$assets"; then gh release download $TAG -p "$f" -D work --clobber; fi
      done
      # teacher được ghim trong release để mọi lần train dùng đúng một bản
      for f in $(grep -E '^teacher__' <<<"$assets" || true); do
        gh release download $TAG -p "$f" -O "work/teacher/${f#teacher__}" --clobber
      done
    fi ;;
  push)
    gh release view $TAG >/dev/null 2>&1 || gh release create $TAG --prerelease --latest=false -t "Training state" -n "Checkpoint tự động. CC BY-NC-SA 4.0."
    for f in work/state.pt work/best.json; do
      if [ -f "$f" ]; then gh release upload $TAG "$f" --clobber; fi
    done
    for f in work/teacher/*; do
      cp "$f" "work/teacher__$(basename "$f")"; gh release upload $TAG "work/teacher__$(basename "$f")" --clobber
    done ;;
esac
