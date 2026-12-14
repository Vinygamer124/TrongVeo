#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -d work/release ]; then
  NAME=$(python -c "import yaml;print(yaml.safe_load(open('config.yaml'))['name'])")
  gh release create "model-${GITHUB_RUN_NUMBER}-${GITHUB_RUN_ATTEMPT}" work/release/* \
    -t "$NAME build ${GITHUB_RUN_NUMBER}" -F work/report/report.txt
fi
[ -n "${GITHUB_STEP_SUMMARY:-}" ] && { echo '```'; cat work/report/report.txt; echo '```'; } >> "$GITHUB_STEP_SUMMARY"
