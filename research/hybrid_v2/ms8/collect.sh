#!/bin/bash
set -eu
cd "$(dirname "$0")/../../.."
base="$PWD/runs/hybrid_v2/ms8-prospective-001"
mkdir -p "$base/logs"
systemd-run --user --unit=ms8-collect --property=Type=exec --property=RemainAfterExit=yes \
 --property=Restart=on-failure --property=RestartSec=90 --property=StartLimitIntervalSec=3600 --property=StartLimitBurst=3 \
 --property=StandardError=inherit --property=StandardOutput=append:"$base/logs/collect.log" --working-directory="$PWD" \
 /usr/bin/env PYTHONPATH="$PWD/src:$PWD/research" CUDA_VISIBLE_DEVICES="" "$PWD/.venv/bin/python" -u -m hybrid_v2.ms8.collect
