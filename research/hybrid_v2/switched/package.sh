#!/bin/bash
# Copy a completed run to a fresh evidence directory, preserving existing results.
set -eu
cd "$(dirname "$0")/../../.."
run=runs/hybrid_v2/switched-001
dst=research/hybrid_v2/switched/evidence
copy_records() {
    local folder=$1
    shift
    mkdir -p "$folder"
    for file in "$@"; do
        if test -f "$folder/${file##*/}"; then
            cmp "$file" "$folder/${file##*/}"
        else
            cp "$file" "$folder/"
        fi
    done
}
copy_records "$dst" "$run"/{plan,complete,results,scan-plan,scan,terms,timing,response,dynamics,md-*,fold-*,model-*}.json
copy_records "$dst/ordered" "$run"/ordered/{plan,results,scan,expanded-plan,expanded,sensitivity,dynamics,md-*,fold-*,model-*}.json
PYTHONPATH="$PWD/research:$PWD/src" .venv/bin/python -m hybrid_v2.switched.report
