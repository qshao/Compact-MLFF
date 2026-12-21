#!/bin/bash
set -eu
log=$1; shift
exec >> "$log.log" 2>&1
exec 9>> "$log.lock"
flock -n 9 || exit 73
if [[ -e "$log.exit" ]]; then echo "Choose a new service name"; exit 73; fi
trap 'echo "$?" > "$log.exit"' EXIT
date
echo "Detached service PID $$"
"$@"
date
