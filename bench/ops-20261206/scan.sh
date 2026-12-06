#!/bin/bash
g=$1
o=$(timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=6 "$g" 'docker ps --format "{{.Names}}" 2>/dev/null | grep -vE "gpustack-worker|gpustack-server|pause" | tr "\n" ","' 2>/dev/null)
echo "$g|${o:-CLEAN}"
