#!/bin/bash
g=$1
timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=6 "$g" 'docker ps --format "{{.Names}}|{{.Image}}|{{.Status}}" 2>/dev/null | grep -vE "gpustack-worker|gpustack-server|pause"' 2>/dev/null | sed "s/^/$g|/"
