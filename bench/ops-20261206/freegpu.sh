#!/bin/bash
g=$1
timeout 18 ssh -o BatchMode=yes -o ConnectTimeout=6 "$g" 'nvidia-smi --query-gpu=memory.used --format=csv,noheader|tr -d " MiB"|awk "\$1<2000"' 2>/dev/null | wc -l | tr -d ' '
