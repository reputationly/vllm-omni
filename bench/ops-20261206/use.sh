#!/bin/bash
g=$1
timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=6 "$g" 'nvidia-smi --query-gpu=memory.used --format=csv,noheader|tr -d " MiB"|awk "{if(\$1>2000)u++; else i++} END{print (u+0)\" \"(i+0)}"' 2>/dev/null || echo "NA NA"
