#!/bin/bash
# Monitor GPU memory usage and processes every 3 seconds
while true; do
    echo "=== $(date '+%H:%M:%S') ==="
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader 2>/dev/null | head -20
    echo "---"
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | grep -E "^[4-7],"
    echo ""
    sleep 3
done
