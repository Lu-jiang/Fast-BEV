#!/bin/bash
# 在有外网的机器上执行一次，将权重放到 CPFS，供 DLC 离线训练使用。

set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${ROOT}/pretrained_models/resnet18-f37072fd.pth"
URL="https://download.pytorch.org/models/resnet18-f37072fd.pth"

mkdir -p "${ROOT}/pretrained_models"
if [ -f "${OUT}" ]; then
    echo "Already exists: ${OUT}"
    ls -lh "${OUT}"
    exit 0
fi

echo "Downloading ResNet18 pretrained weights to ${OUT} ..."
wget -c "${URL}" -O "${OUT}.tmp" || curl -L "${URL}" -o "${OUT}.tmp"
mv "${OUT}.tmp" "${OUT}"
ls -lh "${OUT}"
echo "Done. DLC 训练前请确认 CPFS 上存在该文件。"
