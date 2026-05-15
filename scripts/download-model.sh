#!/usr/bin/env sh
set -eu

mkdir -p models

if [ -f models/u2net.onnx ]; then
  echo "models/u2net.onnx already exists"
else
  curl -L \
    https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx \
    -o models/u2net.onnx
fi
