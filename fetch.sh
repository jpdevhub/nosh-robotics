#!/usr/bin/env bash
set -eu
if [ ! -d data/train ]; then
  curl -fLsS 'https://drive.usercontent.google.com/download?id=1a58rACcCFnaj0ZiDoNyGbDWXunRyWziv&export=download&confirm=t' -o dataset.zip
  echo 'c2c2aca6407a72b065f0dff0b801c352acdb50eb843915396237cafcf8d7485a  dataset.zip' | shasum -a 256 -c -
  unzip -oq dataset.zip -d data
fi
for name in vision_encoder_quantized prompt_encoder_mask_decoder_quantized; do
  if [ ! -f "$name.onnx" ]; then
    curl -fLsS "https://huggingface.co/Xenova/slimsam-77-uniform/resolve/main/onnx/$name.onnx" -o "$name.onnx"
  fi
done
shasum -a 256 -c weights.sha256
