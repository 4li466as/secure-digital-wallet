"""Pinned local CPU adapters used to compare research checkpoints."""
from __future__ import annotations

from pathlib import Path
import hashlib

import numpy as np
from PIL import Image

MODELS = {
    "openfake": ("s-gehring/detectra-openfake", "c84565e5bf8969d95908e12844f551e77ae87105",
                 "model.onnx", "README.md"),
    "detectra": ("TensorFold/detectra-v1", "2bbc31161daa46932e05ee6f96e7016ee817bbde", "model.onnx", "README.md"),
    "tamarillo_small": ("Tamarillo/ai-image-forensics-guard-small", "83d030b741f9f4ad8a0e1414498d6b4bbce995ac",
                        "onnx/model.onnx", "preprocessor_config.json"),
    "resnet6": ("Deckard618/imdet", "17e493fd263f9195999d01dde1eee78ea8956638",
                "resnet50-6ch/model.onnx", "README.md"),
    "pe_tiny": ("Deckard618/imdet", "17e493fd263f9195999d01dde1eee78ea8956638",
                "pe_tiny/model.onnx", "README.md"),
}


def hash_asset(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def center_resize(image, shortest, crop):
    width, height = image.size
    scaled = (int(shortest * width / min(width, height)), int(shortest * height / min(width, height)))
    resized = image.resize(scaled, Image.Resampling.BILINEAR)
    left, top = (scaled[0] - crop) // 2, (scaled[1] - crop) // 2
    return np.asarray(resized.crop((left, top, left + crop, top + crop)), dtype=np.float32) / 255


def six_channels(image):
    import cv2

    pixels = np.asarray(image.resize((224, 224), Image.Resampling.BICUBIC))
    luminance = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    saturation = cv2.cvtColor(pixels, cv2.COLOR_RGB2HSV)[:, :, 1].astype(np.float32) / 255
    mask = np.full((5, 5), -1 / 16, dtype=np.float32)
    mask[1:4, 1:4] = 2 / 16
    mask[2, 2] = 8 / 16
    residual = np.clip(cv2.filter2D(luminance, -1, mask, borderType=cv2.BORDER_CONSTANT) + 0.5, 0, 1)
    spectrum = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(luminance))))
    frequency = (spectrum - spectrum.min()) / (np.ptp(spectrum) + 1e-8)
    return np.dstack((pixels / 255, saturation, residual, frequency))


class OnnxDetector:
    def __init__(self, name, directory=None):
        import onnxruntime as ort

        repo, revision, artifact, metadata = MODELS[name]
        if directory is None:
            from huggingface_hub import hf_hub_download

            directory = Path(hf_hub_download(repo, metadata, revision=revision, local_files_only=True)).parent
        directory = Path(directory)
        path = directory / artifact
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.model = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.input_name = self.model.get_inputs()[0].name
        self.name = name
        self.processor = None
        if name == "tamarillo_small":
            from transformers import ViTImageProcessor

            self.processor = ViTImageProcessor.from_pretrained(directory, local_files_only=True)
        self.provenance = dict(repo=repo, revision=revision, artifact=artifact, sha256=hash_asset(path),
                               bytes=path.stat().st_size, input_shape=self.model.get_inputs()[0].shape)

    def input_pixels(self, image):
        image = image.convert("RGB")
        if self.processor is not None:
            return self.processor(image, return_tensors="np")["pixel_values"]
        if self.name == "resnet6":
            values = six_channels(image)
        elif self.name == "pe_tiny":
            values = center_resize(image, 256, 256)
        else:
            values = center_resize(image, 440, 384)
            values = (values - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
        return np.ascontiguousarray(values.transpose(2, 0, 1)[None], dtype=np.float32)

    def predict(self, image):
        pixels = self.input_pixels(image)
        logits = self.model.run(None, {self.input_name: pixels})[0].reshape(-1)
        expected = 1 if self.name in {"detectra", "openfake"} else 2
        if logits.size != expected or not np.isfinite(logits).all():
            raise ValueError("The detector did not produce the expected finite logits.")
        logit = float(logits[0]) if expected == 1 else float(logits[0]) - float(logits[1])
        return float(np.exp(-np.logaddexp(0.0, -logit))), {"logit": logit, "model_logits": logits.tolist()}
