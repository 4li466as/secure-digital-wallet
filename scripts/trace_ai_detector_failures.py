"""Trace production RGB decoding, crops, tensors, logits and missed cases."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from integrations.community_forensics import detector
from scripts.benchmark_ai_detection import OUT as OLD, AUDIT, Baseline, sha256


def main():
    import torch

    torch.set_num_threads(4)
    app_head = Baseline(False)
    native_head = Baseline.__new__(Baseline)
    native_head.__dict__.update(app_head.__dict__)
    from torchvision.transforms import CenterCrop, Compose, Normalize, ToTensor

    processor = app_head.processor.image_processor
    native_head.pixel_transform = Compose([
        CenterCrop(224), ToTensor(), Normalize(processor.image_mean, processor.image_std),
    ])
    old = json.loads((OLD / "test_community.json").read_text(encoding="utf-8"))
    misses = [r for r in old["rows"] if r["truth"] and r["probability"] < .5]
    source = json.loads((AUDIT / "dataset.json").read_text(encoding="utf-8"))
    dalle = next(dict(r, path=(AUDIT / "images" / r["filename"]).relative_to(ROOT).as_posix())
                 for r in source if r["id"] == "ai_003")
    out = []
    ufd_scores = {r["id"]: r for r in json.loads((OLD / "test_ufd.json").read_text(encoding="utf-8"))["rows"]}
    cf_processor, session = detector._ready()
    for row in [dalle, *misses]:
        path = ROOT / row["path"]
        assert sha256(path) == row["sha256"]
        with Image.open(path) as image:
            meta = dict(id=row["id"], sha256=row["sha256"], format=image.format, mode=image.mode,
                        size=image.size, orientation=image.getexif().get(274))
            rgb = image.convert("RGB")
        meta["decoded_rgb_center"] = rgb.getpixel((rgb.width // 2, rgb.height // 2))
        proc = cf_processor.preprocess(rgb, return_tensors="np")["pixel_values"]
        logits = session.run(None, {"pixel_values": proc})[0]
        fullsquare = np.asarray(rgb.resize((384, 384), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
        fullsquare = (fullsquare - np.array(cf_processor.image_mean)) / np.array(cf_processor.image_std)
        alternative = session.run(None, {
            "pixel_values": np.ascontiguousarray(fullsquare.transpose(2, 0, 1)[None], np.float32)
        })[0].item()
        logit = logits.item()
        meta["community"] = dict(shape=proc.shape, tensor_dtype=str(proc.dtype),
                                 normalized_channel_means=proc[0].mean(axis=(1, 2)).tolist(),
                                 logit=logit, score=float(np.exp(-np.logaddexp(0, -logit))),
                                 upright_short_edge=440, crop=384, square_resize_logit=alternative)
        if row["id"] in ufd_scores:
            result = ufd_scores[row["id"]]
            meta["ufd"] = dict(score=result["probability"], logit=result["logit"],
                               projection_max_error=result["projection_max_error"], original_benchmark=True)
        else:
            original_score, details = app_head.predict(rgb)
            native_score, native_details = native_head.predict(rgb)
            meta["ufd"] = dict(score=original_score, native_crop_score=native_score,
                               native_crop_logit=native_details["logit"], **details)
        out.append(meta)
    target = ROOT / "docs/ai_detection_improvement/detector_traces.json"
    target.write_text(json.dumps(dict(community_processor=cf_processor.to_dict(),
                                      ufd_checkpoint=app_head.provenance, images=out), indent=2), encoding="utf-8")
    print("Traced", len(out), "original images")


if __name__ == "__main__":
    main()
