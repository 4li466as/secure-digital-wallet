"""Check source identity and decoded-pixel similarity independently of model scores."""
from collections import Counter
import json
from pathlib import Path
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.fetch_ai_improvement_dataset import normalized_prompt, previous_images
from scripts.score_flux import OUT, records, hash_asset
from wallet.hashing import phash64


def check():
    prior, known, fingerprints = previous_images()
    prompts = {normalized_prompt(r["prompt"]) for r in prior if r.get("prompt")}
    ids = {r.get("source_item") or r["id"] for r in prior}
    for r in prior:
        if r.get("dataset_source_sha256"):
            known.add(r["dataset_source_sha256"])
    result = {"prior_unique_hashes": len(known), "phash_distance": 4,
              "excluded_crops": ["people_009", "people_011", "people_016", "people_027", "people_030"]}
    for split in ("final", "validation", "replication"):
        data = records(split)
        if split != "final":
            data += records(split + "_people")
        matches = []
        closest = 64
        for row in data:
            path = ROOT / row["path"]
            if hash_asset(path) != row["sha256"]:
                raise ValueError(f"Image changed {row['id']}")
            with Image.open(path) as image:
                fingerprint = phash64(image)
                if fingerprint != row["phash"]:
                    raise ValueError(f"Wrong fingerprint {row['id']}")
            distance = min((fingerprint ^ other).bit_count() for other in fingerprints)
            closest = min(distance, closest)
            digests = {row["sha256"]}
            if row.get("original_sha256"):
                digests.add(row["original_sha256"])
            prompt = normalized_prompt(row.get("prompt"))
            flags = dict(digest=bool(known & digests), source=row["source_id"] in ids,
                         phash=distance <= 4, prompt=prompt in prompts)
            if any(flags.values()):
                matches.append(dict(id=row["id"], **flags))
            known.update(digests)
            fingerprints.append(fingerprint)
            ids.add(row["source_id"])
            if prompt:
                prompts.add(prompt)
        result[split] = dict(n=len(data), minimum_distance=closest, matches=matches,
                             sources=Counter(r["source_model"] for r in data),
                             formats=Counter(r["format"] for r in data),
                             flux_sizes=Counter("x".join(map(str, r["dimensions"])) for r in data
                                                if r["generator"] == "FLUX"))
        print(split, len(data), closest, matches[:6])
    (OUT / "separation.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    check()
