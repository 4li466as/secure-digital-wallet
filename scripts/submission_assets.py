"""Inventory CPU assets, verify pinned detector bytes and run the optional PE-Tiny probe."""
import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
from pathlib import Path
import sys
import time
import platform

from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from integrations.ai_detector_candidates import OnnxDetector
from integrations.community_forensics.detector import ASSETS
from integrations import detectra,detectra_openfake

OUT=ROOT/"docs/final_audit"
def main():
    versions={"Python":platform.python_version(),"OS":platform.platform()}
    for package in ("flask numpy pillow cryptography mpi4py faiss-cpu onnxruntime opencv-python-headless insightface google-cloud-vision c2pa-python defusedxml torch torchvision efficientnet_pytorch transformers easyocr openai-clip requests beautifulsoup4 playwright numba waitress").split():
        try:
            versions[package]=version(package)
        except PackageNotFoundError:
            versions[package]=None
    inventory={}
    def add(p,label,expected=None):
        if not p.is_file():
            inventory[label]=None
            return
        with p.open("rb") as f:
            digest=hashlib.file_digest(f,"sha256").hexdigest()
        if expected and digest!=expected:
            raise ValueError(f"Unexpected checkpoint for {label}")
        inventory[label]=dict(sha256=digest,bytes=p.stat().st_size)
    models=ROOT/"data/models"
    for name,expected in {**{"community_forensics/"+f:v for f,v in ASSETS.items()},
            "detectra/model.onnx":detectra.SHA256,"detectra_openfake/model.onnx":detectra_openfake.SHA256,
            "universalfakedetect/fc_weights.pth":"477100745713bcc957beb2b40859536859b6483fd6301b3b9293151b194c7847",
            "CAT_full_v2.pth.tar":None,"FFraw.tar":None,"insightface/models/buffalo_l/det_10g.onnx":None,
            "torch_cache/hub/checkpoints/resnet18-f37072fd.pth":None}.items():
        add(models/name,"data/models/"+name,expected)
    for name in ("craft_mlt_25k.pth","english_g2.pth"):
        add(Path.home()/".EasyOCR/model"/name,"EasyOCR/"+name)
    from huggingface_hub import hf_hub_download
    clip="32bd64288804d66eefd0ccbe215aa642df71cc41"
    try:
        add(Path(hf_hub_download("openai/clip-vit-large-patch14","model.safetensors",revision=clip,local_files_only=True)),"CLIP/"+clip+"/model.safetensors")
    except OSError:
        inventory["CLIP"]=None
    try:
        pe=OnnxDetector("pe_tiny")
    except OSError:
        test=None
    else:
        with Image.open(ROOT/"docs/ai_detection_improvement/images/final_166.jpg") as im:
            start=time.perf_counter()
            score,_=pe.predict(im)
            test={"model":pe.provenance,"input":"final_166","score":score,"ms":1000*(time.perf_counter()-start),"device":"cpu"}
    print(test)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"assets.json").write_text(json.dumps(dict(versions=versions,files=inventory,pe_tiny=test),indent=2))

if __name__=="__main__":
    main()
