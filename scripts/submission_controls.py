"""Optical text and controlled copy/paste comparison on CPU."""
import io
import json
from pathlib import Path
import sys
import tempfile
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from integrations.ocr import engine
from integrations.catnet import localizer

def main():
    out={}
    with tempfile.TemporaryDirectory() as tmp:
        img=Image.new("RGB",(550,130),"white")
        ImageDraw.Draw(img).text((25,20),"WALLET 426",fill="black",font=ImageFont.truetype("arial.ttf",70))
        o=engine.component(img)
        out["ocr"]={"state":o["state"],"text":o["data"].get("text"),"ms":o["elapsed_ms"]}
        original=Image.open(ROOT/"tests/fixtures/face_wikimedia_audrey_hepburn.jpg").convert("RGB")
        original.thumbnail((520,520))
        edit=original.copy()
        edit.paste(original.crop((100,80,180,160)),(230,175))
        for name,image in [("resized_portrait",original),("pasted_80px_square",edit)]:
            buf=io.BytesIO()
            image.save(buf,format="JPEG",quality=90)
            raw=buf.getvalue()
            r=localizer.localize(raw,Image.open(io.BytesIO(raw)).convert("RGB"),Path(tmp))
            out[name]={"state":r["state"],"ms":r["elapsed_ms"],"peak":r["data"].get("max_probability"),"mean":r["data"].get("mean_probability")}
        print(out)
        (ROOT/"docs/final_audit/controls.json").write_text(json.dumps(out,indent=2))

if __name__=="__main__":
    main()
