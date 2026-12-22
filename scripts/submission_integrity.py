"""Exercise auth, crypto round-trip, boundary matching and metadata with disposable data."""
import hashlib
import io
import json
import os
import secrets
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageCms
from PIL.TiffImagePlugin import IFDRational

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT = ROOT/"docs/final_audit"
checks = []

def check(name, result):
    checks.append(dict(name=name, ok=bool(result)))
    print("PASS" if result else "FAIL",name)

def main(tmp):
    for k in ("WALLET_PASSWORD","WALLET_SECRET_KEY","WALLET_COOKIE_SECURE"):
        os.environ.pop(k,None)
    os.environ.update(WALLET_DATA_DIR=str(tmp),WALLET_ANALYSIS_DIR=str(tmp/"analysis"),WALLET_FAISS_DIR=str(tmp/"faiss"))
    if os.name == "nt":
        powershell = shutil.which("pwsh.exe") or "powershell.exe"
        shell_env = {key: value for key, value in os.environ.items() if key.lower() != "psmodulepath"}
        protection = ROOT / "scripts/protect_wallet_storage.ps1"
        command = "& {\n" + protection.read_text(encoding="utf-8") + "\n} -DataDir $env:WALLET_DATA_DIR"
        subprocess.run([powershell, "-NoProfile", "-Command", command], check=True, env=shell_env)
    else:
        tmp.chmod(0o700)
    from app import app
    from wallet import auth, crypt, db, hashing, scan_core, forensics, runtime
    from wallet.config import MAX_UPLOAD_BYTES, VAULT_DIR
    from integrations.provenance import analyzer as prov
    if os.name == "nt":
        acl_check = """
        $rights = (Get-Acl -LiteralPath (Join-Path $env:WALLET_DATA_DIR 'app.db')).Access
        $actual = @($rights | ForEach-Object {$_.IdentityReference.Translate([Security.Principal.SecurityIdentifier]).Value})
        $expected = @([Security.Principal.WindowsIdentity]::GetCurrent().User.Value, 'S-1-5-18', 'S-1-5-32-544')
        if ($actual.Count -ne $expected.Count -or ($actual | Where-Object {$_ -notin $expected})) { exit 1 }
        """
        status = subprocess.run([powershell, "-NoProfile", "-Command", acl_check],
                                capture_output=True, env=shell_env).returncode
        check("SQLite database inherits private NTFS ACL", status == 0)
    else:
        check("SQLite database resides in owner-only directory", (tmp.stat().st_mode & 0o077) == 0)
    client = app.test_client()
    password = secrets.token_urlsafe(22)
    check("first visit needs setup",client.get("/").location=="/setup")
    check("unconfigured API denied",client.get("/api/scan/x/status").status_code==401)
    client.post("/setup",data=dict(password="abc",confirm="abc"))
    check("short password rejected",not auth.is_configured())
    response = client.post("/setup",data=dict(password=password,confirm=password))
    token = response.headers.get("Set-Cookie","")
    check("password configured, signed HTTP-only Lax cookie",auth.is_configured() and "HttpOnly" in token and "SameSite=Lax" in token)
    stored = (tmp/"auth.json").read_text()
    check("salted PBKDF2 password verification",password not in stored and "pbkdf2:sha256:600000" in stored and auth.verify_password(password) and not auth.verify_password("wrong"))
    client.post("/logout")
    client.post("/login",data=dict(password="wrong"))
    check("bad login and logged-out pages denied",all("/login" in (client.get(url).location or "") for url in ("/","/analysis","/audit","/benchmarks","/report/test/download","/image/test/thumb.png")))
    check("logged-out upload denied", "/login" in client.post("/upload").location)
    login = client.post("/login",data=dict(password=password,next="//example.org"))
    check("redirect stays local",login.location=="/" and client.get("/").status_code==200)
    with client.session_transaction() as s:
        s["login_at"]=time.time()-auth.SESSION_MAX_AGE_SECONDS-2
    check("absolute eight-hour expiry",client.get("/api/scan/x/status").status_code==401 and "/login" in client.get("/").location)
    client.post("/login",data=dict(password=password))
    def upload(data,name):
        return client.post("/upload",data={"image":(io.BytesIO(data),name)})
    def rows():
        con=db.connect()
        try:
            return [dict(r) for r in con.execute("select * from images")]
        finally:
            con.close()
    raw=(ROOT/"tests/fixtures/c2pa/valid_signed.jpg").read_bytes()
    upload(b"","empty.png")
    upload(b"bad","fake.jpg")
    upload(raw,"bad.txt")
    big=upload(raw+b"x"*MAX_UPLOAD_BYTES,"big.jpg")
    check("empty, malformed, extension and oversize rejected",len(rows())==0 and big.status_code in (302,413))
    upload(raw,"../test.jpg")
    upload(raw,"duplicate.jpg")
    check("duplicate rejected",len(rows())==1)
    row=rows()[0]
    path=Path(row["vault_path"])
    check("stored using vault ID within vault",path.resolve().parent==VAULT_DIR.resolve() and row["id"] in path.name and row["original_name"]=="test.jpg")
    check("Fernet original round trip",path.read_bytes()!=raw and crypt.read_encrypted(path)==raw)
    check("SHA-256 and 64-bit pHash",row["sha256"]==hashlib.sha256(raw).hexdigest() and len(row["phash"])==16 and int(row["phash"],16)==hashing.phash64(raw))
    check("artifact path outside directory denied",client.get("/analysis/"+row["id"]+"/artifact/..%2Fauth.json").status_code==404)
    for fmt in ("PNG","WEBP"):
        buff=io.BytesIO()
        Image.linear_gradient("L").save(buff,fmt)
        upload(buff.getvalue(),"tile."+fmt.lower())
    check("three unique IDs with UTC timestamps",len(set(r["id"] for r in rows() if r["created_at"].endswith("Z")))==3)
    p=tmp/"reference.jpg"
    p.write_bytes(raw)
    item=dict(index=0,path=str(p),source_key="surface",source_category="Surface web",source_ref="sample",candidate_kind="test")
    h=hashing.phash64(raw)
    def hits(bits,exact=False):
        return scan_core.scan_candidates([item],[row["sha256"] if exact else ""],[h^((1<<bits)-1)],60)["matches"]
    check("exact overrides distant hash",hits(64,True)[0]["exact_match"])
    check("60 percent rule, Hamming 25 accepted and 26 rejected",hashing.hamming(0,(1<<25)-1)==25 and hashing.similarity_percent(0,(1<<25)-1)==60.9375 and len(hits(25))==1 and not hits(26))
    check("dedup keeps strongest source reference",[x["exact_match"] for x in scan_core.deduplicate(hits(25)+hits(0,True))]==[True])
    client.post("/images/"+row["id"]+"/delete")
    check("deletion removes original and registration",not path.exists() and len(rows())==2 and client.get("/image/"+row["id"]+"/thumb.png").status_code==404)
    check("CUDA unavailable on CPU audit host",runtime.cuda_status()==dict(available=False,name="",note=runtime.CUDA_UNAVAILABLE))
    con=db.connect()
    chain=db.verify_audit(con)
    check("linked fields and intact chain",chain["ok"] and all(all(r[k] for k in ("prev_hash","record_hash","ts","actor","action","payload")) for r in db.audit_records(con)))
    db.tamper_for_demo(con)
    check("temporary database tamper detected",not db.verify_audit(con)["ok"])
    db.undo_tamper_demo(con)
    check("chain restored, original records retained",db.verify_audit(con)["ok"] and db.verify_audit(con)["records"]>=chain["records"])
    con.close()
    img=Image.new("RGB",(80,60))
    ex=Image.Exif()
    ex.update({271:"Test",272:"Mock Cam",305:"Photoshop",0x8769:{36867:"2099:01:01 00:00:00"},0x8825:{1:"N",2:(IFDRational(0),IFDRational(0),IFDRational(0))}})
    profile=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    xmp=b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><item>Fixture</item></x:xmpmeta>'
    img.save(p,exif=ex,icc_profile=profile,xmp=xmp,comment=b"test")
    meta=forensics.extract(p)
    m=prov._metadata(p.read_bytes(),Image.open(p))
    check("EXIF make, model, software, nested timestamp",meta["camera_make"]=="Test" and meta["camera_model"]=="Mock Cam" and meta["software"]=="Photoshop" and meta["datetime_original"].startswith("2099"))
    check("future timestamp flagged","inconsistent" in str(meta["flags"]))
    check("GPS presence without coordinates",meta["gps_present"] and "GPSInfo" not in meta["raw_tags"] and "withheld" in m["exif"].get("GPSInfo",""))
    check("ICC, XMP and JPEG comment",m["icc_profile"]["size_bytes"]==len(profile) and "Fixture" in str(m["xmp"]) and m["jpeg_comment"]=="test")
    thumb=io.BytesIO()
    img.resize((8,6)).save(thumb,"JPEG")
    tiff=b"II"+struct.pack("<HIHIH",42,8,0,14,2)+struct.pack("<HHIIHHIII",513,4,1,44,514,4,1,len(thumb.getvalue()),0)
    img.save(p,exif=b"Exif\0\0"+tiff+thumb.getvalue())
    thumb_meta=prov._metadata(p.read_bytes(),Image.open(p))["embedded_thumbnail"]
    check("thumbnail IFD offset and length",thumb_meta==dict(present=True,offset=44,length=len(thumb.getvalue())))
    for file in sorted((ROOT/"tests/fixtures/c2pa").glob("*.jpg")):
        c=prov._c2pa(file.read_bytes(),Image.open(file),tmp)
        if file.stem=="no_manifest":
            ok=not c["present"]
        elif file.stem=="expired_certificate":
            ok=c["certificate_expired"] and c["valid"] is False
        elif file.stem=="tampered_after_signing":
            ok=c["signature_valid"] and c["content_hash_valid"] is False
        else:
            ok=c["signature_valid"] and c["content_hash_valid"] and c["signing_credential_trusted"] is False
        check("C2PA "+file.stem,ok)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"integrity.json").write_text(json.dumps(checks,indent=2))
    return int(any(not c["ok"] for c in checks))

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        sys.exit(main(Path(td)))
