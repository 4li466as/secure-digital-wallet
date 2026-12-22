"""Reproduce decision counts from archived detector outputs. No training or tuning."""
import csv
import hashlib
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/"docs/final_audit"
from analysis.ai_ensemble import CALIBRATED_RULE, CAMERA_OPENFAKE_MAX, CAMERA_BASE_MAX, evaluate
from integrations.detectra_openfake import THRESHOLD
from wallet.db import GENESIS_HASH

def sha(data):
    return hashlib.sha256(data).hexdigest()

def measurements():
    cohorts={}
    seen=set()
    for name in ("validation","final","replication"):
        with (ROOT/f"docs/flux_detection/predictions_{name}.csv").open(encoding="utf-8-sig") as f:
            rows=list(csv.DictReader(f))
        counts=Counter()
        groups={}
        for row in rows:
            assert row["sha256"] not in seen
            seen.add(row["sha256"])
            truth=row["label"]=="ai"
            score=evaluate(tuple(float(row[k]) for k in ("ufd","community","detectra")),CALIBRATED_RULE)["score"]
            assert abs(float(row["baseline"])-score)<1e-8
            value=float(row["openfake"])
            positive=score>=CALIBRATED_RULE["threshold"] or value>=THRESHOLD
            camera=score<CAMERA_BASE_MAX and value<CAMERA_OPENFAKE_MAX
            verdict="Likely AI-generated" if positive else ("Likely camera photograph" if camera else "Inconclusive")
            assert verdict==row["verdict"] and str(positive)==row["extension_alert"]
            counts[("TP" if positive else "FN") if truth else ("FP" if positive else "TN")]+=1
            counts["inconclusive"]+=int(verdict=="Inconclusive")
            if truth:
                for key in set((row["generator"],row["source_model"])):
                    group=groups.setdefault(key,[0,0])
                    group[0]+=int(positive)
                    group[1]+=1
        tp,tn,fp,fn=[counts[k] for k in ("TP","TN","FP","FN")]
        cohorts[name]=dict(n=len(rows),counts=dict(counts),by_generator_and_model=groups,
            accuracy=(tp+tn)/len(rows),precision=tp/(tp+fp),recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),fpr=fp/(tn+fp),fnr=fn/(tp+fn))
    return cohorts

def verify(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        names=set(z.namelist())
        assert len(names)==len(z.namelist())
        sums=z.read("SHA256SUMS.txt").decode().splitlines()
        listed=set()
        for line in sums:
            h,name=line.split("  ",1)
            assert sha(z.read(name))==h and name not in listed
            listed.add(name)
        assert listed==names-{"SHA256SUMS.txt"}
        manifest=json.loads(z.read("manifest.json"))
        rows=json.loads(z.read("audit_chain.json"))
        prev=GENESIS_HASH
        for r in rows:
            assert prev==r["prev_hash"]
            prev=sha("|".join(r[k] for k in ("prev_hash","ts","actor","action","payload")).encode())
            assert prev==r["record_hash"]
        assert prev==manifest["audit_head"]
        refs=[]
        for item in manifest["results"]:
            if item["status"]=="match":
                h=sha(z.read(item["evidence_file"]))
                assert h==item["candidate_sha256"]==item["evidence_sha256"]
                assert item["source_ref"] and item["collected_at"] and item["similarity_percent"]>=60
                if item["exact_match"]:
                    refs.append(h)
        components={}
        for q in manifest["query_images"]:
            assert q["sha256"] in refs and q["sha256"]==sha((ROOT/"tests/fixtures"/("c2pa" if q["original_name"]=="valid_signed.jpg" else "")/q["original_name"]).read_bytes())
            analysis=json.loads(z.read("analysis/"+q["id"]+".json"))
            assert analysis==manifest["analysis_results"][q["id"]]
            components[q["original_name"]]=[dict(name=c["name"],state=c["state"],ms=c.get("elapsed_ms"),device=c["device"],
                score=next((c["data"][k] for k in ("fake_probability","fakeness","max_probability") if k in c["data"]),None)) for c in analysis["components"]]
        return dict(entries=len(names),sums=len(sums),hash_chain_records=len(rows),exact_byte_matches=len(refs),
                    evidence_images=sum(n.startswith("images/") for n in names),components=components,archive_sha256=sha(path.read_bytes()))

if __name__=="__main__":
    counts=measurements()
    (OUT/"counts.json").write_text(json.dumps(counts,indent=2))
    print({k:v["counts"] for k,v in counts.items()})
    checks=verify(OUT/"browser/browser_evidence.zip")
    (OUT/"evidence_check.json").write_text(json.dumps(checks,indent=2))
    print({k:v for k,v in checks.items() if k!="components"})
