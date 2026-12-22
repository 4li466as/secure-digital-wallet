"""Record live rank-level timings and a serial cross-check on a single corpus."""
from pathlib import Path
import json
import statistics
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.bench_mpi import _query_images, build_corpus, run_search, mpi_runtime
from wallet.scan_core import scan_candidates, deduplicate
from wallet.config import utc_now_iso
from mpi4py import MPI

def signature(hits):
    return sorted((m["index"], m["candidate_sha256"], m["similarity"], m["exact_match"]) for m in hits)

def measure(folder):
    queries = _query_images(4)
    scopes = ["surface", "social", "deep", "dark", "dark_feed"]
    corpus = build_corpus(folder, queries, scopes, seed=424242)
    items = corpus["candidates"]
    assert {item["source_key"] for item in items} == set(scopes) - {"dark_feed"}
    assert corpus["unavailable"] == ["dark_feed"]
    ids = [{key: q[key] for key in ("id","sha256","phash")} for q in queries]
    trials = []
    ref = None
    for _ in range(3):
        t = time.perf_counter()
        out = scan_candidates(items, [q["sha256"] for q in ids], [q["phash"] for q in ids], 60)
        hits = deduplicate(out["matches"])
        elapsed = time.perf_counter()-t
        assert not out["errors"] and out["scanned"] == len(items)
        if ref is None:
            ref = signature(hits)
        assert signature(hits) == ref
        trials.append(dict(ranks=0, wall_s=elapsed, transport="direct serial"))
    for ranks in (1, 2, 4):
        for _ in range(3):
            started = time.perf_counter()
            out = run_search(items, ids, 60, ranks)
            end_to_end = time.perf_counter()-started
            assert out["transport"] == "mpi-mpi4py" and out["ranks"] == ranks
            assert out["scanned"] == len(items) and not out["errors"] and signature(out["matches"]) == ref
            times = out["timings"]
            work = [r["work_seconds"] for r in out["rank_stats"]]
            trials.append(dict(ranks=ranks, **times, transport=out["transport"],
                               communication_s=sum(times[k] for k in ["bcast_s","scatterv_s","gatherv_s"]),
                               launcher_s=end_to_end, rank_stats=out["rank_stats"],
                               imbalance=100*(max(work)-min(work))/max(work)))
    def median(p,k):
        return statistics.median(x[k] for x in trials if x["ranks"] == p)
    rows = []
    for p in (0,1,2,4):
        wall = median(p, "wall_s")
        s = median(1,"wall_s")/wall
        counts = [r["candidates"] for r in next(x for x in trials if x["ranks"]==p).get("rank_stats",[])]
        rows.append([p or "Serial", round(wall,6),round(len(items)/wall,1),round(s,3) if p else "-",
                     round(100*s/p,2) if p else "-", round(median(p,"imbalance"),2) if p else "-",
                     round(median(p,"communication_s")*1000,3) if p else "-",
                     round(median(p,"launcher_s"),3) if p else "-", str(counts or [len(items)])])
    fp = sum(m["candidate_kind"]=="unrelated" for m in hits)
    positives = sum(c["candidate_kind"]=="query-variant" for c in items)
    tp = len(hits)-fp
    report = dict(title="Final search checks on one synthetic corpus", generated_at=utc_now_iso(),
        meta={"runtime": MPI.Get_library_version().strip(), "launcher":mpi_runtime(), "trials":3,
              "queries":4, "candidates":len(items), "threshold":60,"exact":sum(m["exact_match"] for m in hits),
              "selected_sources": scopes, "unavailable": corpus["unavailable"],
              "TP":tp,"FP":fp,"FN":positives-tp,"TN":len(items)-positives-fp},
        columns=["Ranks","Wall s","Candidates/s","S","E %","Imbalance %","Collectives ms","With launch s","Rank loads"],
        rows=rows, trials=trials, notes=["All twelve hit sets agree. Speedup uses one MPI rank. Collectives include timed rank-zero broadcast, Scatterv and Gatherv only."])
    return report

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        result = measure(Path(tmp))
    dest = ROOT/"docs/final_audit/mpi_search_final.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(result["meta"],result["rows"])
