"""Extra Chrome coverage. Run only with disposable data and no external submissions."""
import json
import os
from pathlib import Path
import secrets
import shutil
import sys
import tempfile
import subprocess
import socket
import time
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright
import requests

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/"docs/final_audit"
SHOTS=OUT/"screens"
SHOTS.mkdir(parents=True,exist_ok=True)

def run(page,base):
    errors=[]
    links=set()
    captured=[]
    checks=[]
    def check(name,value):
        checks.append(dict(name=name,ok=bool(value)))
        print("PASS" if value else "FAIL",name)
    page.set_default_timeout(180000)
    page.on("pageerror",lambda err: errors.append(str(err)))
    page.on("console",lambda msg: errors.append(msg.text) if msg.type=="error" else None)
    page.on("requestfailed",lambda req: errors.append(f"{req.failure} {req.url}"))
    page.on("response",lambda r: errors.append(str(r.status)+" "+r.url) if r.status>=400 else None)
    def settle():
        page.wait_for_load_state("networkidle")
    def visit(path):
        page.goto(base+path,wait_until="networkidle")
    def click(label):
        page.locator("button").filter(has_text=label).first.click()
        settle()
    def shot(name):
        settle()
        assert page.locator("main").count()==1, "Application page did not load: "+name
        links.update(u for u in page.locator("a[href]").evaluate_all("els=>els.map(a=>a.href)") if u.startswith(base+"/"))
        widths={}
        for width in (390,768,1400):
            page.set_viewport_size({"width":width,"height":980})
            widths[width]=page.evaluate("""() => ({
                overflow:document.documentElement.scrollWidth-innerWidth,
                clipped:[...document.querySelectorAll('code,pre,td,th')].filter(el=>el.clientWidth>0 && el.scrollWidth>el.clientWidth+2 &&
                    ['hidden','clip'].includes(getComputedStyle(el).overflowX)).map(el=>el.tagName),
                broken:[...document.images].filter(el=>!el.complete || el.naturalWidth===0).length
            })""")
        check(name+" layout and images",all(r["overflow"]==0 and not r["clipped"] and not r["broken"] for r in widths.values()))
        captured.append(dict(name=name,layout=widths))
        page.screenshot(path=SHOTS/(name+".png"),full_page=True)
    visit("/setup")
    shot("setup")
    password=secrets.token_urlsafe(16)
    page.fill("[name=password]",password)
    page.fill("[name=confirm]",password)
    click("Save password")
    click("Sign out")
    shot("login")
    page.fill("[name=password]",password)
    click("Unlock vault")
    check("real form login",page.url.rstrip("/")==base)
    shot("dashboard")
    page.set_input_files("[name=image]",ROOT/"tests/fixtures/c2pa/valid_signed.jpg")
    shot("upload")
    click("Register to vault")
    shot("vault")
    visit("/analysis")
    shot("analysis_index")
    page.get_by_role("link",name="Open").first.click()
    settle()
    shot("analysis_before")
    click("Run integrated analysis")
    page.get_by_role("heading",name="Component status").wait_for()
    page.get_by_text("Bit planes, frequency, color and editing indicators",exact=True).click()
    bitplane=page.get_by_alt_text("Bit-plane visualization")
    bitplane.scroll_into_view_if_needed()
    bitplane.evaluate("img => img.decode()")
    shot("analysis_complete")
    for heading,name in [("Manipulation localization","heatmap"),("Image provenance","metadata"),("Reverse image search","reverse"),("General AI-generated","individual")]:
        card=page.locator("section.card").filter(has=page.locator("h2").filter(has_text=heading)).first
        card.screenshot(path=SHOTS/(name+".png"),style=".topbar{position:static!important}")
    visit("/scan")
    shot("general")
    page.check("[name=mode][value=custom]")
    page.check("[name=sources][value=social]")
    page.select_option("[name=ranks]","2")
    shot("custom")
    page.get_by_role("button",name="Run scan").click()
    page.wait_for_url("**/scan/**")
    page.wait_for_selector("text=Build evidence package")
    shot("custom_mpi")
    summary=page.locator("main").inner_text()
    check("custom scope real two-rank MPI","mpi-mpi4py" in summary and "2 rank(s)" in summary and "social" in summary and "Surface web" not in summary and "Deep web" not in summary)
    click("Build evidence package")
    shot("export")
    check("consent starts empty",not page.is_checked("[name=consent]"))
    page.check("[name=consent]")
    click("Record consent")
    shot("handoff")
    check("simulation label and reference","SIM-NCCIA-" in page.locator("main").inner_text())
    visit("/audit")
    click("Verify integrity")
    shot("audit")
    click("Simulate tampering")
    shot("tamper")
    check("tamper flagged",page.get_by_text("Chain broken",exact=True).count()==1)
    click("Restore chain")
    shot("restored")
    check("restoration verified",page.get_by_text("Chain verified",exact=True).count()==1)
    visit("/benchmarks")
    shot("benchmarks")
    check("historical and current benchmarks separated","historical GPU result" in page.locator("main").inner_text() and "Final search" in page.locator("main").inner_text())
    status={urlsplit(u).path:page.request.get(u).status for u in sorted(links)}
    check("internal anchor targets",all(code==200 for code in status.values()))
    check("network, script and HTTP errors absent",not errors)
    (OUT/"page_checks.json").write_text(json.dumps(dict(checks=checks,layouts=captured,links=status,errors=errors),indent=2))
    return int(any(not row["ok"] for row in checks))

def main(tmp):
    for k in ("WALLET_PASSWORD","WALLET_SECRET_KEY","WALLET_COOKIE_SECURE"):
        os.environ.pop(k,None)
    os.environ.update(WALLET_DATA_DIR=str(tmp),WALLET_MODELS_DIR=str(ROOT/"data/models"),
                      WALLET_ANALYSIS_DIR=str(tmp/"analysis"),WALLET_FAISS_DIR=str(tmp/"faiss"))
    bench=tmp/"benchmarks"
    bench.mkdir()
    for path in [OUT/"mpi_search_final.json",*OUT.glob("cuda_detect*.json"),*ROOT.glob("docs/eval/cuda_t4_*/cuda_detect_20261209*.json")]:
        shutil.copy2(path,bench/path.name)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    server=start(port, tmp)
    try:
        with sync_playwright() as pw:
            browser=pw.chromium.launch(channel="chrome",headless=True,args=["--no-proxy-server"])
            page=browser.new_page(viewport={"width":1400,"height":980})
            code=run(page,f"http://127.0.0.1:{port}")
            browser.close()
            return code
    finally:
        server.terminate()
        server.wait(timeout=15)

def start(port, tmp):
    env=dict(os.environ,WALLET_PORT=str(port),WALLET_DATA_DIR=str(tmp),WALLET_MODELS_DIR=str(ROOT/"data/models"),
             WALLET_ANALYSIS_DIR=str(tmp/"analysis"),WALLET_FAISS_DIR=str(tmp/"faiss"))
    for key in ("WALLET_PASSWORD","WALLET_SECRET_KEY","WALLET_COOKIE_SECURE"):
        env.pop(key,None)
    server=subprocess.Popen([sys.executable,"scripts/serve_local.py"],cwd=ROOT,env=env)
    for _ in range(120):
        if server.poll() is not None:
            raise RuntimeError("Local server failed to start")
        try:
            if requests.get(f"http://127.0.0.1:{port}/setup",timeout=2).ok:
                return server
        except requests.RequestException:
            pass
        time.sleep(.4)
    server.terminate()
    raise RuntimeError("Local server timed out")

if __name__=="__main__":
    with tempfile.TemporaryDirectory(prefix="sdw-pages-") as tmp:
        sys.exit(main(Path(tmp)))
