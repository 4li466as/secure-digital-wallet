"""Opt-in live check. Only a generated colour gradient and a fixed public term leave the process."""
import io
import sys
import json
import os
from pathlib import Path
from urllib.parse import urlsplit
from unittest.mock import patch
from PIL import Image
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from integrations.reverse_image_search.providers import run_multi_search
from integrations.reverse_image_search.client import credentials_status
from wallet.db import init_db

def main():
    if sys.argv[1:] != ["--public-test"]:
        raise SystemExit("Use --public-test to submit a synthetic gradient, never a vault file.")
    init_db()
    stream = io.BytesIO()
    Image.linear_gradient("L").convert("RGB").save(stream,"JPEG")
    events = []
    send = requests.Session.send
    def observe(session, request, **kw):
        event = dict(method=request.method, host=urlsplit(request.url).hostname)
        events.append(event)
        try:
            response = send(session,request,**kw)
            event.update(status=response.status_code,bytes=len(response.content))
            return response
        except requests.RequestException as exc:
            event.update(error=type(exc).__name__)
            raise
    with patch.object(requests.Session, "send", observe):
        result=run_multi_search(stream.getvalue(), consent=True, search_terms=["Eiffel Tower Paris"])
    rows = [dict(provider=r["provider"],url=r["source_url"].split("?")[0],score=r["similarity_score"],kind=r["match_type"])
            for r in result["results"]]
    summary={"google_credentials":bool(credentials_status()[0]),"sauce_credentials":bool(os.getenv("SAUCENAO_API_KEY") or os.getenv("SAUCENAO_KEY")),
             "events":events, "states":result["providers"], "candidates":rows}
    dest=ROOT/"docs/final_audit/providers.json"
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(summary,indent=2), encoding="utf-8")
    print(events, len(rows))

if __name__ == "__main__":
    main()
