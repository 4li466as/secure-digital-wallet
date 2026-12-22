"""Repeat the existing browser assertions unchanged on the local Waitress server."""
import os
from pathlib import Path
from submission_chrome import start

if __name__=="__main__":
    os.environ.setdefault("SDW_BROWSER_RESULTS",str(Path(__file__).resolve().parents[1]/"docs/final_audit/browser"))
    import run_browser_final as regression
    regression.start_server=lambda: start(regression.PORT,regression.DATA_DIR)
    regression.main()
