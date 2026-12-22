"""Serve the existing Flask app on loopback with persistent HTTP connections."""
import os
from pathlib import Path
import sys
from waitress import serve

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

if __name__ == "__main__":
    # Windows workers re-import the entry point. Only the server should
    # initialize the wallet and recover interrupted scans.
    from app import app

    serve(app, host="127.0.0.1", port=int(os.environ.get("WALLET_PORT", "5000")),
          threads=4, channel_timeout=600, max_request_body_size=18 * 1024 * 1024)
