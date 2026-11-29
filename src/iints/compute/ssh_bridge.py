"""Remote loopback SSH proxy helper (`python -m iints.compute.ssh_bridge`).

Invoked over an authenticated SSH connection (`ssh -T user@jetson ...`) with a
strict JSON request on `stdin` (zero shell argument interpolation!). Reads the
worker's `0600` Bearer token locally on the Jetson and forwards the structured
API call to the loopback daemon (`http://127.0.0.1:8775/v1/...`).
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
import sys
from typing import Any, Dict
import urllib.error
import urllib.parse
import urllib.request


def main() -> int:
    raw_in = sys.stdin.read()
    req = json.loads(raw_in)
    base_url = str(req.get("worker_url") or "http://127.0.0.1:8775").rstrip("/")
    parsed_url = urllib.parse.urlparse(base_url)
    if parsed_url.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("ssh_bridge only talks to loopback worker addresses.")

    token_path = Path(str(req.get("token_path") or "~/.config/iints/worker.token")).expanduser().resolve()
    if not token_path.is_file():
        sys.stdout.write(
            json.dumps(
                {
                    "ok": False,
                    "status_code": 503,
                    "error": f"Worker token file not found at {token_path}. Is iints-research-worker.service running?",
                }
            )
            + "\n"
        )
        return 0

    token = token_path.read_text(encoding="utf-8").strip()
    method = str(req["method"]).upper()
    path = str(req["path"])
    if not path.startswith("/v1/"):
        raise ValueError("ssh_bridge only permits /v1/* API paths.")

    body_bytes = None
    headers = {"Authorization": f"Bearer {token}"}
    if req.get("json_body") is not None:
        body_bytes = json.dumps(req["json_body"]).encode("utf-8")
        headers["Content-Type"] = "application/json"

    http_req = urllib.request.Request(f"{base_url}{path}", data=body_bytes, headers=headers, method=method)
    binary_response = bool(req.get("binary", False))

    try:
        with urllib.request.urlopen(http_req, timeout=float(req.get("timeout", 30.0))) as resp:  # noqa: S310
            raw = resp.read()
            if binary_response:
                out: Dict[str, Any] = {
                    "ok": True,
                    "status_code": resp.status,
                    "data_b64": base64.b64encode(raw).decode("ascii"),
                }
            else:
                out = {
                    "ok": True,
                    "status_code": resp.status,
                    "data": json.loads(raw.decode("utf-8")),
                }
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        out = {"ok": False, "status_code": exc.code, "error": err_body}
    except Exception as exc:
        out = {"ok": False, "status_code": 503, "error": f"{type(exc).__name__}: {exc}"}

    sys.stdout.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
