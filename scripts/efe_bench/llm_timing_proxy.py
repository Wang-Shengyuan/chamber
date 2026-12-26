"""A tiny HTTP proxy in front of the model API that logs every request's wall time.

    python llm_timing_proxy.py --listen 0.0.0.0:18080 --upstream 127.0.0.1:18081 --log calls.jsonl

Both benchmark sides (host-side Chamber mini-swe-agent and in-container Harbor mini-swe-agent)
call the model through it, so "LLM time" is measured the same way for both: one JSON line per
request (`t0`, `t1` unix seconds, `path`, `status`, request/response bytes, the caller's IP).
Stdlib only; non-streaming requests (mini-swe-agent's litellm calls are).
"""

import argparse
import http.client
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOP = {"connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", default="0.0.0.0:18080")
    ap.add_argument("--upstream", default="127.0.0.1:18081")
    ap.add_argument("--log", required=True)
    args = ap.parse_args()
    lhost, lport = args.listen.rsplit(":", 1)
    uhost, uport = args.upstream.rsplit(":", 1)
    lock = threading.Lock()
    log = open(args.log, "a", buffering=1)  # noqa: SIM115 - lives as long as the server

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # quiet
            pass

        def _proxy(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) if n else None
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
            t0 = time.time()
            status, data, rh = 502, b"upstream error", []
            try:
                conn = http.client.HTTPConnection(uhost, int(uport), timeout=3600)
                conn.request(self.command, self.path, body=body, headers=headers)
                r = conn.getresponse()
                status, data, rh = r.status, r.read(), r.getheaders()
                conn.close()
            except OSError as exc:
                data = f"upstream error: {exc}".encode()
            t1 = time.time()
            self.send_response(status)
            for k, v in rh:
                if k.lower() not in HOP and k.lower() != "content-length":
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            rec = {
                "t0": round(t0, 4),
                "t1": round(t1, 4),
                "sec": round(t1 - t0, 4),
                "method": self.command,
                "path": self.path,
                "status": status,
                "req_bytes": n,
                "resp_bytes": len(data),
                "client": self.client_address[0],
            }
            with lock:
                log.write(json.dumps(rec) + "\n")

        do_GET = do_POST = _proxy

    srv = ThreadingHTTPServer((lhost, int(lport)), Handler)
    srv.daemon_threads = True
    srv.serve_forever()


if __name__ == "__main__":
    main()
