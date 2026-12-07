"""CLI HTTP server entrypoint for OcuSense (Uvicorn + FastAPI default, stdlib fallback)."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
from urllib.parse import parse_qs, urlparse

_BACKEND_DIR = Path(__file__).resolve().parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.main import HemoLensApplication  # noqa: E402


def make_handler(app: HemoLensApplication) -> type[BaseHTTPRequestHandler]:
    """Bind a HemoLensApplication instance to a ThreadingHTTPServer request handler."""

    class HemoLensHTTPHandler(BaseHTTPRequestHandler):
        def _dispatch(self, method: str) -> None:
            parsed = urlparse(self.path)
            query = parse_qs(parsed.query)
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            headers = {k: v for k, v in self.headers.items()}
            client_ip = self.client_address[0] if self.client_address else "127.0.0.1"

            status, resp_headers, resp_body = app.handle_request(
                method=method,
                path=parsed.path,
                query_params=query,
                headers=headers,
                body_bytes=body,
                client_ip=client_ip,
            )
            self.send_response(status)
            for k, v in resp_headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(resp_body)))
            self.end_headers()
            if resp_body:
                self.wfile.write(resp_body)

        def do_GET(self) -> None:  # noqa: N802
            self._dispatch("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch("POST")

        def do_PATCH(self) -> None:  # noqa: N802
            self._dispatch("PATCH")

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._dispatch("OPTIONS")

        def log_message(self, format: str, *args: object) -> None:
            sys.stderr.write(f"[OcuSense] {self.address_string()} - {format % args}\n")

    return HemoLensHTTPHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OcuSense API & PWA server")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default 0.0.0.0 for LAN/mobile access)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default 8000)")
    parser.add_argument("--stdlib", action="store_true", help="Use zero-dependency stdlib server instead of Uvicorn")
    args = parser.parse_args()

    print(f"OcuSense API listening on http://{args.host}:{args.port} (Swagger UI at /docs)")
    print("Demo accounts: asha@hemolens.in / asha123 | doctor@hemolens.in / doctor123 | admin@hemolens.in / admin123")

    if not args.stdlib:
        try:
            import uvicorn

            uvicorn.run("app.fastapi_app:app", host=args.host, port=args.port, reload=False)
            return
        except ImportError:
            print("uvicorn not installed; falling back to stdlib ThreadingHTTPServer...")

    app = HemoLensApplication()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down OcuSense server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
