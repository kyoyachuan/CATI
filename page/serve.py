#!/usr/bin/env python3
"""
Static preview server for the CATI / MISA project page.

Defaults to binding on 127.0.0.1 and serves files exclusively from ./page with
hardened HTTP security headers. Pass --host to bind to another interface when
previewing from a remote machine.

Usage:
    python3 serve.py --port 8000
    python3 serve.py --host <bind-ip> --port 8000
"""

from __future__ import annotations

import argparse
import functools
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE_DIR = Path(__file__).resolve().parent

CSP_HEADER = (
    "default-src 'self'; "
    "img-src 'self' data:; "
    "style-src 'self'; "
    "script-src 'self'; "
    "font-src 'self'; "
    "object-src 'none'; "
    "frame-ancestors 'none'; "
    "base-uri 'self'; "
    "form-action 'none'"
)


class SecureStaticHandler(SimpleHTTPRequestHandler):
    """Static file handler scoped to PAGE_DIR with strict security headers."""

    def end_headers(self) -> None:
        self.send_header("Content-Security-Policy", CSP_HEADER)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        super().end_headers()

    def do_POST(self) -> None:
        self.send_error(405, "Method Not Allowed")

    def do_PUT(self) -> None:
        self.send_error(405, "Method Not Allowed")

    def do_DELETE(self) -> None:
        self.send_error(405, "Method Not Allowed")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview the CATI project page.")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind address (default: 127.0.0.1; pass a specific interface IP for remote preview).",
    )
    parser.add_argument("--port", type=int, default=8000, help="TCP port (default: 8000).")
    args = parser.parse_args()

    # TODO(security): Default bind is 127.0.0.1 for safe local testing. Allowing an
    # explicit --host flag supports remote preview of these public static assets;
    # prefer SSH port forwarding (ssh -L 8000:127.0.0.1:8000 <remote>) on untrusted networks.
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(
            f"[warn] Binding preview server to non-loopback address '{args.host}' without TLS. "
            "Use only on trusted networks or prefer SSH port forwarding.",
            file=sys.stderr,
        )

    handler = functools.partial(SecureStaticHandler, directory=str(PAGE_DIR))
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Serving CATI project page at http://{args.host}:{args.port}/ (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
