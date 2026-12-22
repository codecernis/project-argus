"""Throwaway: serves this folder to this Mac only, and tells the browser never to keep old copies."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class Fresh(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


ThreadingHTTPServer(("127.0.0.1", 8765), partial(Fresh, directory=str(Path(__file__).parent))).serve_forever()
