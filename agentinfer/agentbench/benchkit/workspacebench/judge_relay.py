# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Forward a judge task's Anthropic requests without sharing the upstream key."""

import json
import os
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from socketserver import ThreadingMixIn, UnixStreamServer
from threading import Thread
from urllib.parse import urlsplit

import httpx


class _RelayServer(ThreadingMixIn, UnixStreamServer):
    daemon_threads = True


@contextmanager
def judge_relay(socket_path: Path, base_url: str, model: str, api_key: str, timeout: int) -> Iterator[str]:
    """Serve only the configured model on the task's socket until the context exits."""
    token = secrets.token_urlsafe(32)
    upstream_url = httpx.URL(base_url)
    if upstream_url.scheme not in {"http", "https"} or not upstream_url.host:
        raise ValueError("Workspace-Bench judge baseUrl must be an absolute HTTP(S) URL")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            # Do not log untrusted request paths or upstream response details.
            pass

        def do_POST(self):
            key_ok = secrets.compare_digest(self.headers.get("x-api-key", "").encode(), token.encode())
            bearer_ok = secrets.compare_digest(
                self.headers.get("Authorization", "").encode(), f"Bearer {token}".encode()
            )
            if not (key_ok or bearer_ok):
                self.send_error(401)
                return
            route = urlsplit(self.path)
            if route.path not in {"/v1/messages", "/v1/messages/count_tokens"}:
                self.send_error(404)
                return
            length = self.headers.get("Content-Length", "")
            if not length.isascii() or not length.isdecimal():
                self.send_error(411)
                return
            body = self.rfile.read(int(length))
            try:
                payload = json.loads(body)
            except ValueError:
                self.send_error(400)
                return
            if not isinstance(payload, dict) or payload.get("model") != model:
                self.send_error(403, "Request must use the configured judge model")
                return

            headers = {
                key: self.headers[key]
                for key in ("Anthropic-Version", "Anthropic-Beta", "Content-Type", "Accept")
                if key in self.headers
            }
            if key_ok:
                headers["x-api-key"] = api_key
            if bearer_ok:
                headers["Authorization"] = f"Bearer {api_key}"
            url = upstream_url.copy_with(
                path=upstream_url.path.rstrip("/") + route.path, query=route.query.encode() or None
            )
            try:
                response = client.send(client.build_request("POST", url, content=body, headers=headers), stream=True)
            except httpx.HTTPError:
                self.send_error(502, "Judge upstream connection failed")
                return
            try:
                self.send_response(response.status_code)
                for key in ("Content-Type", "Retry-After", "Request-Id"):
                    if key in response.headers:
                        self.send_header(key, response.headers[key])
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.end_headers()
                for chunk in response.iter_bytes():
                    self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                self.wfile.write(b"0\r\n\r\n")
            except (httpx.HTTPError, OSError):
                # If streaming has begun, closing the connection signals an incomplete response.
                pass
            finally:
                self.close_connection = True
                response.close()

    with httpx.Client(timeout=timeout) as client, _RelayServer(str(socket_path), Handler) as server:
        socket_path.chmod(0o600)
        if os.getuid() == 0:
            os.chown(socket_path, 65534, 65534)
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            yield token
        finally:
            server.shutdown()
            thread.join()
