"""快验心跳走本机/私网HTTP；EFS只存一次性地址和恢复凭据。"""
from __future__ import annotations

import hmac
import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from ego_pipeline.cluster_http import read_token, validate_address
from ego_pipeline.store import write_json


class HeartbeatServer:
    def __init__(self, root: Path, suite_id: str, host: str, deadline: float):
        validate_address(host, allow_private=True)
        self.suite_id, self.deadline = suite_id, deadline
        token = secrets.token_urlsafe(48)
        token_path = root / "suite-heartbeat-token"
        with token_path.open("x") as stream:
            token_path.chmod(0o600)
            stream.write(token)
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *unused):
                pass

            def do_GET(self):
                if self.path != "/health" or not hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + token):
                    self.send_error(403)
                    return
                value = {"suite_id": owner.suite_id, "nonce": self.headers.get("X-Request-Nonce"),
                         "status": "running", "deadline": owner.deadline}
                body = json.dumps(value).encode()
                self.send_response(200)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer((host, 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        write_json(root / "suite-heartbeat-channel.json", {"suite_id": suite_id,
                   "endpoint": f"http://{host}:{self.server.server_port}/health", "token_file": str(token_path)})

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


class HeartbeatMonitor:
    def __init__(self, root: Path, suite_id: str, fallback, *, grace_s=15, clock=time):
        self.root, self.suite_id, self.fallback = root, suite_id, fallback
        self.grace_s, self.clock = grace_s, clock
        self.last_good = clock.monotonic()
        self.checked_at = float("-inf")
        self.channel = None
        self.token = None
        self.opener = build_opener(ProxyHandler({}))
        self.evidence = {"mode": "initializing", "consecutive_failures": 0}

    def alive(self):
        now = self.clock.monotonic()
        if now - self.checked_at < 1:
            return now - self.last_good <= self.grace_s
        self.checked_at = now
        try:
            channel_path = self.root / "suite-heartbeat-channel.json"
            if self.channel is None and channel_path.exists():
                channel = json.loads(channel_path.read_text())
                if channel["suite_id"] != self.suite_id:
                    self.evidence["last_error"] = "wrong_suite"
                    return False
                token = read_token(channel["token_file"])
                # 地址和 token 同时就绪才缓存；首次共享文件读取失败后仍能重试。
                self.channel, self.token = channel, token
            if self.channel is None:
                self.evidence["mode"] = "legacy_file"
                if not self.fallback():
                    raise OSError("legacy heartbeat unreadable or stale")
            else:
                self.evidence["mode"] = "http"
                nonce = secrets.token_hex(12)
                request = Request(self.channel["endpoint"], headers={"Authorization": "Bearer " + self.token,
                                  "X-Request-Nonce": nonce})
                with self.opener.open(request, timeout=.5) as response:
                    value = json.load(response)
                if value.get("suite_id") != self.suite_id or value.get("nonce") != nonce or value.get("status") != "running":
                    self.evidence["last_error"] = "invalid_live_response"
                    return False
            self.last_good = self.clock.monotonic()
            self.evidence.update(last_success_epoch=self.clock.time(), last_error=None, consecutive_failures=0)
            return True
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.evidence.update(last_error=type(exc).__name__, consecutive_failures=self.evidence["consecutive_failures"] + 1)
            return self.clock.monotonic() - self.last_good <= self.grace_s
