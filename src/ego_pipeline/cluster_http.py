"""受 token 保护的本机/私网控制协议；推荐用 SSH 隧道访问 loopback。"""

from __future__ import annotations

import hmac
import ipaddress
import json
import math
import os
import stat
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from .cluster import CapacityError, ClusterController, ClusterError, FencedLease, Lease, NodeSpec
from .contracts import canonical_json

CALLS = {"enqueue", "register", "claim", "start", "renew", "commit", "fail", "release",
         "confirm_stopped", "recover_success", "status", "drain", "configure_sources",
         "source_status", "publish_source_clips", "fail_source"}
LEASE_CALLS = {"claim", "start", "renew"}
PRIVATE_NETWORKS = tuple(ipaddress.ip_network(cidr) for cidr in
                         ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7"))


def read_token(path: str | Path) -> str:
    path = Path(path)
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
        raise ValueError("token 文件必须是仅当前用户可读写的普通文件，例如权限 0600")
    if hasattr(os, "getuid") and info.st_uid != os.getuid():
        raise ValueError("token 文件必须由当前用户所有")
    token = path.read_text().strip()
    if len(token) < 32 or any(char.isspace() for char in token):
        raise ValueError("token 至少 32 字符且不能含空白")
    return token


def validate_address(host: str, *, allow_private: bool = False) -> None:
    if host == "localhost":
        return
    try:
        address = ipaddress.ip_address(host)
    except ValueError as exc:
        raise ValueError("控制通道只允许 localhost 或明确的私网 IP") from exc
    if address.is_loopback:
        return
    if allow_private and any(address in network for network in PRIVATE_NETWORKS if address.version == network.version):
        return
    raise ValueError("默认只能绑定 loopback；私网地址需显式 allow_private，禁止绑定公网或所有网卡")


class ClusterServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], controller: ClusterController, token: str,
                 *, allow_private: bool = False):
        validate_address(address[0], allow_private=allow_private)
        if len(token) < 32 or any(char.isspace() for char in token):
            raise ValueError("控制 token 无效")
        self.controller, self.token = controller, token
        super().__init__(address, ClusterHandler)


class ClusterHandler(BaseHTTPRequestHandler):
    server: ClusterServer

    def log_message(self, format: str, *args: Any) -> None:
        # 请求中含服务器私有源路径，不写默认 HTTP 请求日志。
        return

    def _send(self, code: int, payload: dict[str, Any]) -> None:
        encoded = canonical_json(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_POST(self) -> None:
        actual = self.headers.get("Authorization", "")
        if not hmac.compare_digest(actual, "Bearer " + self.server.token):
            self._send(401, {"error": "unauthorized"})
            return
        method = self.path.removeprefix("/v1/")
        if not self.path.startswith("/v1/") or method not in CALLS:
            self._send(404, {"error": "unknown_operation"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024 * 1024:
                raise ValueError("请求体必须为 1..1048576 字节")
            args = json.loads(self.rfile.read(length))
            if not isinstance(args, dict):
                raise ValueError("请求体必须是对象")
            result = getattr(self.server.controller, method)(**args)
            if isinstance(result, Lease):
                result = result.to_dict()
            self._send(200, {"result": result})
        except (FencedLease, CapacityError) as exc:
            self._send(409, {"error": type(exc).__name__, "message": str(exc)})
        except (ValueError, TypeError, KeyError) as exc:
            self._send(400, {"error": type(exc).__name__, "message": str(exc)})
        except ClusterError as exc:
            self._send(409, {"error": type(exc).__name__, "message": str(exc)})
        except Exception:
            # 不回传包含路径的内部堆栈；客户端保留失败不自动重试 mutation。
            self._send(503, {"error": "controller_unavailable"})


class ClusterClient:
    def __init__(self, endpoint: str, token: str, timeout_s: float = 10):
        parsed = urlsplit(endpoint)
        if parsed.scheme != "http" or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("控制 endpoint 必须是受控本机/私网 HTTP 地址")
        validate_address(parsed.hostname or "", allow_private=True)
        if len(token) < 32 or any(char.isspace() for char in token):
            raise ValueError("控制 token 无效")
        if timeout_s <= 0:
            raise ValueError("timeout_s 必须大于 0")
        self.endpoint, self.token, self.timeout_s = endpoint.rstrip("/"), token, timeout_s
        self._opener = build_opener(ProxyHandler({}))

    def _call(self, method: str, *, request_timeout_s: float | None = None, **kwargs: Any) -> Any:
        args = {key: value.to_dict() if isinstance(value, (Lease, NodeSpec)) else value for key, value in kwargs.items()}
        request = Request(self.endpoint + "/v1/" + method, data=canonical_json(args).encode(), method="POST",
                          headers={"Authorization": "Bearer " + self.token, "Content-Type": "application/json"})
        try:
            with self._opener.open(request, timeout=request_timeout_s or self.timeout_s) as response:
                value = json.load(response)["result"]
        except HTTPError as exc:
            payload = json.loads(exc.read())
            cls = {"FencedLease": FencedLease, "CapacityError": CapacityError}.get(payload.get("error"), ClusterError)
            raise cls(payload.get("message", payload.get("error", "控制请求失败"))) from exc
        return Lease.from_dict(value) if method in LEASE_CALLS and value is not None else value

    def enqueue(self, session_id: str, payload: dict[str, Any], cost: float = 1) -> dict[str, Any]:
        return self._call("enqueue", session_id=session_id, payload=payload, cost=cost)

    def configure_sources(self, owners):
        return self._call("configure_sources", owners=owners)

    def source_status(self, source_id):
        return self._call("source_status", source_id=source_id)

    def publish_source_clips(self, source_id, node_id, clips):
        return self._call("publish_source_clips", source_id=source_id, node_id=node_id, clips=clips)

    def fail_source(self, source_id, node_id, error):
        return self._call("fail_source", source_id=source_id, node_id=node_id, error=error)

    def register(self, node: NodeSpec, observed_rate: float | None = None) -> dict[str, Any]:
        return self._call("register", node=node, observed_rate=observed_rate)

    def claim(self, node_id: str) -> Lease | None:
        return self._call("claim", node_id=node_id)

    def start(self, lease: Lease, owner: dict[str, Any] | None = None) -> Lease:
        return self._call("start", lease=lease, owner=owner)

    def renew(self, lease: Lease) -> Lease:
        return self._call("renew", lease=lease)

    def release(self, lease: Lease) -> dict[str, Any]:
        return self._call("release", lease=lease)

    def commit(self, lease: Lease, output_root: str | Path, export_task_key: str,
               *, deadline_epoch: float | None = None) -> dict[str, Any]:
        # commit 核验完整上游hash，不能套续租用的2秒超时；不同线程续租继续使用短超时。
        timeout = 60.0 if deadline_epoch is None else min(60.0, deadline_epoch - time.time())
        if not math.isfinite(timeout) or timeout <= 0:
            raise TimeoutError("完整会话提交已到阶段截止")
        return self._call("commit", request_timeout_s=timeout, lease=lease,
                          output_root=str(output_root), export_task_key=export_task_key)

    def fail(self, lease: Lease, error: str) -> dict[str, Any]:
        return self._call("fail", lease=lease, error=error)

    def confirm_stopped(self, session_id: str, epoch: int, evidence: dict[str, Any]) -> dict[str, Any]:
        return self._call("confirm_stopped", session_id=session_id, epoch=epoch, evidence=evidence)

    def recover_success(self, session_id: str, output_root: str | Path, export_task_key: str) -> dict[str, Any]:
        return self._call("recover_success", session_id=session_id, output_root=str(output_root), export_task_key=export_task_key)

    def status(self, node_id: str | None = None) -> dict[str, Any]:
        return self._call("status", node_id=node_id)

    def drain(self) -> dict[str, Any]:
        return self._call("drain")
