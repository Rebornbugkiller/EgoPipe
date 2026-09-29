from __future__ import annotations

import threading

import pytest

from ego_pipeline.cluster import ClusterController, ClusterError, FencedLease, NodeSpec
from ego_pipeline.cluster_http import ClusterClient, ClusterServer, read_token, validate_address


@pytest.mark.parametrize("address", ["0.0.0.0", "8.8.8.8", "169.254.169.254", "example.com"])
def test_control_binding_rejects_public_or_wildcard(address):
    with pytest.raises(ValueError):
        validate_address(address, allow_private=True)


def test_private_binding_requires_explicit_opt_in():
    validate_address("127.0.0.1")
    validate_address("10.0.0.5", allow_private=True)
    with pytest.raises(ValueError):
        validate_address("10.0.0.5")


def test_token_file_permissions(tmp_path):
    path = tmp_path / "token"
    path.write_text("x" * 64)
    path.chmod(0o644)
    with pytest.raises(ValueError, match="0600"):
        read_token(path)
    path.chmod(0o600)
    assert read_token(path) == "x" * 64


def test_authenticated_loopback_control_roundtrip(tmp_path):
    token = "x" * 64
    with ClusterController(tmp_path / "local/db", tmp_path / "mirror", [tmp_path / "out"]) as controller:
        server = ClusterServer(("127.0.0.1", 0), controller, token)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        endpoint = "http://127.0.0.1:" + str(server.server_port)
        client = ClusterClient(endpoint, token)
        try:
            with pytest.raises(ClusterError, match="unauthorized"):
                ClusterClient(endpoint, "wrong" * 16).status()
            client.register(NodeSpec("node"))
            client.enqueue("sample", {"session_id": "sample"})
            lease = client.claim("node")
            assert lease.session_id == "sample"
            lease = client.start(lease)
            assert client.renew(lease).status == "running"
            with pytest.raises(FencedLease):
                client.release(lease)
            assert client.fail(lease, "caption format")["status"] == "failed"
            assert client.status()["done"]
        finally:
            server.shutdown()
            thread.join(5)
            server.server_close()
