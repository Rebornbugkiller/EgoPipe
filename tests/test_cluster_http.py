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
            assert client.fail(lease, "format")["status"] == "failed"
            assert client.status()["done"]
        finally:
            server.shutdown()
            thread.join(5)
            server.server_close()


def test_source_batch_http_publication_waits_for_producer(tmp_path):
    with ClusterController(tmp_path/'db',tmp_path/'mirror',[tmp_path/'out']) as controller:
        server=ClusterServer(('127.0.0.1',0),controller,'x'*64)
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        client=ClusterClient('http://127.0.0.1:'+str(server.server_port),'x'*64)
        try:
            client.register(NodeSpec('node'))
            client.configure_sources({'source':'node','broken':'node'})
            assert not client.status()['done']
            sid='clip-'+'a'*32
            payload={'schema':'long-video.prepared-clip.v1','source':{'session_id':'source'},
                     'clip':{'clip_id':sid,'source_id':'source'}}
            client.publish_source_clips('source','node',[{'session_id':sid,'payload':payload,'cost':1}])
            client.fail(client.start(client.claim('node')),'stopped')
            assert not client.status()['done']
            assert client.source_status('source')['clips'][sid]['status']=='failed'
            client.fail_source('broken','node','index failed')
            assert client.status()['done']
        finally:
            server.shutdown()
            thread.join(5)
            server.server_close()


def test_control_default_tolerates_slow_claim_without_retry(tmp_path):
    import time

    with ClusterController(tmp_path/'db', tmp_path/'mirror', [tmp_path/'out']) as controller:
        server = ClusterServer(('127.0.0.1', 0), controller, 'x'*64)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        client = ClusterClient('http://127.0.0.1:'+str(server.server_port), 'x'*64)
        calls = []
        original = controller.claim

        def delayed_claim(node_id):
            calls.append(node_id)
            time.sleep(2.2)
            return original(node_id)

        controller.claim = delayed_claim
        try:
            client.register(NodeSpec('node'))
            client.enqueue('sample', {'session_id': 'sample'})
            lease = client.claim('node')
            assert lease.session_id == 'sample' and lease.epoch == 1
            assert calls == ['node']
            assert client.status()['counts']['leased'] == 1
        finally:
            server.shutdown()
            thread.join(5)
            server.server_close()
