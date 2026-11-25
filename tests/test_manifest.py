"""Source manifest helper (AG-6b): keyed fingerprints, never content, and a Merkle root the server accepts."""
import hashlib
import hmac
import json

import pytest

from coriqo_agents.manifest import build_manifest, key_fingerprint, merkle_root, normalise

KEY = b"customer-held-secret"
CHUNKS = [("doc-1#0", "High-risk customers need enhanced due diligence.\r\n"), ("doc-1#1", "Review yearly.  "),
          ("doc-2#0", "Sanctions screening at onboarding.")]
#: Shared with the TypeScript SDK test and the server test (api/tests/test_agent_slow_drift.py).
VECTOR_ROOT_ONE = hashlib.sha256(f"{'aa' * 8}:{'bb' * 8}".encode()).hexdigest()


def test_content_never_leaves_and_hmac_is_keyed():
    m = build_manifest(chunks=CHUNKS, source_key="kyc-policies", key=KEY)
    assert "agent_external_ids" not in m  # the agents come from the registration, never the upload
    blob = json.dumps(m)
    for _cid, text in CHUNKS:
        assert text.strip() not in blob
    assert m["key_fingerprint"] == hashlib.sha256(KEY).hexdigest()[:16] == key_fingerprint(KEY)
    expected = sorted([[hmac.new(KEY, c.encode(), hashlib.sha256).hexdigest(),
                        hmac.new(KEY, normalise(t), hashlib.sha256).hexdigest()] for c, t in CHUNKS])
    assert m["chunks"] == expected and m["hash_scheme"] == "hmac-sha256"
    assert m["merkle_root"] == merkle_root(expected)


def test_plain_sha256_is_an_option_recorded_in_the_manifest():
    m = build_manifest(chunks=CHUNKS, source_key="s", hash_scheme="sha256")
    assert m["hash_scheme"] == "sha256" and m["key_fingerprint"] == "0" * 16
    assert m["chunks"][0][0] in {hashlib.sha256(c.encode()).hexdigest() for c, _ in CHUNKS}


def test_normalisation_and_merkle_vectors():
    assert normalise("a  \r\nb\r\n\n") == b"a\nb"
    assert merkle_root([]) == hashlib.sha256(b"").hexdigest()
    assert merkle_root([["aa" * 8, "bb" * 8]]) == VECTOR_ROOT_ONE
    three = [["01", "a"], ["02", "b"], ["03", "c"]]
    h = lambda s: hashlib.sha256(s.encode()).hexdigest()  # noqa: E731
    l1, l2, l3 = h("01:a"), h("02:b"), h("03:c")
    assert merkle_root(three) == h(h(l1 + l2) + l3)
    assert merkle_root(list(reversed(three))) == merkle_root(three)


def test_refuses_missing_key_duplicates_and_bad_kind():
    with pytest.raises(ValueError):
        build_manifest(chunks=CHUNKS, source_key="s")
    with pytest.raises(ValueError):
        build_manifest(chunks=[("a", "x"), ("a", "y")], source_key="s", key=KEY)
    with pytest.raises(ValueError):
        build_manifest(chunks=CHUNKS, source_key="s", key=KEY, kind="wiki")
    with pytest.raises(ValueError):
        build_manifest(chunks=CHUNKS, source_key="not a key", key=KEY)


def test_client_posts_to_the_manifest_route():
    import httpx

    from coriqo_agents import CoriqoAgentClient

    sent = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent.update(method=request.method, url=str(request.url), key=request.headers.get("X-API-Key"),
                    body=json.loads(request.content))
        return httpx.Response(200, json={"manifest_id": "m1"})

    client = CoriqoAgentClient("https://coriqo.test", "cq_sa_test", "acme", transport=httpx.MockTransport(handler))
    m = build_manifest(chunks=CHUNKS, source_key="kyc", key=KEY)
    assert client.post_manifest(m) == {"manifest_id": "m1"}
    assert sent["method"] == "POST" and sent["url"].endswith("/api/v1/agents/sources/manifests")
    assert sent["key"] == "cq_sa_test" and sent["body"]["merkle_root"] == m["merkle_root"]
