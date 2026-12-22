import pytest

from amongus_rl import protocol
from amongus_rl.client import ModClient, ModError
from amongus_rl.fake_mod import FakeModServer


@pytest.fixture
def client():
    server = FakeModServer().start()
    c = ModClient(port=server.port)
    yield c
    c.close()
    server.stop()


def test_encode_decode_roundtrip():
    msg = {"type": "step", "actions": {"p0": {"move": 1, "buttons": ["use"]}}}
    assert protocol.decode(protocol.encode(msg)) == msg


def test_hello(client):
    assert client.hello()["protocol"] == protocol.PROTOCOL_VERSION


def test_same_seed_same_match(client):
    a = client.reset(seed=42)
    b = client.reset(seed=42)
    assert a == b


def test_unknown_message_is_error(client):
    with pytest.raises(ModError):
        client.request({"type": "nope"})


def test_match_terminates(client):
    import random

    rng = random.Random(1)
    state = client.reset(seed=1)
    for _ in range(20000):
        if state["phase"] == "ended":
            break
        state = client.step(
            {p["id"]: protocol.make_action(rng.randrange(9), ["use", "kill"]) for p in state["players"]}
        )
    assert state["phase"] == "ended"
