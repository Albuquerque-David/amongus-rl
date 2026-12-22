"""Client of the mod <-> Python channel."""

from __future__ import annotations

import socket
from typing import Any

from . import protocol


class ModError(RuntimeError):
    """The mod answered with an error or the channel broke."""


class ModClient:
    """Blocking client of the mod's socket: every request is one JSON line and waits for the mod's one-line reply (see `protocol.py`)."""

    def __init__(self, host: str = "127.0.0.1", port: int = 7777, timeout: float = 30.0):
        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # short question and answer: no waiting for packet coalescing (Nagle)
        self._file = self._sock.makefile("rb")

    def request(self, message: dict[str, Any]) -> dict[str, Any]:
        """Sends one message and returns the mod's reply; raises `ModError` if the mod answers with an error or closes the connection."""
        self._sock.sendall(protocol.encode(message))
        line = self._file.readline()
        if not line:
            raise ModError("the mod closed the connection")
        reply = protocol.decode(line)
        if reply["type"] == "error":
            raise ModError(reply.get("message", "unknown error"))
        return reply

    def hello(self) -> dict[str, Any]:
        """Handshake: the mod's versions and features. Raises `ModError` if the mod speaks another protocol version."""
        reply = self.request({"type": "hello"})
        if reply.get("protocol") != protocol.PROTOCOL_VERSION:
            raise ModError(
                f"incompatible protocol: mod={reply.get('protocol')} "
                f"python={protocol.PROTOCOL_VERSION}"
            )
        return reply

    def reset(self, seed: int | None = None, config: dict[str, Any] | None = None) -> dict[str, Any]:
        """Starts an episode with `config` (see `AmongUsParallelEnv.reset`); returns the state."""
        return self.request({"type": "reset", "seed": seed, "config": config or {}})

    def step(self, actions: dict[str, dict[str, int]]) -> dict[str, Any]:
        """Applies one action per player (wire format, `ActionSpec.to_wire`) and returns the next state."""
        return self.request({"type": "step", "actions": actions})

    def admin(self, op: str, **kwargs: Any) -> dict[str, Any]:
        """Match-director operation (create room, fakes, start...). Returns the current state."""
        return self.request({"type": "admin", "op": op, **kwargs})

    def close(self) -> None:
        """Says goodbye to the mod (best effort) and closes the socket."""
        try:
            self._sock.sendall(protocol.encode({"type": "close"}))
        except OSError:
            pass
        finally:
            self._file.close()
            self._sock.close()
