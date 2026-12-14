"""Client of the turn-detection service (``realtime/atd_server``): the caller's 16 kHz audio and whether the agent is
talking go in, one tick per 320 ms of audio comes back with the turn events the session acts on."""

from __future__ import annotations

import contextlib
import json

import aiohttp
import numpy as np


class TurnDetector:
    def __init__(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        self._ws, self._playing = ws, False

    @classmethod
    async def open(cls, http: aiohttp.ClientSession, url: str) -> "TurnDetector":
        return cls(await http.ws_connect(f"{url}?sr=16000", heartbeat=20, max_msg_size=2 ** 24))

    async def audio(self, pcm: np.ndarray) -> None:
        with contextlib.suppress(ConnectionError):                   # a lost connection shows up in ``ticks``
            await self._ws.send_bytes(pcm.astype("<i2").tobytes())

    async def playing(self, value: bool) -> None:
        """Whether a reply of the agent is in progress; counts from this point of the audio stream on."""
        if value != self._playing:
            self._playing = value
            with contextlib.suppress(ConnectionError):
                await self._ws.send_str(json.dumps({"type": "playing", "value": value}))

    async def ticks(self):
        async for message in self._ws:
            if message.type != aiohttp.WSMsgType.TEXT:
                break
            tick = json.loads(message.data)
            if tick.get("type") == "error":
                raise RuntimeError(f"turn detector: {tick.get('code')}: {tick.get('message')}")
            if tick.get("type") == "tick":
                yield tick
        raise RuntimeError("the connection to the turn detector is gone")

    async def close(self) -> None:
        await self._ws.close()
