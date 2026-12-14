# Turn detection server

A WebSocket server for [Realtime1-Mini-ATD](https://huggingface.co/fishaudio/realtime1-mini-atd): the audio of a caller goes in,
and for every 320 ms of it one JSON message comes back that says whose turn it is. It runs the inference code that ships with the
weights, and adds what a voice agent needs around it: many calls on one loaded model, and turn events with their times.

## Run it

One CUDA GPU with bfloat16 support: 10 GB of memory, plus 0.7 GB per call.

```bash
cd realtime                              # the folder above this one
hf download fishaudio/realtime1-mini-atd --local-dir realtime1-mini-atd
pip install -r realtime1-mini-atd/requirements.txt aiohttp

python -m atd_server.server --model realtime1-mini-atd --port 9300 --max-sessions 12
python -m atd_server.check realtime1-mini-atd/examples/sample_multiturn.wav
```

`--model fishaudio/realtime1-mini-atd` downloads the model by itself.

## Protocol

`GET /health` answers `{"ok": true, "decode": "realtime1-mini-atd", "tick_ms": 320, "sessions": 3, "max_sessions": 12, ...}`.

`GET /v1/atd/session?sr=16000` opens a session: one WebSocket connection per call. It is refused with a plain HTTP error
`code: message` when all places are taken (503 `capacity`) or `sr` is something else (400 `unsupported_rate`).

**You send**

- Binary messages: the caller's audio, PCM16 little-endian, 16 kHz, mono, in pieces of any size, silence included. Do not
  normalise it: loudness helps to tell the caller from voices in the background.
- `{"type": "playing", "value": true}` when a reply of the assistant begins, and `false` when it has been played to the end or was
  stopped. It counts from its place in the audio stream. Pauses inside a reply belong to it; a draft that is not being played yet
  does not.

**You get** one message per 320 ms of audio, as soon as the 15 ms after them have arrived too:

```json
{"type": "tick", "k": 29, "end_ms": 9600, "raw": "taken", "token": "taken", "rule": null, "p_eot": 0.0, "p_speak": 0.9999,
 "ms": 30.1, "events": [{"type": "turn_start", "start_ms": 8960, "how": "taken"}], "agg": "taken", "agg_rule": null}
```

| field | |
| --- | --- |
| `raw` | the model's most likely token: `silent` `speak` `third_party` `taken` `backchannel` `eager` `resumed` `turn_end` |
| `token` | the token after the decode chain (smoothed over two chunks, valid turns only); the events come from it |
| `p_eot`, `p_speak` | probability that the turn ends here (`eager` + `turn_end`), and that the caller is speaking |
| `ms` | time the server took for this chunk |
| `events` | what happened; usually nothing |
| `agg`, `agg_rule`, `rule` | for debugging: the token between the two stages of the decode chain, and why a stage changed it |

| event | what an agent does |
| --- | --- |
| `turn_start` (`start_ms`, `how`) | stop talking; the caller's turn began at `start_ms` |
| `eager` | the caller paused after a complete thought: draft a reply, do not play it yet |
| `resumed` | they went on: throw the draft away |
| `turn_end` (`trigger`) | play the reply. `model`: the model said so; `derived`: an eager end that was not taken back for 1 s; `timeout`: 1.9 s without speech after an unfinished thought |
| `context_reset` (`reason`, `ctx_ticks`) | nothing: after 290 s the model's memory starts afresh at the next quiet moment |

A `backchannel` ("mm-hm") while `playing` is on is no event: go on talking. While it is off, it starts a turn (`how`:
`recovered_bc`). `how`: `recovered` means that a turn ended without a start; it is opened at the latest speech.

`{"type": "error", "code": ..., "message": ...}` comes before the server closes a connection on its own: `bad_request`, `internal`
or `shutdown`.

Time is counted in samples, never by the wall clock: a recording may be sent at once, and a simulated call may take as long as it
likes.

## Speed

From the last sample of a chunk to the answer, calls streaming in real time, on one B200:

| calls at once | median | 99th percentile |
| ---: | ---: | ---: |
| 1 | 30 ms | 42 ms |
| 4 | 32 ms | 55 ms |
| 12 | 50 ms | 85 ms |

It can share a GPU with the speech model: while s2-pro spoke both sides of 12 simulated calls on the same B200, the median was
73 ms and the slowest of 200 chunks took 143 ms. Keep it away from a busy language model: next to one, the 99th percentile for 12
calls rose to 290 ms, and a few chunks took longer than the 320 ms they last.

## How it works

Every call has its own `AtdStreamingEngine` from the model repository, with its log-mel, decode chain and context resets. Only the
network inside it is shared (`engine.py`): the chunks that are waiting run in one forward pass, on a cache with a fixed place for
every call. `events.py` turns the decoded tokens into events, `server.py` is the WebSocket side.

A forward pass is thousands of small kernels, and most of its time goes into launching them, however many calls share it. Two
things keep it short: the recurrence of the Gated DeltaNet layers is solved for all tokens of a chunk at once, and the pass through
the language model is recorded as CUDA graphs when the server starts.
