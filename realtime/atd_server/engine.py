"""Many calls on one loaded model.

The model repository brings its own inference code. Its ``AtdStreamingEngine`` (streaming_engine.py) turns the audio of one call
into one decoded turn token per 320 ms chunk: log-mel front end, silent preroll, network, decode chain, context resets. It is
used here as it is, one engine per call. What this module adds is the sharing: inside each engine a ``CallModel`` takes the place
of the network and hands the chunk to ``SharedModel``, which keeps the state of all calls side by side and runs the chunks that
are waiting in one forward pass of the repository's network.
"""
from __future__ import annotations

import copy
import functools
import os
import sys
import threading
from concurrent.futures import Future
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import AttentionInterface

CHUNK_TOKENS = 8        # the network's input per chunk: turn slot, audio start, four audio embeddings, audio end, state


class SharedModel:
    """One loaded model for up to ``max_calls`` calls at once.

    ``open`` gives a call its engine. The ``step`` methods of the engines block, so each call runs them on a thread of its own;
    the forward passes of all of them meet here."""

    def __init__(self, model: str, max_calls: int, device: str = "cuda"):
        """``model``: a Hugging Face repository or a local copy of it; its Python files are imported from there."""
        if not os.path.isdir(model):
            from huggingface_hub import snapshot_download
            model = snapshot_download(model)
        sys.path.insert(0, os.path.abspath(model))
        from streaming_engine import AtdStreamingEngine

        AttentionInterface.register("grouped", grouped_attention)
        self.engine = AtdStreamingEngine(model, device=device, attn_implementation="grouped")
        self.network = self.engine.model
        for layer in self.network.model.language_model.layers:
            if layer.layer_type == "linear_attention":
                layer.linear_attn.forward = functools.partial(delta_net, layer.linear_attn)
        self.cache = CallCache(self.network.config.text_config, max_calls, self.engine.info()["hard_reset_chunks"] * CHUNK_TOKENS,
                               self.engine.device, self.engine.dtype)
        self.recorded: dict[tuple[int, int], tuple] = {}        # (calls, cache positions) -> inputs, CUDA graph, output
        self.max_calls, self.free = max_calls, list(range(max_calls))
        self.waiting: list[tuple] = []
        self.arrived = threading.Condition()
        self._warm_up()
        threading.Thread(target=self._serve, name="model", daemon=True).start()

    def open(self):
        """The engine of a new call, or None when all places are taken. Give it back with ``close``."""
        if not self.free:
            return None
        engine = copy.copy(self.engine)                         # shares everything but what reset() makes anew
        engine.model, engine.device = CallModel(self, self.free.pop(0)), torch.device("cpu")
        engine._turn_ids = engine._turn_ids.cpu()
        engine.reset()
        engine.mel.raw_log10 = functools.partial(recent_frames, engine.mel)
        return engine

    def close(self, engine) -> None:
        self.free.append(engine.model.place)

    def forward(self, place: int, length: int, ids: Tensor, mel: Tensor) -> Tensor:
        """One chunk of one call, run together with whatever else is waiting. Returns the scores of all tokens, on the CPU."""
        scores: Future = Future()
        with self.arrived:
            self.waiting.append((place, length, ids, mel, scores))
            self.arrived.notify()
        return scores.result()

    def _serve(self) -> None:
        while True:
            with self.arrived:
                self.arrived.wait_for(lambda: self.waiting)
                batch, self.waiting = self.waiting, []
            *inputs, results = zip(*batch)
            try:
                for result, scores in zip(results, self._forward(*inputs)):
                    result.set_result(scores)
            except Exception as e:  # noqa: BLE001 - raised again in the calls of this batch; the others go on
                for result in results:
                    result.set_exception(e)

    @torch.inference_mode()
    def _forward(self, places, lengths, ids, mels) -> Tensor:
        """``lengths``: the cache positions each call has filled; ``ids``: token ids ``[1, 8]``; ``mels``: ``[mels, 300]``."""
        n, engine, longest = len(places), self.engine, max(lengths) + CHUNK_TOKENS
        self.cache.clear([place for place, length in zip(places, lengths) if length == 0])
        embeddings = self.network.embed(
            input_ids=torch.cat(ids).to(engine.device), audio_features=torch.cat(mels, dim=1).to(engine.device),
            audio_feature_lens=engine._lens.repeat(n), audio_masks=engine._audio_mask.repeat(n, 1),
            audio_feature_masks=engine._feature_mask.repeat(n))
        inputs = embeddings, *(torch.tensor(list(x), device=engine.device) for x in (places, lengths))
        size = min((size for calls, size in self.recorded if calls == n and size >= longest), default=None)
        if size is None:
            return self._network(*inputs, longest).cpu()
        recorded_inputs, graph, scores = self.recorded[n, size]
        for mine, x in zip(recorded_inputs, inputs):
            mine.copy_(x)
        graph.replay()
        return scores.cpu()

    def _network(self, embeddings: Tensor, places: Tensor, lengths: Tensor, longest: int) -> Tensor:
        self.cache.select(places, lengths, longest)
        return self.network(inputs_embeds=embeddings, attention_mask=self.cache.mask, position_ids=self.cache.positions,
                            past_key_values=self.cache, use_cache=True, logits_to_keep=1).logits[:, -1].float()

    @torch.inference_mode()
    def _warm_up(self) -> None:
        """Run every batch size once; on CUDA, also record the network's pass for it as a CUDA graph. Launching a pass of 2,000
        kernels from Python takes several times as long as running them, and a replay launches them all at once."""
        engine, sizes = self.engine, range(self.max_calls, 0, -1)
        ids, mel = torch.zeros(1, CHUNK_TOKENS, dtype=torch.long), torch.zeros(engine.calibration.n_mels, engine.enc_frames)
        for n in sizes:
            self._forward(range(n), [0] * n, [ids] * n, [mel] * n)
        if engine.device.type != "cuda":
            return
        pool, hidden = torch.cuda.graph_pool_handle(), self.network.config.text_config.hidden_size
        for size in (self.cache.max_tokens, 8192, 2048):                # cache positions to read; the longest sizes the pool
            for n in sizes:
                inputs = (torch.zeros(n, CHUNK_TOKENS, hidden, device=engine.device, dtype=engine.dtype),
                          *(torch.zeros(n, dtype=torch.long, device=engine.device) for _ in range(2)))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool):
                    scores = self._network(*inputs, size)
                self.recorded[n, size] = inputs, graph, scores


class CallModel:
    """Stands in for the network inside the engine of one call, which uses these three methods of it."""

    def __init__(self, shared: SharedModel, place: int):
        self.shared, self.place, self.length = shared, place, 0

    def new_cache(self) -> None:
        self.length = 0                                         # the next chunk begins an empty context

    def embed(self, input_ids: Tensor, audio_features: Tensor, **_) -> tuple[Tensor, Tensor]:
        return input_ids, audio_features                        # embedded later, with the rest of the batch

    def __call__(self, inputs_embeds: tuple[Tensor, Tensor], **_) -> SimpleNamespace:
        scores = self.shared.forward(self.place, self.length, *inputs_embeds)
        self.length += CHUNK_TOKENS
        return SimpleNamespace(logits=scores[None, None], past_key_values=None)


def recent_frames(mel, lo: int, hi: int) -> Tensor:
    """In place of ``StreamingLogMel.raw_log10``, which keeps the frames of the whole call and joins them at every chunk: forget
    those before ``lo``, which no later window reads, so that a chunk costs the same after an hour as after a minute."""
    frames = torch.cat(mel._frames, dim=1)
    first = mel.frames_final - frames.shape[1]
    mel._frames = [frames[:, lo - first:]]
    return frames[:, lo - first:hi - first]


class CallCache:
    """The network's state with one place per call, in tensors of a fixed size. ``select`` picks the calls of the next forward
    pass; the layers then read and write their places."""

    def __init__(self, c, places: int, max_tokens: int, device, dtype):
        self.heads, self.max_tokens = c.num_key_value_heads, max_tokens
        qkv = 2 * c.linear_num_key_heads * c.linear_key_head_dim + c.linear_num_value_heads * c.linear_value_head_dim
        attention = {name: ((places * self.heads, max_tokens, c.head_dim), dtype) for name in ("keys", "values")}
        delta_net = {"inputs": ((places, c.linear_conv_kernel_dim - 1, qkv), dtype),
                     "memory": ((places, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim), torch.float32)}
        self.state = [{name: torch.zeros(shape, device=device, dtype=kind) for name, (shape, kind) in
                       (attention if layer == "full_attention" else delta_net).items()} for layer in c.layer_types]

    def clear(self, places: list[int]) -> None:
        """Empty contexts are all zeros. Old keys and values may stay where they are: the mask hides them."""
        for state in self.state if places else ():
            for name in state.keys() & {"inputs", "memory"}:
                state[name][torch.tensor(places, device=state[name].device)] = 0

    def select(self, places: Tensor, lengths: Tensor, longest: int) -> None:
        device, self.places, self.longest = places.device, places, longest
        self.rows = places[:, None] * self.heads + torch.arange(self.heads, device=device)      # [calls, key/value heads]
        self.positions = lengths[:, None] + torch.arange(CHUNK_TOKENS, device=device)           # [calls, tokens]
        self.mask = (torch.arange(longest, device=device) <= self.positions[..., None])[:, None]        # [calls, 1, tokens, longest]

    def has_previous_state(self) -> bool:                       # this and ``update`` are what the network asks of a cache
        return True

    def update(self, keys: Tensor, values: Tensor, layer: int) -> list[Tensor]:
        """Write the new keys and values, ``[calls, heads, tokens, d]``, and return all up to ``longest``."""
        for name, new in ("keys", keys), ("values", values):
            self.state[layer][name][self.rows[..., None], self.positions[:, None]] = new
        return [cache[:, :self.longest].index_select(0, self.rows.flatten()).unflatten(0, self.rows.shape)
                for cache in self.state[layer].values()]


def grouped_attention(module, query: Tensor, key: Tensor, value: Tensor, attention_mask: Tensor, scaling: float, **_):
    """The attention function of the network. Four query heads share a key/value head: they are stacked into one long head here,
    where the stock function would copy the whole cache four times."""
    stack = query.shape[1] // key.shape[1]
    out = F.scaled_dot_product_attention(query.reshape(len(query), key.shape[1], -1, query.shape[-1]), key, value,
                                         attn_mask=attention_mask.repeat(1, 1, stack, 1), scale=scaling)
    return out.reshape(query.shape).transpose(1, 2), None


def delta_net(layer, hidden_states: Tensor, cache_params: CallCache, **_) -> Tensor:
    """The forward pass of a Gated DeltaNet layer (``Qwen3_5GatedDeltaNet`` of transformers) for the tokens of one chunk. Without
    optional CUDA kernels the stock one takes most of the time of a step, for a loop over 64 tokens; here it is one solve."""
    state, places, T = cache_params.state[layer.layer_idx], cache_params.places, hidden_states.shape[1]
    # a short causal convolution over queries, keys and values; the last inputs are kept as the left context of the next chunk
    qkv = torch.cat([state["inputs"][places], layer.in_proj_qkv(hidden_states)], dim=1)
    state["inputs"][places] = qkv[:, T:]
    qkv = F.silu(F.conv1d(qkv.mT, layer.conv1d.weight, groups=qkv.shape[-1])).mT.float()
    q, k, v = (t.unflatten(-1, (-1, d)).transpose(1, 2) for t, d in zip(                        # [calls, heads, tokens, d]
        qkv.split([layer.key_dim, layer.key_dim, layer.value_dim], dim=-1), [layer.head_k_dim, layer.head_k_dim, layer.head_v_dim]))
    q, k = (t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6) for t in (q, k))           # unit length
    q, k = (t.repeat_interleave(layer.num_v_heads // layer.num_k_heads, dim=1) for t in (q, k))
    log_decay = -layer.A_log.float().exp() * F.softplus(layer.in_proj_a(hidden_states).float() + layer.dt_bias)
    out, state["memory"][places] = gated_delta_rule(q * layer.head_k_dim ** -0.5, k, v, log_decay.mT,
                                                    layer.in_proj_b(hidden_states).float().sigmoid().mT, state["memory"][places])
    out = layer.norm(out.transpose(1, 2).to(hidden_states.dtype).reshape(-1, layer.head_v_dim),
                     layer.in_proj_z(hidden_states).reshape(-1, layer.head_v_dim))
    return layer.out_proj(out.reshape(*hidden_states.shape[:2], -1))


def gated_delta_rule(q: Tensor, k: Tensor, v: Tensor, log_decay: Tensor, beta: Tensor, memory: Tensor) -> tuple[Tensor, Tensor]:
    """The recurrence of the layer, for all tokens of a chunk at once. Token by token it is

        memory <- exp(log_decay_t) memory;  delta_t = beta_t (v_t - k_t memory);  memory <- memory + k_t' delta_t;  out_t = q_t memory

    A token sees the deltas of the tokens before it through a unit lower-triangular matrix: one small triangular solve gives them
    all. ``q, k, v: [.., tokens, d]``, ``log_decay, beta: [.., tokens]``, ``memory: [.., d, d]``; returns outputs and new memory."""
    total, beta = log_decay.cumsum(-1), beta[..., None]
    decay = (total[..., :, None] - total[..., None, :]).exp().tril()        # from token j (column) to token t (row)
    start = total.exp()[..., None]                                          # from the old memory to token t
    delta = torch.linalg.solve_triangular((beta * decay * (k @ k.mT)).tril(-1), beta * (v - start * (k @ memory)),
                                          upper=False, unitriangular=True)
    out = start * (q @ memory) + (decay * (q @ k.mT)) @ delta
    return out, start[..., -1:, :] * memory + (decay[..., -1, :, None] * k).mT @ delta
