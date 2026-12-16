"""Causal audio front end for Realtime1-Mini: streaming log-mel and incremental audio encoding.

The checkpoint was trained on ``build_whisper_log_mel(center=False)`` features: 16 kHz,
n_fft 400, hop 160, 128 slaney mel bins, log10, clamp to ``max - 8`` where ``max`` is
taken over the whole utterance, then ``(x + 4) / 4``; the waveform is zero-padded to a
multiple of 640 samples and the last STFT frame is dropped.

The whole-utterance maximum makes that non-causal (a later loud sound raises the floor
of earlier quiet frames), so online and offline both use this rule instead:

- frame ``t`` covers samples ``[t * hop, t * hop + n_fft)``; it is emitted once frame
  ``t + 1`` is complete too (one frame is always held back, 10 ms);
- each frame is clamped with the running maximum over frames ``0..t``;
- at the end of speech the tail is zero-padded to a multiple of 640 samples and the
  held-back last frame is discarded, so frame count and grid match training exactly.

Only the clamp differs from training (prefix maximum instead of utterance maximum).

Encoder: the CNN front end runs on independent 100-frame chunks (three stride-2
convolutions, 13 patches per full chunk) and every transformer layer attends to at most
255 earlier patches and none later, with positions counted from the start of the
utterance. A patch is final once every mel frame in its receptive field exists: all
patches of a full chunk, and the first ``r // 8`` patches of a chunk holding ``r`` frames.
Each push re-runs the encoder over the utterance's frames so far and commits the newly
final patches, so the committed patches equal those of encoding the whole utterance.
"""

from __future__ import annotations

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

from tws.model.adapter import AudioStream

SAMPLE_RATE = 16000
N_FFT = 400
HOP = 160
N_MELS = 128
PAD_MULTIPLE = 640
CHUNK_FRAMES = 100
PATCHES_PER_CHUNK = 13
CLAMP_RANGE = 8.0


def get_feat_extract_output_lengths(input_lengths: torch.Tensor | int) -> torch.Tensor | int:
    """Output patch count of the 3-layer stride-2 conv front end (13 patches per 100 mel frames)."""
    input_lengths_leave = input_lengths % 100
    feat_lengths = (input_lengths_leave - 1) // 2 + 1
    return ((feat_lengths - 1) // 2 + 1 - 1) // 2 + 1 + (input_lengths // 100) * 13


def load_audio(path: str) -> torch.Tensor:
    """Any libsndfile-readable file (wav, flac, mp3, ...) -> mono float32 tensor at 16 kHz."""
    data, rate = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(np.ascontiguousarray(data.mean(1)))
    return wav if rate == SAMPLE_RATE else AF.resample(wav, rate, SAMPLE_RATE)


class CausalLogMel:
    """Streaming log-mel under the causal rule in the module docstring."""

    def __init__(self, device: torch.device | str = "cpu") -> None:
        self.fb = AF.melscale_fbanks(
            n_freqs=N_FFT // 2 + 1,
            f_min=0.0,
            f_max=float(SAMPLE_RATE // 2),
            n_mels=N_MELS,
            sample_rate=SAMPLE_RATE,
            norm="slaney",
            mel_scale="slaney",
        ).to(device)
        self.window = torch.hann_window(N_FFT, device=device)
        self.buffer = torch.zeros(0, device=device)
        self.received = 0
        self.peak = torch.tensor(float("-inf"), device=device)

    def _emit(self) -> torch.Tensor:
        # Complete frames in the buffer, minus the newest one, which stays pending.
        n = (self.buffer.numel() - N_FFT) // HOP if self.buffer.numel() >= N_FFT else 0
        if n == 0:
            return torch.zeros(N_MELS, 0, device=self.buffer.device)
        segment = self.buffer[: (n - 1) * HOP + N_FFT]
        stft = torch.stft(
            segment, N_FFT, HOP, win_length=N_FFT, window=self.window, center=False,
            return_complex=True,
        )
        log = (self.fb.T @ stft.abs() ** 2).clamp(min=1e-10).log10()
        peak = torch.maximum(torch.cummax(log.amax(0), 0).values, self.peak)
        self.peak = peak[-1]
        self.buffer = self.buffer[n * HOP :]
        return (torch.maximum(log, peak - CLAMP_RANGE) + 4.0) / 4.0

    def push(self, waveform: torch.Tensor) -> torch.Tensor:
        """Feed mono 16 kHz samples; return newly complete frames [n_mels, k]."""
        waveform = waveform.to(self.buffer.device, torch.float32).flatten()
        self.received += waveform.numel()
        self.buffer = torch.cat([self.buffer, waveform])
        return self._emit()

    def flush(self) -> torch.Tensor:
        pad = -self.received % PAD_MULTIPLE
        self.received += pad
        self.buffer = torch.cat([self.buffer, self.buffer.new_zeros(pad)])
        frames = self._emit()
        self.buffer = self.buffer[:0]  # the pending frame is the one training drops
        return frames


def causal_log_mel(waveform: torch.Tensor) -> torch.Tensor:
    """Offline features under the same causal rule (one push plus flush)."""
    mel = CausalLogMel(waveform.device)
    return torch.cat([mel.push(waveform), mel.flush()], dim=1)


class FishOmniAudioStream(AudioStream):
    """Waveform in, committed causal audio patches (decoder hidden size) out.

    The log-mel runs on CPU; only the encoder runs on the model's device.
    """

    sample_rate = SAMPLE_RATE

    def __init__(self, encoder: torch.nn.Module) -> None:
        self.encoder = encoder
        self.device = next(encoder.parameters()).device
        self.mel = CausalLogMel()
        self.frames = torch.zeros(N_MELS, 0)
        self.committed = 0
        self.out_dim = encoder.config.output_dim

    @property
    def patches_per_second(self) -> float:
        return PATCHES_PER_CHUNK * SAMPLE_RATE / (HOP * CHUNK_FRAMES)

    def _final_count(self, done: bool) -> int:
        n = self.frames.shape[1]
        if done:
            return int(get_feat_extract_output_lengths(n))
        full, rest = divmod(n, CHUNK_FRAMES)
        # Patch j of a partial chunk reads frames up to 8j + 7 of that chunk.
        return full * PATCHES_PER_CHUNK + rest // 8

    @torch.no_grad()
    def push_frames(self, new_frames: torch.Tensor, done: bool = False) -> torch.Tensor:
        """Feed already computed mel frames [n_mels, k]; ``done`` marks the end of speech."""
        self.frames = torch.cat([self.frames, new_frames.cpu()], dim=1)
        target = self._final_count(done)
        if target <= self.committed:
            return torch.zeros(0, self.out_dim, device=self.device)
        lens = torch.tensor([self.frames.shape[1]], device=self.device)
        hidden = self.encoder(self.frames.to(self.device), lens).hidden_states
        patches = hidden[self.committed : target]
        self.committed = target
        return patches

    def push(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.push_frames(self.mel.push(waveform))

    def flush(self) -> torch.Tensor:
        return self.push_frames(self.mel.flush(), done=True)
