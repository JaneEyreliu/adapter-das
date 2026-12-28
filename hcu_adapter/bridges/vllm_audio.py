# SPDX-License-Identifier: Apache-2.0
"""Decode PCM WAV only when vLLM's automatic decoders are unavailable."""
from __future__ import annotations

from contextlib import nullcontext
from functools import wraps
from io import BytesIO
from math import ceil, gcd
from pathlib import Path
import wave

import numpy as np


# torchaudio constructs several arrays of the same shape as its sinc kernel.
# Bound each FP32 grid to 4 MiB independently of the decoded PCM allowance.
_MAX_KERNEL_ELEMENTS = 1 << 20
_FILTER_WIDTH = 6
_ROLLOFF = 0.99


class _NativeWavRate(int):
    """Carry the fallback decode budget until Core knows the model rate."""

    def __new__(cls, rate, max_decode_bytes=None):
        value = super().__new__(cls, rate)
        value.max_decode_bytes = max_decode_bytes
        return value


def _check_output_bytes(frames, channels, source, target, limit):
    output_frames = (frames * target + source - 1) // source
    if limit is not None and output_frames * channels * 4 > limit:
        raise ValueError("Audio exceeds VLLM_MAX_AUDIO_DECODE_BYTES")


def _check_resample_size(source, target):
    divisor = gcd(source, target)
    source //= divisor
    target //= divisor
    width = ceil(_FILTER_WIDTH * source / (min(source, target) * _ROLLOFF))
    if target * (source + 2 * width) > _MAX_KERNEL_ELEMENTS:
        raise ValueError("WAV sample rate conversion exceeds the resampling kernel limit")


def _is_wav(path):
    if isinstance(path, BytesIO):
        header = path.getbuffer()[:12].tobytes()
    elif isinstance(path, (Path, str)) and Path(path).suffix.lower() == ".wav":
        with open(path, "rb") as source:
            header = source.read(12)
    else:
        return False
    return header[:4] == b"RIFF" and header[8:12] == b"WAVE"


def _read_wav(path, *, max_duration_s=None, max_decode_bytes=None, sr=None, mono=True):
    if isinstance(path, BytesIO):
        path.seek(0)
        stream = nullcontext(path)
    else:
        stream = open(path, "rb")
    try:
        with stream as source, wave.open(source, "rb") as handle:
            channels = handle.getnchannels()
            rate = handle.getframerate()
            width = handle.getsampwidth()
            count = handle.getnframes()
            if rate <= 0 or count <= 0 or width not in (1, 2, 3, 4):
                raise ValueError("Invalid or unsupported PCM WAV format")
            if max_duration_s is not None and count / rate > max_duration_s:
                raise ValueError("Audio exceeds maximum allowed duration (VLLM_MAX_AUDIO_DECODE_DURATION_S)")
            # Core reserves decoded float32 bytes, independent of container
            # overhead and source sample width. Check before reading any PCM.
            target = rate if sr is None else int(sr)
            if target <= 0:
                raise ValueError("Invalid target sample rate")
            if max_decode_bytes is not None and count * channels * 4 > max_decode_bytes:
                raise ValueError("Audio exceeds VLLM_MAX_AUDIO_DECODE_BYTES")
            if target != rate:
                _check_output_bytes(
                    count, 1 if mono else channels, rate, target, max_decode_bytes,
                )
                _check_resample_size(rate, target)
            # wave leaves the stream at the start of the first data payload.
            # getnframes() rounds down, even if the partial tail is absent
            # at EOF. Check the chunk's byte count, excluding RIFF padding.
            source.seek(-8, 1)
            header = source.read(8)
            expected = count * channels * width
            if (len(header) != 8 or header[:4] != b"data"
                    or int.from_bytes(header[4:], "little") != expected):
                raise ValueError("Truncated PCM WAV audio")
            frames = handle.readframes(count)
    except (wave.Error, EOFError, RuntimeError) as exc:
        # wave raises RuntimeError when skipping a chunk past the RIFF boundary.
        raise ValueError("Invalid or unsupported PCM WAV audio") from exc
    if len(frames) != expected:
        raise ValueError("Truncated PCM WAV audio")
    if width == 1:
        values = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128) / 128
    elif width == 2:
        values = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        packed = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
        values = (
            packed[:, 0].astype(np.int32)
            | (packed[:, 1].astype(np.int32) << 8)
            | (packed[:, 2].astype(np.int32) << 16)
        )
        values = np.where(values & 0x800000, values - 0x1000000, values)
        values = values.astype(np.float32) / 8388608.0
    else:
        values = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    return values.reshape(-1, channels).T, rate


def _resample(data, native_sr, target_sr):
    # Core limits CPU threads and disables oneDNN before worker forks.
    from vllm.multimodal.audio import resample_audio_torchaudio

    return resample_audio_torchaudio(data, orig_sr=native_sr, target_sr=target_sr)


def _wav_load_audio(path, *, sr=22050, mono=True, max_duration_s=None, max_decode_bytes=None):
    data, native_sr = _read_wav(
        path, max_duration_s=max_duration_s, max_decode_bytes=max_decode_bytes,
        sr=sr, mono=mono,
    )
    if mono and data.shape[0] > 1:
        data = data.mean(axis=0, keepdims=True)
    if sr is not None and int(sr) != native_sr:
        data = _resample(data, native_sr, int(sr))
        native_sr = int(sr)
    if sr is None:
        # AudioMediaIO defers conversion until the model's target rate is known.
        native_sr = _NativeWavRate(native_sr, max_decode_bytes)
    return data[0] if mono else data, native_sr


def install():
    try:
        from vllm.multimodal.media import audio as audio_media
    except ModuleNotFoundError as exc:
        if exc.name in ("vllm", "vllm.multimodal", "vllm.multimodal.media"):
            return False
        raise
    original = audio_media.load_audio
    if getattr(original, "_hcu_wav_fallback", False):
        return False
    from vllm.multimodal import audio as core_audio

    resample = core_audio.resample_audio_torchaudio
    if not getattr(resample, "_hcu_wav_guard", False):
        @wraps(resample)
        def checked_resample(audio, *, orig_sr, target_sr):
            if isinstance(orig_sr, _NativeWavRate):
                source, target = int(orig_sr), int(round(target_sr))
                if target <= 0:
                    raise ValueError("Invalid target sample rate")
                if source != target:
                    channels = 1 if audio.ndim == 1 else audio.shape[0]
                    _check_output_bytes(
                        audio.shape[-1], channels, source, target, orig_sr.max_decode_bytes,
                    )
                    _check_resample_size(source, target)
            return resample(audio, orig_sr=orig_sr, target_sr=target_sr)

        checked_resample._hcu_wav_guard = True
        core_audio.resample_audio_torchaudio = checked_resample

    @wraps(original)
    def load_audio(path, *, sr=22050, mono=True, max_duration_s=None,
                   max_decode_bytes=None, backend=None):
        options = dict(sr=sr, mono=mono, max_duration_s=max_duration_s,
                       max_decode_bytes=max_decode_bytes)
        try:
            return original(path, backend=backend, **options)
        except ImportError:
            # Preserve explicit backend requests and all Core validation
            # failures. A BytesIO alone says nothing about the container.
            if backend not in (None, "auto") or not _is_wav(path):
                raise
        return _wav_load_audio(path, **options)

    load_audio._hcu_wav_fallback = True
    audio_media.load_audio = load_audio
    return True
