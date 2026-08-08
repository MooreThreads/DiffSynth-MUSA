"""MiniMax-H3 audio loading helpers that do not import torchaudio.

The MUSA PyTorch build in this project is not ABI compatible with the CPU
torchaudio wheel.  DiffSynth's official H3 loader only needs a 32 kHz stereo
waveform, so use imageio-ffmpeg's bundled binary for this isolated path.
"""

from __future__ import annotations

import subprocess
import warnings

import imageio
import imageio_ffmpeg
import numpy as np
import torch

from diffsynth.core.data.operators import DataProcessingOperator, FrameSamplerByRateMixin


class LoadMiniMaxH3Audio(DataProcessingOperator, FrameSamplerByRateMixin):
    """Decode the audio track and align it with the sampled video duration."""

    def __init__(
        self,
        num_frames: int = 124,
        time_division_factor: int = 17,
        time_division_remainder: int = 5,
        frame_rate: int = 24,
        fix_frame_rate: bool = True,
        sample_rate: int = 32000,
        channels: int = 2,
    ):
        FrameSamplerByRateMixin.__init__(
            self,
            num_frames,
            time_division_factor,
            time_division_remainder,
            frame_rate,
            fix_frame_rate,
        )
        self.sample_rate = sample_rate
        self.channels = channels

    def _target_samples(self, path: str) -> int:
        reader = imageio.get_reader(path)
        try:
            sampled_frames = self.get_num_frames(reader)
        finally:
            reader.close()
        return round(sampled_frames / self.frame_rate * self.sample_rate)

    def __call__(self, path: str):
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel", "error",
            "-i", path,
            "-vn",
            "-f", "f32le",
            "-acodec", "pcm_f32le",
            "-ac", str(self.channels),
            "-ar", str(self.sample_rate),
            "pipe:1",
        ]
        try:
            result = subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            samples = np.frombuffer(result.stdout, dtype=np.float32)
            if samples.size == 0 or samples.size % self.channels:
                raise RuntimeError(f"invalid decoded sample count: {samples.size}")
            waveform = torch.from_numpy(samples.reshape(-1, self.channels).T.copy())
            target_samples = self._target_samples(path)
            if waveform.shape[-1] > target_samples:
                waveform = waveform[..., :target_samples]
            elif waveform.shape[-1] < target_samples:
                waveform = torch.nn.functional.pad(waveform, (0, target_samples - waveform.shape[-1]))
            return waveform, self.sample_rate
        except Exception as error:
            warnings.warn(f"Cannot load MiniMax-H3 audio in {path}: {error}. The audio will be None.")
            return None
