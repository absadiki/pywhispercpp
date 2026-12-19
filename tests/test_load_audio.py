#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Test Model._load_audio on WAV files that are not 16 kHz / 16-bit
"""
import math
import shutil
import struct
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import TestCase
from unittest import mock

try:
    import _pywhispercpp as pw  # noqa: F401
except ImportError:
    # the native extension is not needed to decode audio
    stub = mock.MagicMock()
    stub.WHISPER_SAMPLE_RATE = 16000
    sys.modules['_pywhispercpp'] = stub

from pywhispercpp.model import Model


def write_sine_wav(path, rate, sampwidth, channels, seconds=1.0):
    n = int(rate * seconds)
    peak = 2 ** (8 * sampwidth - 1) - 1
    frames = bytearray()
    for i in range(n):
        v = int(0.5 * peak * math.sin(2 * math.pi * 440 * i / rate))
        for _ in range(channels):
            frames += v.to_bytes(sampwidth, 'little', signed=True)
    with wave.open(str(path), 'wb') as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(rate)
        wf.writeframes(bytes(frames))


@unittest.skipIf(shutil.which('ffmpeg') is None, "ffmpeg is required to convert non-native WAV files")
class TestLoadAudio(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_44k_stereo_wav_is_resampled(self):
        # typical music-player / phone export: 44.1 kHz stereo
        path = self.dir / 'voice_44k.wav'
        write_sine_wav(path, 44100, 2, 2)
        audio = Model._load_audio(str(path))
        self.assertAlmostEqual(len(audio), 16000, delta=200)

    def test_24bit_wav_is_converted(self):
        # DAW / audio-interface recording: 48 kHz 24-bit mono
        path = self.dir / 'take1_24bit.wav'
        write_sine_wav(path, 48000, 3, 1)
        audio = Model._load_audio(str(path))
        self.assertAlmostEqual(len(audio), 16000, delta=200)
        self.assertGreater(float(abs(audio).max()), 0.3)


if __name__ == '__main__':
    unittest.main()
