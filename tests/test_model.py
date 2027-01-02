#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Test model.py
"""
import unittest
from pathlib import Path
from unittest import TestCase, mock

import _pywhispercpp as pw
import numpy as np
from pywhispercpp.model import Model, Segment

if __name__ == '__main__':
    pass

WHISPER_CPP_DIR = Path(__file__).parent.parent / 'whisper.cpp'

class TestModel(TestCase):
    audio_file = WHISPER_CPP_DIR/ 'samples/jfk.wav'
    model = Model("tiny", models_dir=str(WHISPER_CPP_DIR/'models'))

    def test_transcribe(self):
        segments = self.model.transcribe(str(self.audio_file))
        return self.assertIsInstance(segments, list) and \
               self.assertIsInstance(segments[0], Segment) if len(segments) > 0 else True

    def test_get_params(self):
        params = self.model.get_params()
        return self.assertIsInstance(params, dict)

    def test_lang_max_id(self):
        n = self.model.lang_max_id()
        return self.assertGreater(n, 0)

    def test_available_languages(self):
        av_langs = self.model.available_languages()
        return self.assertIsInstance(av_langs, list) and self.assertGreater(len(av_langs), 1)

    def test__load_audio(self):
        audio_arr = self.model._load_audio(str(self.audio_file))
        return self.assertIsNotNone(audio_arr)

    def test_auto_detect_language(self):
        detected_language, probs = self.model.auto_detect_language(str(self.audio_file))
        return self.assertIsInstance(detected_language, tuple) and self.assertEqual(detected_language[0], 'en')

    def test_failed_run_raises(self):
        for params in ({"vad": True, "vad_model_path": "missing.bin"}, {"audio_ctx": 99999}):
            for n_processors in (None, 2):
                with self.subTest(params=params, n_processors=n_processors):
                    model = Model("tiny", models_dir=str(WHISPER_CPP_DIR/'models'))
                    self.assertGreater(len(model.transcribe(str(self.audio_file))), 0)
                    with self.assertRaises(RuntimeError):
                        model.transcribe(str(self.audio_file), n_processors=n_processors, **params)

    def test_failed_run_raises_with_abort_callback(self):
        model = Model("tiny", models_dir=str(WHISPER_CPP_DIR/'models'))
        with self.assertRaises(RuntimeError):
            model.transcribe(str(self.audio_file), abort_callback=lambda: False,
                             vad=True, vad_model_path="missing.bin")

    def test_abort_returns_the_segments_so_far(self):
        audio = np.tile(self.model._load_audio(str(self.audio_file)), 6)  # 66 s, more than one window
        model = Model("tiny", models_dir=str(WHISPER_CPP_DIR/'models'))
        seen = []
        segments = model.transcribe(audio, new_segment_callback=seen.append, abort_callback=lambda: len(seen) > 0)
        self.assertGreater(len(segments), 0)
        self.assertEqual([s.text for s in segments], [s.text for s in seen])

    def test_failure_while_decoding(self):
        model = Model("tiny", models_dir=str(WHISPER_CPP_DIR/'models'))
        audio = model._load_audio(str(self.audio_file))
        for code in (-6, -8, -9):
            with self.subTest(code=code), mock.patch.object(pw, "whisper_full", return_value=code):
                with self.assertRaises(RuntimeError):
                    model.transcribe(audio)
                # the same codes stand for an abort
                self.assertEqual(model.transcribe(audio, abort_callback=lambda: True), [])

    def test_audio_without_a_full_frame(self):
        model = Model("tiny", models_dir=str(WHISPER_CPP_DIR/'models'))
        self.assertGreater(len(model.transcribe(str(self.audio_file))), 0)
        for size in (0, 40):
            for language in ("en", "auto"):
                with self.subTest(size=size, language=language):
                    self.assertEqual(model.transcribe(np.zeros(size, dtype=np.float32), language=language), [])

    def test_strided_audio(self):
        audio = self.model._load_audio(str(self.audio_file))
        left = np.stack([audio, np.zeros_like(audio)], axis=1)[:, 0]
        for n_processors in (None, 2):
            with self.subTest(n_processors=n_processors):
                expected = [s.text for s in self.model.transcribe(audio, n_processors=n_processors)]
                segments = self.model.transcribe(left, n_processors=n_processors)
                self.assertEqual([s.text for s in segments], expected)

        with self.subTest("auto_detect_language"):
            (language, prob), _ = self.model.auto_detect_language(audio)
            (left_language, left_prob), _ = self.model.auto_detect_language(left)
            self.assertEqual(left_language, language)
            self.assertAlmostEqual(left_prob, prob, places=3)

    def test_transposed_audio_keeps_its_memory_order(self):
        audio = self.model._load_audio(str(self.audio_file))
        transposed = np.stack([audio, np.zeros_like(audio)]).T
        for name, samples in (("whole", transposed), ("cropped", transposed[:-1600])):
            with self.subTest(name):
                expected = [s.text for s in self.model.transcribe(samples.ravel(order="F"))]
                segments = self.model.transcribe(samples)
                self.assertEqual([s.text for s in segments], expected)

    def test_context_params_dict_init(self):
        model = Model(
            "tiny",
            models_dir=str(WHISPER_CPP_DIR/'models'),
            context_params={"use_gpu": False, "flash_attn": False},
        )
        self.assertIsInstance(model, Model)

    def test_compat_alias_for_non_speech_tokens(self):
        model = Model(
            "tiny",
            models_dir=str(WHISPER_CPP_DIR/'models'),
            suppress_non_speech_tokens=True,
        )
        self.assertTrue(model.get_params()["suppress_nst"])

    def test_prompt_token_helper_exists(self):
        params = pw.whisper_full_default_params(
            pw.whisper_sampling_strategy.WHISPER_SAMPLING_GREEDY
        )
        params.set_prompt_tokens((1, 2, 3))
        self.assertEqual(params.prompt_n_tokens, 3)

    def test_model_metadata_bindings(self):
        self.assertIsInstance(pw.whisper_model_type_readable(self.model._ctx), str)
        self.assertGreater(pw.whisper_model_n_vocab(self.model._ctx), 0)
        self.assertGreater(pw.whisper_model_n_audio_ctx(self.model._ctx), 0)
        self.assertGreater(pw.whisper_model_n_text_ctx(self.model._ctx), 0)

    def test_speaker_turn_accessor_smoke(self):
        self.model.transcribe(str(self.audio_file))
        segment_count = pw.whisper_full_n_segments(self.model._ctx)
        self.assertGreater(segment_count, 0)
        self.assertIsInstance(
            pw.whisper_full_get_segment_speaker_turn_next(self.model._ctx, 0),
            bool,
        )


if __name__ == '__main__':
    unittest.main()
