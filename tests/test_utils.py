"""
Test utils.py
"""
import csv
import tempfile
import unittest
from functools import partial
from pathlib import Path
from unittest import TestCase, mock

import requests

from pywhispercpp import utils
from pywhispercpp.model import Segment


class TestOutputFiles(TestCase):
    def test_output_files_are_utf8(self):
        text = "ٹیسٹ"  # Urdu for "test"
        expected = {
            utils.output_txt: f"{text}\n",
            utils.output_vtt: f"WEBVTT\n\n00:00:00.000 --> 00:00:02.500\n{text}\n\n",
            utils.output_srt: f"1\n00:00:00,000 --> 00:00:02,500\n{text}\n\n",
            utils.output_csv: f'0,2500,"{text}"\n',
        }
        # On Windows, Python before 3.15 uses the system code page when open() gets no encoding
        windows_open = partial(open, encoding="cp1252")
        for output, content in expected.items():
            with self.subTest(output.__name__), tempfile.TemporaryDirectory() as tmp:
                with mock.patch("pywhispercpp.utils.open", windows_open):
                    path = output([Segment(0, 250, text)], str(Path(tmp) / "speech"))
                self.assertEqual(Path(path).read_text(encoding="utf-8"), content)

    def test_csv_keeps_commas_and_quotes_in_the_text_column(self):
        texts = [
            "Well, hello there.",
            'She said "no" and left.',
            '"Yes," he said.',
            'It was 5"',
            " plain",
            "",
        ]
        segments = [
            Segment(i * 100, i * 100 + 50, text) for i, text in enumerate(texts)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = utils.output_csv(segments, str(Path(tmp) / "speech"))
            with open(path, encoding="utf-8", newline="") as file:
                rows = list(csv.reader(file))
        self.assertEqual(
            rows,
            [
                [str(i * 1000), str(i * 1000 + 500), text]
                for i, text in enumerate(texts)
            ],
        )


class TestDownloadModel(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.models_dir = Path(tmp.name)
        self.model_path = self.models_dir / "ggml-tiny.bin"

    def download(self, chunks, status=200):
        response = requests.Response()
        response.status_code = status
        response.iter_content = lambda chunk_size: chunks
        with mock.patch("pywhispercpp.utils.requests.get", return_value=response):
            return utils.download_model("tiny", self.models_dir)

    def test_model_gets_its_name_when_complete(self):
        def chunks():
            yield b"first"
            # a process that is killed here must not leave a file that looks like the model
            self.assertFalse(self.model_path.exists())
            yield b"second"

        self.assertEqual(self.download(chunks()), str(self.model_path.absolute()))
        self.assertEqual(self.model_path.read_bytes(), b"firstsecond")
        self.assertEqual(list(self.models_dir.iterdir()), [self.model_path])

    def test_overlapping_downloads_do_not_share_a_file(self):
        def chunks():
            yield b"first"
            self.download([b"first", b"second"])
            yield b"second"

        self.download(chunks())
        self.assertEqual(self.model_path.read_bytes(), b"firstsecond")
        self.assertEqual(list(self.models_dir.iterdir()), [self.model_path])

    def test_interrupted_download_leaves_no_file(self):
        def chunks(error):
            yield b"first"
            raise error

        for error in (KeyboardInterrupt, requests.ConnectionError):
            with self.subTest(error.__name__), self.assertRaises(error):
                self.download(chunks(error))
            self.assertEqual(list(self.models_dir.iterdir()), [])

    def test_error_page_is_not_saved_as_model(self):
        with self.assertRaises(requests.HTTPError):
            self.download([b"Service Unavailable"], status=503)
        self.assertEqual(list(self.models_dir.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
