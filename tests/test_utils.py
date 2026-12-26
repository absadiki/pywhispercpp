"""
Test utils.py
"""
import tempfile
import unittest
from functools import partial
from pathlib import Path
from unittest import TestCase, mock

from pywhispercpp import utils
from pywhispercpp.model import Segment


class TestOutputFiles(TestCase):
    def test_output_files_are_utf8(self):
        text = "ٹیسٹ"  # Urdu for "test"
        expected = {
            utils.output_txt: f"{text}\n",
            utils.output_vtt: f"WEBVTT\n\n00:00:00.000 --> 00:00:02.500\n{text}\n\n",
            utils.output_srt: f"1\n00:00:00,000 --> 00:00:02,500\n{text}\n\n",
            utils.output_csv: f'0, 2500, "{text}"\n',
        }
        # On Windows, Python before 3.15 uses the system code page when open() gets no encoding
        windows_open = partial(open, encoding="cp1252")
        for output, content in expected.items():
            with self.subTest(output.__name__), tempfile.TemporaryDirectory() as tmp:
                with mock.patch("pywhispercpp.utils.open", windows_open):
                    path = output([Segment(0, 250, text)], str(Path(tmp) / "speech"))
                self.assertEqual(Path(path).read_text(encoding="utf-8"), content)


if __name__ == "__main__":
    unittest.main()
