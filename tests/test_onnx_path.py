import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from highlight_agent.preprocessing import shot_features


class OnnxPathTest(unittest.TestCase):
    def setUp(self):
        enter = self.enterContext
        root = Path(enter(tempfile.TemporaryDirectory(prefix='中文 目录 ')))
        self.model = root / 'shot_features.onnx'
        enter(patch.object(shot_features, '_MODEL', self.model))
        self.parse = enter(patch('cv2.dnn.readNetFromONNX'))

    def test_parser_receives_verified_bytes(self):
        data = b'\x00\xffONNX\x80'
        self.model.write_bytes(data)
        with patch.object(shot_features, '_SHA', hashlib.sha256(data).hexdigest()), \
             patch.object(hashlib, 'sha256', wraps=hashlib.sha256) as digest:
            self.assertIs(shot_features._encoder(), self.parse.return_value)
        digest.assert_called_once_with(data)
        self.parse.assert_called_once()
        buffer, = self.parse.call_args.args
        self.assertIsInstance(buffer, np.ndarray)
        self.assertEqual(buffer.dtype, np.uint8)
        self.assertIs(buffer.base, digest.call_args.args[0])
        self.assertEqual(buffer.tobytes(), data)

    def test_corrupt_file_is_not_parsed(self):
        self.model.write_bytes(b'corrupt')
        with self.assertRaises(ValueError):
            shot_features._encoder()
        self.parse.assert_not_called()

    def test_oversized_file_is_not_parsed_even_with_matching_digest(self):
        data = bytes(shot_features._MAX_MODEL_BYTES + 1)
        self.model.write_bytes(data)
        with patch.object(shot_features, '_SHA', hashlib.sha256(data).hexdigest()), \
             self.assertRaises(ValueError):
            shot_features._encoder()
        self.parse.assert_not_called()
