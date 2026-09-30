import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from physmani_bench import io_utils


class IOUtilityTest(unittest.TestCase):
    def test_json_preserves_unicode_and_structure(self):
        data = {
            "description": "移动目标",
            "values": [1, 2.5, None, True],
        }

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"

            io_utils.write_json(data, path)

            text = path.read_text(encoding="utf-8")
            self.assertIn("移动目标", text)
            self.assertEqual(json.loads(text), data)

            path.write_text(
                '{"external": [3, false, null]}',
                encoding="utf-8",
            )
            self.assertEqual(
                io_utils.read_json(path),
                {"external": [3, False, None]},
            )

    def test_pickle_preserves_array_and_python_types(self):
        array = np.arange(12, dtype=np.float32).reshape(3, 4)
        data = {2: (array, b"payload")}

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.pkl"

            io_utils.write_pkl(data, path)

            with path.open("rb") as stream:
                loaded = pickle.load(stream)

            self.assertIsInstance(loaded[2], tuple)
            self.assertEqual(loaded[2][1], b"payload")
            self.assertEqual(loaded[2][0].dtype, array.dtype)
            np.testing.assert_array_equal(loaded[2][0], array)

            with path.open("wb") as stream:
                pickle.dump(data, stream)

            loaded = io_utils.read_pkl(path)

            self.assertIsInstance(loaded[2], tuple)
            self.assertEqual(loaded[2][1], b"payload")
            self.assertEqual(loaded[2][0].dtype, array.dtype)
            np.testing.assert_array_equal(loaded[2][0], array)

    def test_png_preserves_pixels_shape_and_dtype(self):
        pixels = np.array(
            [
                [[0, 1, 255], [20, 30, 40]],
                [[50, 60, 70], [128, 200, 254]],
            ],
            dtype=np.uint8,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"

            io_utils.write_image(pixels, path)

            with Image.open(path) as image:
                saved = np.array(image)

            np.testing.assert_array_equal(saved, pixels)
            self.assertEqual(saved.dtype, pixels.dtype)

            Image.fromarray(pixels).save(path)
            loaded = io_utils.read_image(path)

            np.testing.assert_array_equal(loaded, pixels)
            self.assertEqual(loaded.dtype, pixels.dtype)


if __name__ == "__main__":
    unittest.main()