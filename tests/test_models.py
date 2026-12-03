import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from friday_gestures import models


class HandLandmarkerModelTests(unittest.TestCase):
    def test_downloads_and_atomically_installs_verified_model(self) -> None:
        model_data = b"test hand landmarker model"
        response = MagicMock()
        response.__enter__.return_value = response
        response.__exit__.return_value = False
        response.read.return_value = model_data

        with tempfile.TemporaryDirectory() as temporary_directory:
            cache_dir = Path(temporary_directory)
            with (
                patch.object(models, "MODEL_SHA256", hashlib.sha256(model_data).hexdigest()),
                patch.object(models, "urlopen", return_value=response) as urlopen,
            ):
                model_path = models.ensure_model_path(cache_dir)

            self.assertEqual(model_data, model_path.read_bytes())
            urlopen.assert_called_once_with(models.MODEL_URL, timeout=30)
            self.assertEqual(
                [models.MODEL_FILENAME],
                [path.name for path in cache_dir.iterdir()],
            )


if __name__ == "__main__":
    unittest.main()
