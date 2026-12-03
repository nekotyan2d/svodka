import math
import unittest

from ml.embeddings.encoder import DIMENSIONS, MODEL_DIR, EmbeddingEncoder


@unittest.skipUnless((MODEL_DIR / "model.safetensors").is_file(), "download the pinned embedding model")
class EmbeddingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.encoder = EmbeddingEncoder()

    def test_normalized_vectors_and_similarity(self):
        first = self.encoder("В Казани открыли новую станцию метро", "")
        related = self.encoder("Новая станция метро приняла пассажиров в Казани", "")
        unrelated = self.encoder("Астрономы обнаружили новую экзопланету", "")
        self.assertEqual(len(first), DIMENSIONS)
        self.assertTrue(all(map(math.isfinite, first)))
        self.assertAlmostEqual(math.hypot(*first), 1.0, places=5)
        self.assertGreater(math.sumprod(first, related), math.sumprod(first, unrelated))
