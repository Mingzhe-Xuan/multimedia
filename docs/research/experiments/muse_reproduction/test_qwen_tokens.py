import unittest

import torch
from transformers import Qwen2VLConfig

from .qwen_tokens import MuseQwen2VL


class QwenVisualTokenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        config = Qwen2VLConfig(
            text_config={
                'vocab_size': 32, 'hidden_size': 32, 'intermediate_size': 64,
                'num_hidden_layers': 1, 'num_attention_heads': 4, 'num_key_value_heads': 2,
                'rope_scaling': {'rope_type': 'default', 'mrope_section': [1, 1, 2]},
            },
            vision_config={
                'depth': 1, 'embed_dim': 16, 'hidden_size': 32, 'num_heads': 2, 'patch_size': 2,
            },
            image_token_id=11, video_token_id=12, vision_start_token_id=13,
            vision_end_token_id=14, pad_token_id=0, eos_token_id=31,
        )
        cls.model = MuseQwen2VL(config).eval()
        cls.pixels = torch.rand(64, 24)
        cls.grid = torch.tensor([[1, 8, 8]])
        cls.image, = cls.model.encode_images(cls.pixels, cls.grid)

    def test_preprojected_path_matches_native_pixel_decoder(self):
        prompt = torch.tensor([[2, 13] + [11] * 16 + [14, 4, 5]])
        native = self.model.generate(prompt, pixel_values=self.pixels, image_grid_thw=self.grid,
                                     attention_mask=torch.ones_like(prompt), do_sample=False,
                                     max_new_tokens=2, return_dict_in_generate=True, output_logits=True)
        preprojected = self.model.generate_from_visual_tokens(prompt, [self.image], max_new_tokens=2)
        torch.testing.assert_close(native.sequences, preprojected.sequences)
        self.assertEqual(len(native.logits), 2)
        for expected, actual in zip(native.logits, preprojected.logits, strict=True):
            torch.testing.assert_close(expected, actual)

    def test_same_reader_accepts_pooled_and_full_evidence(self):
        pooled = self.image.pool_scene(merge_size=2)
        self.assertEqual(pooled.values.shape, (9, 32))
        self.assertEqual(pooled.grid_thw, (1, 6, 6))
        prompt = torch.tensor([[2, 13] + [11] * 9 + [14, 13] + [11] * 16 + [14, 4, 5]])
        result = self.model.generate_from_visual_tokens(prompt, [pooled, self.image], max_new_tokens=1)
        self.assertEqual(result.logits[0].shape, (1, 32))
        self.assertTrue(result.logits[0].isfinite().all())


if __name__ == '__main__':
    unittest.main()
