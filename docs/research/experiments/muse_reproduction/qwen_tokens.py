from dataclasses import dataclass

import torch
from torch.nn.functional import adaptive_avg_pool2d
from transformers import Qwen2VLForConditionalGeneration


@dataclass(frozen=True)
class VisualTokens:
    values: torch.Tensor
    grid_thw: tuple[int, int, int]

    def pool_scene(self, merge_size):
        """Reduce a single projected image to a 3-by-3 spatial token grid."""
        time, height, width = self.grid_thw
        if time != 1:
            raise ValueError("Each Muse scene is represented by a single image")
        grid = self.values.reshape(height // merge_size, width // merge_size, -1)
        pooled = adaptive_avg_pool2d(grid.permute(2, 0, 1), (3, 3))
        return VisualTokens(pooled.permute(1, 2, 0).reshape(9, -1),
                            (1, 3 * merge_size, 3 * merge_size))


class MuseQwen2VL(Qwen2VLForConditionalGeneration):
    """Qwen2-VL vision projection and decoding with separately supplied tokens."""

    @torch.inference_mode()
    def encode_images(self, pixel_values, image_grid_thw):
        encoded = self.get_image_features(pixel_values, image_grid_thw)
        return tuple(VisualTokens(values, tuple(grid))
                     for values, grid in zip(encoded, image_grid_thw.tolist(), strict=True))

    @torch.inference_mode()
    def generate_from_visual_tokens(self, input_ids, images, *, max_new_tokens):
        """Decode one prompt with its visual placeholders expanded per image grid."""
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("Expected one Qwen input prompt")
        if not images:
            return self.generate(input_ids, attention_mask=torch.ones_like(input_ids),
                                 do_sample=False, max_new_tokens=max_new_tokens,
                                 return_dict_in_generate=True, output_logits=True)

        input_embeds = self.get_input_embeddings()(input_ids)
        values = torch.cat([image.values for image in images]).to(input_embeds)
        mask, _ = self.model.get_placeholder_mask(input_ids, input_embeds, image_features=values)
        input_embeds = input_embeds.masked_scatter(mask, values)
        grid = input_ids.new_tensor([image.grid_thw for image in images])
        return self.generate(input_ids, inputs_embeds=input_embeds, image_grid_thw=grid,
                             attention_mask=torch.ones_like(input_ids), do_sample=False,
                             max_new_tokens=max_new_tokens, return_dict_in_generate=True,
                             output_logits=True)

    def prepare_inputs_for_generation(self, input_ids, *, inputs_embeds=None,
                                      image_grid_thw=None, cache_position=None, **kwargs):
        if inputs_embeds is not None and image_grid_thw is not None and cache_position[0] == 0:
            # In the embedding prefill, the upstream generation helper removes
            # input_ids before computing positions. Use the original image slots.
            vision_positions, rope_deltas = self.model.get_rope_index(
                input_ids, image_grid_thw=image_grid_thw, attention_mask=kwargs['attention_mask'])
            self.model.rope_deltas = rope_deltas
            text_positions = cache_position.view(1, 1, -1)
            kwargs['position_ids'] = torch.cat((text_positions, vision_positions), dim=0)
        return super().prepare_inputs_for_generation(
            input_ids, inputs_embeds=inputs_embeds, image_grid_thw=image_grid_thw,
            cache_position=cache_position, **kwargs)
