from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoProcessor, GenerationMixin

from .qwen_tokens import MuseQwen2VL, VisualTokens


@dataclass(frozen=True)
class Generation:
    text: str
    first_logits: object


class Backbone:
    """Official vision projections and greedy language decoding for Muse."""

    def __init__(self, family, weights, device, *, max_pixels=448 * 448):
        self.family = family
        self.device = torch.device(device)
        self.dtype = torch.float32 if self.device.type == 'cpu' else torch.bfloat16
        self.max_pixels = max_pixels
        llama = family == 'videollama3'
        model_type = AutoModelForCausalLM if llama else MuseQwen2VL
        load_kwargs = {'local_files_only': True}
        if llama:
            load_kwargs['trust_remote_code'] = True
        self.processor = AutoProcessor.from_pretrained(weights, **load_kwargs)
        if llama:
            image_processor = self.processor.image_processor
            patch_width = image_processor.patch_size * self.processor.video_merge_size
            video_token_budget = max_pixels // (patch_width * patch_width)
            if video_token_budget < image_processor.min_tokens:
                raise ValueError('Pixel budget cannot fit the minimum VideoLLaMA3 video patch grid')
            image_processor.max_tokens = min(image_processor.max_tokens, video_token_budget)
        self.model = model_type.from_pretrained(weights, torch_dtype=self.dtype, **load_kwargs)
        self.model = self.model.to(self.device).eval()
        self.tokenizer = self.processor.tokenizer
        self.embedding = self.model.get_input_embeddings()
        self.hidden_size = self.embedding.weight.shape[-1]
        self.qwen_merge = self.model.config.vision_config.spatial_merge_size if not llama else 1

    @torch.inference_mode()
    def encode(self, rgb):
        if self.family == 'qwen2-vl':
            batch = self.processor.image_processor(images=[rgb], max_pixels=self.max_pixels,
                                                   return_tensors='pt')
            pixels = batch.pixel_values.to(device=self.device, dtype=self.dtype)
            tokens, = self.model.encode_images(pixels, batch.image_grid_thw.to(self.device))
        else:
            merge = self.processor.video_merge_size
            batch = self.processor.image_processor(images=[rgb], merge_size=merge,
                                                   return_tensors='pt')
            pixels = batch.pixel_values.to(device=self.device, dtype=self.dtype)
            values = self.model.encode_images(pixels, batch.grid_sizes.to(self.device),
                                              batch.merge_sizes.to(self.device))
            time, height, width = batch.grid_sizes[0].tolist()
            tokens = VisualTokens(values, (time, height // merge, width // merge))
        return VisualTokens(tokens.values.cpu(), tokens.grid_thw)

    def compress(self, tokens):
        return tokens.pool_scene(self.qwen_merge)

    @staticmethod
    def token_payload(tokens):
        return tokens.values.contiguous().view(torch.uint8).numpy().tobytes()

    def pool_payload(self, payload):
        tokens = torch.frombuffer(bytearray(payload), dtype=self.dtype).reshape(-1, self.hidden_size)
        return tokens.float().mean(dim=0).numpy()

    @torch.inference_mode()
    def embed(self, text):
        ids = self.tokenizer(text, add_special_tokens=False, return_tensors='pt').input_ids
        return self.embedding(ids.to(self.device)).float().mean(dim=(0, 1)).cpu().numpy()

    @torch.inference_mode()
    def generate(self, text, images, *, max_new_tokens):
        if self.family == 'qwen2-vl':
            blocks = ['<|vision_start|>' + '<|image_pad|>' * len(image.values) + '<|vision_end|>'
                      for image in images]
        else:
            blocks = ['<image>' * len(image.values) for image in images]
        conversation = [{'role': 'user', 'content': '\n'.join([*blocks, text])}]
        prompt = self.tokenizer.apply_chat_template(conversation, tokenize=False,
                                                    add_generation_prompt=True)
        ids = self.tokenizer(prompt, add_special_tokens=False, return_tensors='pt').input_ids.to(self.device)
        if self.family == 'qwen2-vl':
            output = self.model.generate_from_visual_tokens(ids, images, max_new_tokens=max_new_tokens)
        else:
            if ids.shape[1] + max_new_tokens > self.model.config.max_position_embeddings:
                raise ValueError('VideoLLaMA3 prompt and requested output exceed the checkpoint context')
            embeddings = self.embedding(ids)
            if images:
                positions = ids == self.model.config.image_token_index
                values = torch.cat([image.values for image in images]).to(embeddings)
                if positions.sum().item() != len(values):
                    raise ValueError('VideoLLaMA3 image-token count does not match the projected features')
                embeddings[positions] = values
            output = GenerationMixin.generate(
                self.model, ids, inputs_embeds=embeddings, attention_mask=torch.ones_like(ids),
                do_sample=False, max_new_tokens=max_new_tokens, return_dict_in_generate=True,
                output_logits=True)
        answer = self.tokenizer.decode(output.sequences[0, ids.shape[1]:], skip_special_tokens=True)
        return Generation(answer.strip(), output.logits[0][0].float().cpu().numpy())
