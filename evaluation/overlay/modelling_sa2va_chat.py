# --------------------------------------------------------
# InternVL
# Copyright (c) 2024 OpenGVLab
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------
#
# Modified for MISA: an audio encoder and projector are attached at load time
# and an audio token span is inserted into the prompt, so that audio tokens are
# resolved alongside the image tokens. Inference only.
#
# Differences from the upstream file at the pinned revision:
#   * __init__ declares use_audio / wo_img / num_aud_tokens / sampled_frames
#   * generate() projects audio features onto the <AUD_CONTEXT> token span
#   * predict_forward() builds the audio token span and samples frames
#   * the training path (forward / _llm_forward) is removed

import warnings
from typing import List, Optional

import numpy as np
import torch.utils.checkpoint
import torchvision.transforms as T
import transformers
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.nn import functional as F
from torchvision.transforms.functional import InterpolationMode, to_pil_image
from transformers import (GenerationConfig, LlamaForCausalLM, Qwen2ForCausalLM,
                          StoppingCriteria, StoppingCriteriaList)
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import logging

from .configuration_sa2va_chat import Sa2VAChatConfig
from .modeling_intern_vit import InternVisionModel, has_flash_attn
from .sam2 import SAM2
from .templates import PROMPT_TEMPLATE

try:
    from .flash_attention import FlashAttention
    has_flash_attn = True
except ImportError:
    print('FlashAttention is not installed.')
    has_flash_attn = False

logger = logging.get_logger(__name__)


def version_cmp(v1, v2, op='eq'):
    import operator
    from packaging import version
    return getattr(operator, op)(version.parse(v1), version.parse(v2))


class StopWordStoppingCriteria(StoppingCriteria):
    def __init__(self, tokenizer, stop_word):
        self.tokenizer = tokenizer
        self.stop_word = stop_word
        self.length = len(stop_word)

    def __call__(self, input_ids, *args, **kwargs) -> bool:
        cur_text = self.tokenizer.decode(input_ids[0])
        cur_text = cur_text.replace('\r', '').replace('\n', '')
        return cur_text[-self.length:] == self.stop_word


def get_stop_criteria(tokenizer, stop_words=()):
    criteria = StoppingCriteriaList()
    for word in stop_words:
        criteria.append(StopWordStoppingCriteria(tokenizer, word))
    return criteria


class DirectResize:
    def __init__(self, target_length: int) -> None:
        self.target_length = target_length

    def apply_image(self, image: np.ndarray) -> np.ndarray:
        img = to_pil_image(image, mode='RGB')
        return np.array(img.resize((self.target_length, self.target_length)))


class Sa2VAChatModel(PreTrainedModel):
    config_class = Sa2VAChatConfig
    main_input_name = 'pixel_values'
    base_model_prefix = 'language_model'
    _no_split_modules = ['InternVisionModel', 'LlamaDecoderLayer',
                         'Qwen2DecoderLayer', 'SAM2']
    _supports_flash_attn_2 = True
    supports_gradient_checkpointing = True

    def __init__(self, config: Sa2VAChatConfig, vision_model=None,
                 language_model=None, use_flash_attn=True):
        super().__init__(config)
        assert version_cmp(transformers.__version__, '4.37.0', 'ge')

        image_size = config.force_image_size or config.vision_config.image_size
        patch_size = config.vision_config.patch_size
        self.patch_size = patch_size
        self.select_layer = config.select_layer
        self.template = config.template.replace('-', '_')
        self.num_image_token = int((image_size // patch_size) ** 2
                                   * (config.downsample_ratio ** 2))
        self.downsample_ratio = config.downsample_ratio
        self.ps_version = config.ps_version
        self.llm_arch_name = config.llm_config.architectures[0]

        use_flash_attn = use_flash_attn if has_flash_attn else False
        config.vision_config.use_flash_attn = bool(use_flash_attn)
        config.llm_config._attn_implementation = \
            'flash_attention_2' if use_flash_attn else 'eager'

        self.vision_model = vision_model if vision_model is not None \
            else InternVisionModel(config.vision_config)
        if language_model is not None:
            self.language_model = language_model
        elif self.llm_arch_name == 'Qwen2ForCausalLM':
            self.language_model = Qwen2ForCausalLM(config.llm_config)
        elif self.llm_arch_name == 'LlamaForCausalLM':
            self.language_model = LlamaForCausalLM(config.llm_config)
        else:
            raise NotImplementedError(f'{self.llm_arch_name} is not supported '
                                      'by this inference build.')

        vit_hidden_size = config.vision_config.hidden_size
        llm_hidden_size = config.llm_config.hidden_size
        self.mlp1 = nn.Sequential(
            nn.LayerNorm(vit_hidden_size * int(1 / self.downsample_ratio) ** 2),
            nn.Linear(vit_hidden_size * int(1 / self.downsample_ratio) ** 2,
                      llm_hidden_size),
            nn.GELU(),
            nn.Linear(llm_hidden_size, llm_hidden_size),
        )

        self.img_context_token_id = None
        self.conv_template = PROMPT_TEMPLATE[self.template]
        self.template = self.conv_template
        if hasattr(config, 'system_message'):
            self.system_message = config.system_message

        if config.use_backbone_lora:
            self.wrap_backbone_lora(r=config.use_backbone_lora,
                                    lora_alpha=2 * config.use_backbone_lora)
        if config.use_llm_lora:
            self.wrap_llm_lora(r=config.use_llm_lora,
                               lora_alpha=2 * config.use_llm_lora)

        self.grounding_encoder = SAM2()
        self.text_hidden_fcs = nn.Sequential(
            nn.Linear(llm_hidden_size, llm_hidden_size), nn.ReLU(inplace=True),
            nn.Linear(llm_hidden_size, self.grounding_encoder.hidden_dim),
            nn.Dropout(0.0),
        )

        self.init_prediction_config = False
        # set by the evaluation script after the audio encoder is attached
        self.use_audio = False
        self.wo_img = False
        self.num_aud_tokens = 749
        self.sampled_frames = 10

    def wrap_backbone_lora(self, r=128, lora_alpha=256, lora_dropout=0.05):
        self.vision_model = get_peft_model(self.vision_model, LoraConfig(
            r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
            target_modules=['attn.qkv', 'attn.proj', 'mlp.fc1', 'mlp.fc2']))

    def wrap_llm_lora(self, r=128, lora_alpha=256, lora_dropout=0.05,
                      use_dora=False):
        if self.llm_arch_name in ('Qwen2ForCausalLM', 'LlamaForCausalLM'):
            target_modules = ['self_attn.q_proj', 'self_attn.k_proj',
                              'self_attn.v_proj', 'self_attn.o_proj',
                              'mlp.gate_proj', 'mlp.down_proj', 'mlp.up_proj']
        else:
            raise NotImplementedError
        self.language_model = get_peft_model(self.language_model, LoraConfig(
            r=r, target_modules=target_modules, lora_alpha=lora_alpha,
            lora_dropout=lora_dropout, use_dora=use_dora, task_type='CAUSAL_LM'))
        self.language_model.enable_input_require_grads()

    def pixel_shuffle(self, x, scale_factor=0.5):
        n, w, h, c = x.size()
        x = x.view(n, w, int(h * scale_factor), int(c / scale_factor))
        x = x.permute(0, 2, 1, 3).contiguous()
        x = x.view(n, int(h * scale_factor), int(w * scale_factor),
                   int(c / (scale_factor * scale_factor)))
        if self.ps_version == 'v1':
            warnings.warn("ps_version 'v1' leaves the image transposed.")
        else:
            x = x.permute(0, 2, 1, 3).contiguous()
        return x

    def extract_feature(self, pixel_values):
        if self.select_layer == -1:
            vit_embeds = self.vision_model(
                pixel_values=pixel_values, output_hidden_states=False,
                return_dict=True).last_hidden_state
        else:
            vit_embeds = self.vision_model(
                pixel_values=pixel_values, output_hidden_states=True,
                return_dict=True).hidden_states[self.select_layer]
        vit_embeds = vit_embeds[:, 1:, :]
        h = w = int(vit_embeds.shape[1] ** 0.5)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], h, w, -1)
        vit_embeds = self.pixel_shuffle(vit_embeds, scale_factor=self.downsample_ratio)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], -1, vit_embeds.shape[-1])
        return self.mlp1(vit_embeds)

    @property
    def lm_head(self):
        return self.language_model.get_output_embeddings()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def get_output_embeddings(self):
        return self.language_model.get_output_embeddings()

    @torch.no_grad()
    def generate(
            self,
            pixel_values: Optional[torch.FloatTensor] = None,
            input_ids: Optional[torch.FloatTensor] = None,
            attention_mask: Optional[torch.LongTensor] = None,
            visual_features: Optional[torch.FloatTensor] = None,
            generation_config: Optional[GenerationConfig] = None,
            output_hidden_states: Optional[bool] = None,
            audio_values=None,
            **generate_kwargs,
    ) -> torch.LongTensor:
        device = self.device
        assert self.img_context_token_id is not None

        if visual_features is not None:
            vit_embeds = visual_features
        else:
            if isinstance(pixel_values, list) or pixel_values.ndim == 5:
                if isinstance(pixel_values, list):
                    pixel_values = [x.unsqueeze(0) if x.ndim == 3 else x
                                    for x in pixel_values]
                pixel_values = torch.cat(
                    [img.to(self.vision_model.dtype) for img in pixel_values], dim=0)
            vit_embeds = self.extract_feature(pixel_values.to(device))

        image_flags = (torch.sum(pixel_values, dim=(1, 2, 3)) != 0).long()
        vit_embeds = vit_embeds[image_flags == 1]

        input_embeds = self.language_model.get_input_embeddings()(input_ids.to(device))
        B, N, C = input_embeds.shape
        input_embeds = input_embeds.reshape(B * N, C)
        input_ids = input_ids.reshape(B * N)

        if not self.wo_img:
            selected = (input_ids == self.img_context_token_id)
            assert selected.sum() != 0
            input_embeds[selected] = vit_embeds.reshape(-1, C).to(input_embeds.device)

        # audio tokens occupy their own span in the prompt and are filled with
        # the projected encoder features
        if self.use_audio:
            audio_embeds = self.audio_model(
                input_values=audio_values, output_hidden_states=True
            ).hidden_states[-1]
            audio_embeds = audio_embeds.to(input_embeds.device).to(torch.bfloat16)
            audio_embeds = self.audio_projector(audio_embeds)
            selected = (input_ids == self.aud_context_token_id)
            input_embeds[selected] = audio_embeds.reshape(-1, C).to(input_embeds.device)

        input_embeds = input_embeds.reshape(B, N, C)
        outputs = self.language_model.generate(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask.to(device),
            generation_config=generation_config,
            output_hidden_states=output_hidden_states,
            use_cache=True,
            **generate_kwargs,
        )
        return outputs

    def preparing_for_generation(self, tokenizer, max_new_tokens=1024,
                                 torch_dtype=torch.bfloat16):
        if not hasattr(self, 'tokenizer'):
            self.tokenizer = tokenizer
        self.bot_name = 'BOT'
        self.stop_criteria = get_stop_criteria(
            tokenizer=self.tokenizer, stop_words=self.template.get('STOP_WORDS', []))
        self.gen_config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=(self.tokenizer.pad_token_id
                          if self.tokenizer.pad_token_id is not None
                          else self.tokenizer.eos_token_id),
        )
        self.init_prediction_config = True
        self.torch_dtype = torch_dtype
        self.extra_image_processor = DirectResize(target_length=1024)
        self.downsample_ratio = 0.5
        self.image_size = 448
        self.patch_size = 14
        self.patch_token = int((self.image_size // self.patch_size) ** 2
                               * (self.downsample_ratio ** 2))
        self.IMAGENET_MEAN = (0.485, 0.456, 0.406)
        self.IMAGENET_STD = (0.229, 0.224, 0.225)
        self.IMG_CONTEXT_TOKEN = '<IMG_CONTEXT>'
        self.IMG_START_TOKEN = '<img>'
        self.IMG_END_TOKEN = '</img>'
        self.AUD_CONTEXT_TOKEN = '<AUD_CONTEXT>'
        self.AUD_START_TOKEN = '<aud>'
        self.AUD_END_TOKEN = '</aud>'
        self.transformer = T.Compose([
            T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
            T.Resize((self.image_size, self.image_size),
                     interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=self.IMAGENET_MEAN, std=self.IMAGENET_STD),
        ])
        self.img_context_token_id = tokenizer.convert_tokens_to_ids('<IMG_CONTEXT>')
        self.seg_token_idx = tokenizer.convert_tokens_to_ids('[SEG]')

    def predict_forward(self, video=None, text=None, audio=None, past_text='',
                        tokenizer=None):
        if not self.init_prediction_config:
            assert tokenizer
            self.preparing_for_generation(tokenizer=tokenizer)

        pixel_values, extra_pixel_values = [], []
        ori_image_size = video[0].size
        for frame_idx, frame_image in enumerate(video):
            assert ori_image_size == frame_image.size
            g_image = self.extra_image_processor.apply_image(np.array(frame_image))
            extra_pixel_values.append(
                torch.from_numpy(g_image).permute(2, 0, 1).contiguous())
            if self.sampled_frames < len(video):
                if (frame_idx % int(len(video) / self.sampled_frames) == 0) \
                        and (len(pixel_values) < self.sampled_frames):
                    pixel_values.append(self.transformer(frame_image))
            elif frame_idx < self.sampled_frames:
                pixel_values.append(self.transformer(frame_image))

        pixel_values = torch.stack(pixel_values, dim=0).to(self.torch_dtype)
        g_pixel_values = torch.stack([
            self.grounding_encoder.preprocess_image(p) for p in extra_pixel_values
        ]).to(self.torch_dtype)
        num_image_tokens = self.patch_token
        num_frames = self.sampled_frames

        image_token_str = ''
        if not self.wo_img:
            image_token_str = (f'{self.IMG_START_TOKEN}'
                               f'{self.IMG_CONTEXT_TOKEN * num_image_tokens}'
                               f'{self.IMG_END_TOKEN}\n') * num_frames
            image_token_str = image_token_str.strip()

        aud_token_str = ''
        if self.use_audio:
            aud_token_str = (f'{self.AUD_START_TOKEN}'
                             f'{self.AUD_CONTEXT_TOKEN * self.num_aud_tokens}'
                             f'{self.AUD_END_TOKEN}\n') * int(audio.shape[0])
            aud_token_str = aud_token_str.strip()

        text = text.replace('<image>', image_token_str + aud_token_str)
        input_text = past_text + self.template['INSTRUCTION'].format(
            input=text, round=1, bot_name=self.bot_name)
        ids = self.tokenizer.encode(input_text)
        ret_past_text = self.tokenizer.decode(ids)
        ids = torch.tensor(ids).cuda().unsqueeze(0)

        generate_output = self.generate(
            pixel_values=pixel_values,
            input_ids=ids,
            attention_mask=torch.ones_like(ids, dtype=torch.bool),
            audio_values=audio,
            generation_config=self.gen_config,
            bos_token_id=self.tokenizer.bos_token_id,
            stopping_criteria=self.stop_criteria,
            output_hidden_states=True,
            return_dict_in_generate=True,
        )
        predict = self.tokenizer.decode(
            generate_output.sequences[0], skip_special_tokens=False).strip()
        ret_past_text = ret_past_text + self.tokenizer.decode(
            generate_output.sequences[0], skip_special_tokens=False)

        last_hidden_states = torch.cat(
            [item[-1][0] for item in generate_output.hidden_states], dim=0)
        seg_hidden_states = get_seg_hidden_states(
            last_hidden_states, generate_output.sequences[0][:-1],
            seg_id=self.seg_token_idx)
        all_seg_hidden_states = self.text_hidden_fcs(seg_hidden_states)

        ret_masks, logit_masks = [], []
        for seg_hidden_states in all_seg_hidden_states:
            seg_hidden_states = seg_hidden_states.unsqueeze(0)
            sam_states = self.grounding_encoder.get_sam2_embeddings(g_pixel_values)
            pred_masks = self.grounding_encoder.language_embd_inference(
                sam_states, [seg_hidden_states] * num_frames)
            w, h = ori_image_size
            masks = F.interpolate(pred_masks, size=(h, w), mode='bilinear',
                                  align_corners=False)[:, 0]
            logit_masks.append(masks)
            ret_masks.append((masks.sigmoid() > 0.5).cpu().numpy())

        return {'prediction': predict, 'prediction_masks': ret_masks,
                'past_text': ret_past_text, 'logit_masks': logit_masks}


def get_seg_hidden_states(hidden_states, output_ids, seg_id):
    seg_mask = output_ids == seg_id
    n_out = len(seg_mask)
    if n_out == 0:
        return hidden_states[0:0]
    return hidden_states[-n_out:][seg_mask]