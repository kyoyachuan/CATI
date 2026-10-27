import logging
import os
from typing import Literal

import torch
from datasets import Dataset as HFDataset
from datasets import DatasetDict
from mmengine import print_log
from PIL import Image
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
import torchaudio.compliance.kaldi as ta_kaldi

from xtuner.registry import BUILDER
from xtuner.dataset.huggingface import build_origin_dataset
import copy

from .encode_fn import video_lisa_encode_fn
import json
import random
import pycocotools.mask as maskUtils
import cv2
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
from transformers import Wav2Vec2FeatureExtractor

from audiomentations import AddGaussianSNR, RoomSimulator, Compose

processor = Wav2Vec2FeatureExtractor.from_pretrained("m-a-p/MERT-v1-330M", trust_remote_code=True)


SEG_QUESTIONS = [
    "Can you segment {exp} given the audio and video?",
    "Please segment {exp} given the audio and video.",
    "What is {exp} given the audio and video? Please respond with segmentation mask.",
    "What is {exp} given the audio and video? Please output segmentation mask.",

    "Can you segment {exp} given the audio and video",
    "Please segment {exp} given the audio and video",
    "What is {exp} given the audio and video? Please respond with segmentation mask",
    "What is {exp} given the audio and video? Please output segmentation mask",

    "Could you provide a segmentation mask for {exp} given the audio and video?",
    "Please identify and segment {exp} given the audio and video.",
    "Where is {exp} given the audio and video? Please respond with a segmentation mask.",
    "Can you highlight {exp} given the audio and video with a segmentation mask?",

    "Could you provide a segmentation mask for {exp} given the audio and video",
    "Please identify and segment {exp} given the audio and video",
    "Where is {exp} given the audio and video? Please respond with a segmentation mask",
    "Can you highlight {exp} given the audio and video with a segmentation mask",
]
    

ANSWER_LIST = [
    "It is [SEG].",
    "Sure, [SEG].",
    "Sure, it is [SEG].",
    "Sure, the segmentation result is [SEG].",
    "[SEG].",
]

NO_ANSWER_LIST = [
    "There is no segmentation result.",
    "Sorry, I can't provide a segmentation result.",
    "There is no existing segmentation result.",
    "There is no segmentation result available.",
    "There is no segmentation result.",
]


def process_audio_file(wav_path):
    wav_list = []
    for wav_file in wav_path:
        wav, sr = sf.read(wav_file)
        if len(wav.shape) == 2:
            wav = wav[:, 0]
        if len(wav) > 10 * sr:
            max_start = len(wav) - 10 * sr
            start = random.randint(0, max_start)
            wav = wav[start: start + 10 * sr]
        if len(wav) < 10 * sr:
            pad_length = 10 * sr - len(wav)
            wav = np.pad(wav, (0, pad_length), mode='constant', constant_values=0.0)
        if sr != 24000:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=24000, res_type="fft")
            wav = wav[:24000*10]
        raw_wav = torch.from_numpy(wav).to('cpu')
        if processor is not None:
            raw_wav = processor(raw_wav, sampling_rate=24000, return_tensors="pt").input_values.to(torch.bfloat16)
        wav_list.append(raw_wav)
    raw_wav = torch.cat(wav_list, dim=0)
    return raw_wav


class RAVSDataset(Dataset):
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)
    IMG_CONTEXT_TOKEN = '<IMG_CONTEXT>'
    IMG_START_TOKEN = '<img>'
    IMG_END_TOKEN = '</img>'

    FAST_IMG_CONTEXT_TOKEN = '<FAST_IMG_CONTEXT>'
    FAST_IMG_START_TOKEN = '<fast_img>'
    FAST_IMG_END_TOKEN = '</fast_img>'

    AUDIO_CONTEXT_TOKEN = '<AUD_CONTEXT>'
    AUDIO_START = '<aud>'
    AUDIO_END = '</aud>'

    def __init__(self,
                 data_dir,
                 use_audio=False,
                 wo_img=False,
                 extra_image_processor=None,
                 tokenizer=None,
                 sampled_frames=10,
                 offline_processed_text_folder=None,
                 template_map_fn=None,
                 max_length=2048,
                 lazy=True,
                 special_tokens=None,
                 frame_contiguous_sample=False,
                 use_fast=False,
                 arch_type: Literal['intern_vl', 'qwen'] = 'intern_vl',
                 preprocessor=None,
                 # only work if use_fast = True
                 n_fast_images=50,
                 fast_pool_size=4,
                 fast_token_after_question=False,
                 subset=None,
                 repeats=1,
    ):
        assert lazy is True
        self.tokenizer = BUILDER.build(tokenizer)
        self.sampled_frames = sampled_frames
        self.lazy = lazy
        self.max_length = max_length
        self.template_map_fn = template_map_fn
        if isinstance(self.template_map_fn, dict) and self.lazy:
            _type = self.template_map_fn['type']
            del self.template_map_fn['type']
            self.template_map_fn = _type(**self.template_map_fn)

        self.arch_type = arch_type
        if self.arch_type == 'qwen':
            self.IMG_CONTEXT_TOKEN = '<|image_pad|>'
            self.IMG_START_TOKEN = '<|vision_start|>'
            self.IMG_END_TOKEN = '<|vision_end|>'
        elif self.arch_type == 'llava':
            self.IMG_CONTEXT_TOKEN = '<image>'
            self.IMG_START_TOKEN = ''
            self.IMG_END_TOKEN = ''

        self.AUDIO_CONTEXT_TOKEN = '<AUD_CONTEXT>'
        self.AUDIO_START_TOKEN = '<aud>'
        self.AUDIO_END_TOKEN = '</aud>'

        self.data_dir = data_dir
        meta_path = f'{self.data_dir}/<csv_name>' # TODO: add path
        metadata = pd.read_csv(meta_path, header=0)
        self.metadata = metadata[metadata['split'] == 'train']  # split= train,test,val.
        if subset:
            self.metadata = self.metadata[(self.metadata[subset] == 1)&~(self.metadata['subcategory'].isna())]
        self.media_path = f'{self.data_dir}/media'
        self.label_path = f'{self.data_dir}/gt_mask'

        self.metadata = pd.concat([self.metadata] * repeats)

        if extra_image_processor is not None:
            self.extra_image_processor = BUILDER.build(extra_image_processor)
        self.down_ratio = 1

        self._system = ''

        self.downsample_ratio = 0.5
        if self.arch_type == 'llava':
            self.downsample_ratio = 1
        self.image_size = 448
        if self.arch_type == 'llava':
            self.image_size = 336
        patch_size = 14
        self.patch_token = int((self.image_size // patch_size) ** 2 * (self.downsample_ratio ** 2))
        if self.arch_type == 'qwen':
            self.patch_token = 1

        if preprocessor is None:
            self.transformer = T.Compose([
                T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
                T.Resize((self.image_size, self.image_size), interpolation=InterpolationMode.BICUBIC),
                T.ToTensor(),
                T.Normalize(mean=self.IMAGENET_MEAN, std=self.IMAGENET_STD)
            ])
            self.preprocessor = None
        else:
            self.transformer = None
            self.preprocessor = BUILDER.build(preprocessor)

        if special_tokens is not None:
            self.tokenizer.add_tokens(special_tokens, special_tokens=True)
        self.add_audio_token()

        self.use_fast = use_fast
        self.n_fast_images = n_fast_images
        self.fast_pool_size = fast_pool_size

        self.frame_contiguous_sample = frame_contiguous_sample

        # for visualization debug
        self.save_folder = './work_dirs/video_debug/'
        self.cur_number = 0

        # exist_thr
        self.exist_thr = 8
        self.fast_token_after_question = fast_token_after_question
        if self.fast_token_after_question:
            assert self.use_fast

        self.use_audio = use_audio
        self.wo_img = wo_img

    def add_audio_token(self):
        self.tokenizer.add_tokens([self.AUDIO_CONTEXT_TOKEN, self.AUDIO_START_TOKEN, self.AUDIO_END_TOKEN], special_tokens=True)

    def __len__(self):
        return len(self.metadata)

    @property
    def modality_length(self):
        length_list = []
        for _ in range(len(self.metadata)):
            cur_len = 10000
            length_list.append(cur_len)
        return length_list

    def json_file_preprocess(self, expression_file, mask_file):
        # prepare expression annotation files
        with open(expression_file, 'r') as f:
            expression_datas = json.load(f)['videos']

        metas = []
        anno_count = 0  # serve as anno_id
        vid2metaid = {}
        for vid_name in expression_datas:
            vid_express_data = expression_datas[vid_name]

            vid_frames = sorted(vid_express_data['frames'])
            vid_len = len(vid_frames)

            exp_id_list = sorted(list(vid_express_data['expressions'].keys()))
            for exp_id in exp_id_list:
                exp_dict = vid_express_data['expressions'][exp_id]
                meta = {}
                meta['video'] = vid_name
                meta['exp'] = exp_dict['exp']  # str
                meta['mask_anno_id'] = exp_dict['anno_id']

                if 'obj_id' in exp_dict.keys():
                    meta['obj_id'] = exp_dict['obj_id']
                else:
                    meta['obj_id'] = [0, ]  # Ref-Youtube-VOS only has one object per expression
                meta['anno_id'] = [str(anno_count), ]
                anno_count += 1
                meta['frames'] = vid_frames
                meta['exp_id'] = exp_id

                meta['length'] = vid_len
                metas.append(meta)
                if vid_name not in vid2metaid.keys():
                    vid2metaid[vid_name] = []
                vid2metaid[vid_name].append(len(metas) - 1)

        # process mask annotation files
        with open(mask_file, 'rb') as f:
            mask_dict = json.load(f)

        return vid2metaid, metas, mask_dict

    def create_img_to_refs_mapping(self, refs_train):
        img2refs = {}
        for ref in refs_train:
            img2refs[ref["image_id"]] = img2refs.get(ref["image_id"], []) + [ref, ]
        return img2refs

    def decode_mask(self, video_masks, image_size):
        ret_masks = []
        for masks in video_masks:
            mask_cv2 = cv2.imread(os.path.join(self.label_path, masks))
            mask_cv2 = cv2.resize(mask_cv2, (256, 256), interpolation=cv2.INTER_NEAREST)
            mask_cv2 = cv2.cvtColor(mask_cv2, cv2.COLOR_BGR2GRAY)
            mask_cv2 = torch.as_tensor(mask_cv2 > 0, dtype=torch.float32)
            ret_masks.append(mask_cv2)
        ret_masks = torch.stack(ret_masks, axis=0)

        ret_masks = ret_masks.unsqueeze(0) # (n, t, h, w)
        # ret_masks = F.interpolate(ret_masks, size=(self.image_size // self.down_ratio,
        #                           self.image_size // self.down_ratio), mode='nearest')
        ret_masks = ret_masks.flatten(0, 1)
        return ret_masks

    def dataset_map_fn(self, df_one_video, select_k=10):
        vid_ori, uid, fid, exp = df_one_video['vid'], df_one_video['uid'], df_one_video['fid'], df_one_video['exp']  # uid for vid.
        vid = uid.rsplit('_', 2)[0]  # TODO: use encoded id.
        subcategory = df_one_video['subcategory']

        images = []
        len_frames = 10
        selected_frame_indexes = np.random.choice(len_frames, select_k, replace=False)
        selected_frame_indexes.sort()

        fast_video_frames = None

        for selected_frame_index in selected_frame_indexes:
            images.append(os.path.join(vid, 'frames', str(selected_frame_index) + '.jpg'))

        # prepare masks
        if 'null' not in vid and 'nan' not in str(subcategory):
            video_masks = []
            for selected_mask_index in selected_frame_indexes:
                video_masks.append(os.path.join(vid, f'fid_{fid}', f'0000{str(selected_mask_index)}.png'))
        else:
            video_masks = None

        # prepare audio
        audio_path = []
        audio_path.append(os.path.join(self.media_path, vid, 'audio.wav'))

        # prepare text
        expressions = [exp, ]
        text_dict = self.prepare_text(select_k, expressions, num_image_tokens=self.patch_token, cat=subcategory, captions=captions, cond=cond, len_audio=len(audio_path), uid=df_one_video['uid'])

        ret = {'images': images, 'video_masks': video_masks, 'conversation': text_dict['conversation'],
               'fast_images': fast_video_frames, 'fast_video_masks': fast_video_masks, 'audio': audio_path}
        return ret

    def prepare_text(self, n_frames, expressions, num_image_tokens=256, n_fast_images=50, cat=None, captions=None, cond='vid', len_audio=1, uid=None):
        fast_frame_token_str = ''

        frame_token_str = ''
        if self.use_qformer:
            frame_token_str = f'{self.IMG_START_TOKEN}' \
                            f'{self.IMG_CONTEXT_TOKEN * 32}' \
                            f'{self.IMG_END_TOKEN}'
        elif not self.wo_img:
            frame_token_str = f'{self.IMG_START_TOKEN}' \
                            f'{self.IMG_CONTEXT_TOKEN * num_image_tokens}' \
                            f'{self.IMG_END_TOKEN}'
        after_question_str = ''

        audio_token_str = ''
        NUM_AUDIO_TOKENS = 749
        if self.use_audio:
            audio_token_str = f'{self.AUDIO_START_TOKEN}' \
                            f'{self.AUDIO_CONTEXT_TOKEN * NUM_AUDIO_TOKENS}' \
                            f'{self.AUDIO_END_TOKEN}'

        questions = []
        answers = []
        for i, exp in enumerate(expressions):
            exp = exp.replace('.', '').strip()
            question_template = random.choice(SEG_QUESTIONS)
            questions.append(question_template.format(exp=exp.lower()))

            if 'nan' in str(cat):
                answers.append(random.choice(NO_ANSWER_LIST))
            else:
                answers.append(random.choice(ANSWER_LIST))
        qa_list = []
        for i, (question, answer) in enumerate(zip(questions, answers)):
            if i == 0:
                frame_tokens = frame_token_str + '\n'
                frame_tokens = frame_tokens * n_frames
                frame_tokens = frame_tokens.strip()
                frame_tokens = fast_frame_token_str + frame_tokens

                audio_tokens = audio_token_str + '\n'
                audio_tokens = audio_tokens * len_audio
                audio_tokens = audio_tokens.strip()

                qa_list.append(
                    {'from': 'human', 'value': frame_tokens + audio_tokens + question + after_question_str}
                )
            else:
                qa_list.append(
                    {'from': 'human', 'value': question + after_question_str}
                )
            qa_list.append(
                {'from': 'gpt', 'value': answer}
            )

        input = ''
        conversation = []
        for msg in qa_list:
            if msg['from'] == 'human':
                input += msg['value']
            elif msg['from'] == 'gpt':
                conversation.append({'input': input, 'output': msg['value']})
                input = ''
            else:
                raise NotImplementedError

        # add system information
        conversation[0].update({'system': self._system})
        return {'conversation': conversation}

    def __getitem__(self, index):
        df_one_video = self.metadata.iloc[index]

        data_dict = self.dataset_map_fn(df_one_video, select_k=self.sampled_frames)

        assert 'images' in data_dict.keys()
        pixel_values = []
        extra_pixel_values = []
        num_video_tokens = None
        num_frame_tokens = None
        if data_dict.get('images', None) is not None:
            frames_files = data_dict['images']
            frames_files = [os.path.join(self.media_path, frame_file) for frame_file in frames_files]
            for fidx, frame_path in enumerate(frames_files):
                frame_image = Image.open(frame_path).convert('RGB')
                ori_width, ori_height = frame_image.size
                if self.extra_image_processor is not None:
                    g_image = np.array(frame_image)  # for grounding
                    g_image = self.extra_image_processor.apply_image(g_image)
                    g_pixel_values = torch.from_numpy(g_image).permute(2, 0, 1).contiguous()
                    extra_pixel_values.append(g_pixel_values)

                if self.preprocessor is not None:
                    pass
                else:
                    frame_image = self.transformer(frame_image)
                    pixel_values.append(frame_image)

            if self.preprocessor is not None:
                if self.arch_type == 'qwen':
                    _data_dict = self.preprocessor(pixel_values, do_resize=True, size=(self.image_size, self.image_size))
                    _data_dict['pixel_values'] = torch.tensor(_data_dict['pixel_values'], dtype=torch.float)
                    _data_dict['image_grid_thw'] = torch.tensor(_data_dict['image_grid_thw'], dtype=torch.int)
                    num_frame_tokens = int(_data_dict['image_grid_thw'][0].prod() * (self.downsample_ratio ** 2))
                    num_frames = _data_dict['image_grid_thw'].shape[0]
                    num_video_tokens = num_frame_tokens * num_frames
                elif self.arch_type == 'llava':
                    _data_dict = self.preprocessor(pixel_values, do_resize=True, size=(self.image_size, self.image_size))
                    _data_dict['pixel_values'] = np.stack(_data_dict['pixel_values'], axis=0)
                    _data_dict['pixel_values'] = torch.tensor(_data_dict['pixel_values'], dtype=torch.float)
                else:
                    raise NotImplementedError
                data_dict.update(_data_dict)
            else:
                pixel_values = torch.stack(pixel_values, dim=0) # (n_f, 3, h, w)
                data_dict['pixel_values'] = pixel_values
            if self.extra_image_processor is not None:
                data_dict['g_pixel_values'] = extra_pixel_values
    
            # random drop patches, set pixel values to 0
            if random.random() < self.patch_drop and data_dict['gate_patch_drop']:
                box_x = random.randint(0, ori_width - 100)
                box_y = random.randint(0, ori_height - 100)
                for frame_idx, _ in enumerate(data_dict['pixel_values']):
                    data_dict['pixel_values'][frame_idx, :, box_y:box_y + 100, box_x:box_x + 100] = 0

            # process and get masks
            if data_dict['video_masks'] is not None:
                masks = self.decode_mask(data_dict['video_masks'], image_size=(ori_height, ori_width))
                data_dict['masks'] = masks
            else:
                data_dict['masks'] = None
        else:
            data_dict['pixel_values'] = torch.zeros(0, 3, self.image_size, self.image_size)
            data_dict['masks'] = None

        if data_dict.get('audio', None) is not None:
            data_dict['audio_values'] = process_audio_file(data_dict['audio'])
        else:
            data_dict['audio_values'] = None

        if num_video_tokens is not None:
            assert self.patch_token == 1
            input_str = data_dict['conversation'][0]['input']
            input_str = input_str.replace(self.IMG_CONTEXT_TOKEN, self.IMG_CONTEXT_TOKEN * num_frame_tokens)
            assert input_str.count(self.IMG_CONTEXT_TOKEN) == num_video_tokens
            data_dict['conversation'][0]['input'] = input_str

        result = self.template_map_fn(data_dict)
        data_dict.update(result)
        result = video_lisa_encode_fn(data_dict, tokenizer=self.tokenizer, max_length=self.max_length)
        data_dict.update(result)

        data_dict['type'] = 'video'
        return data_dict

    def visualization_debug(self, data_dict):
        save_folder = os.path.join(self.save_folder, 'sample_{}'.format(self.cur_number))
        if not os.path.exists(save_folder):
            os.mkdir(save_folder)
        self.cur_number += 1

        # images

        show_images = []

        pixel_values = data_dict['pixel_values']
        save_folder_image = os.path.join(save_folder, 'image')
        if not os.path.exists(save_folder_image):
            os.mkdir(save_folder_image)
        for i_image, image_pixel_value in enumerate(pixel_values):
            # print(image_pixel_value.shape)
            image_pixel_value[0] = image_pixel_value[0] * 0.2686
            image_pixel_value[1] = image_pixel_value[1] * 0.2613
            image_pixel_value[2] = image_pixel_value[2] * 0.2757
            image_pixel_value[0] = image_pixel_value[0] + 0.4814
            image_pixel_value[1] = image_pixel_value[1] + 0.4578
            image_pixel_value[2] = image_pixel_value[2] + 0.4082
            image_pixel_value = image_pixel_value * 255
            image_pixel_value = image_pixel_value.permute(1, 2, 0)
            image_pixel_value = image_pixel_value.to(torch.uint8).numpy()
            # print(os.path.join(save_folder_image, '{}.jpg'.format(i_image)))
            # print(image_pixel_value.shape)
            show_images.append(image_pixel_value)
            cv2.imwrite(os.path.join(save_folder_image, '{}.jpg'.format(i_image)), image_pixel_value)

        # text
        input_text = self.tokenizer.decode(data_dict['input_ids'], skip_special_tokens=False)
        with open(os.path.join(save_folder, 'text.json'), 'w') as f:
            json.dump([input_text], f)

        # masks
        save_folder_mask = os.path.join(save_folder, 'mask')
        if not os.path.exists(save_folder_mask):
            os.mkdir(save_folder_mask)
        n_frames = len(pixel_values)
        masks = data_dict['masks']
        _, h, w = masks.shape
        masks = masks.reshape(-1, n_frames, h, w)
        for i_obj, obj_masks in enumerate(masks):
            save_folder_mask_obj_folder = os.path.join(save_folder_mask, 'obj_{}'.format(i_obj))
            if not os.path.exists(save_folder_mask_obj_folder):
                os.mkdir(save_folder_mask_obj_folder)
            for i_frame, f_mask in enumerate(obj_masks):
                f_mask = f_mask.numpy()
                f_mask = f_mask * 255
                f_mask = np.stack([f_mask * 1, f_mask * 0, f_mask * 0], axis=2)
                f_mask = show_images[i_frame] * 0.3 + 0.7 * f_mask
                f_mask = f_mask.astype(np.uint8)
                cv2.imwrite(os.path.join(save_folder_mask_obj_folder, '{}.png'.format(i_frame)), f_mask)
        return
