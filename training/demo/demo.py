import argparse
import os

from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer

import torch
import cv2
try:
    from mmengine.visualization import Visualizer
except ImportError:
    Visualizer = None
    print("Warning: mmengine is not installed, visualization is disabled.")

import sys
sys.path.append("/home/kyoyachuan/Sa2VA/")
from projects.sa2va_audio_v2.models.beats.BEATs import BEATs, BEATsConfig

import random
import numpy as np
import soundfile as sf
import librosa
import torchaudio.compliance.kaldi as ta_kaldi


def add_aud_token(model, tokenizer):
    num_new_tokens = tokenizer.add_tokens(['<AUD_CONTEXT>', '<aud>', '</aud>'], special_tokens=False)
    if num_new_tokens > 0:
        model.language_model.resize_token_embeddings(len(tokenizer))
    model.aud_context_token_id = tokenizer.convert_tokens_to_ids('<AUD_CONTEXT>')


def process_audio_file(wav_path):
    # read wav
    #print(wav_path)
    wav, sr = sf.read(wav_path)
    if len(wav.shape) == 2:
        wav = wav[:, 0]
    if len(wav) > 30 * sr:
        max_start = len(wav) - 30 * sr
        start = random.randint(0, max_start)
        wav = wav[start: start + 30 * sr]
    if len(wav) < 30 * sr:
        pad_length = 30 * sr - len(wav)
        wav = np.pad(wav, (0, pad_length), mode='constant', constant_values=0.0)
    if sr != 16000:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000, res_type="fft")

    # beats
    raw_wav = torch.from_numpy(wav).to('cpu')
    waveform = raw_wav.unsqueeze(0) * 2 ** 15
    fbank = ta_kaldi.fbank(waveform, num_mel_bins=128, sample_frequency=16000, frame_length=25, frame_shift=10).to(torch.bfloat16)
    return fbank.unsqueeze(0)


def parse_args():
    parser = argparse.ArgumentParser(description='Video Reasoning Segmentation')
    parser.add_argument('image_folder', help='Path to image file')
    parser.add_argument('--model_path', default="ByteDance/Sa2VA-1B")
    parser.add_argument('--work-dir', default=None, help='The dir to save results.')
    parser.add_argument('--text', type=str, default="<image>Please describe the video content.")
    parser.add_argument('--select', type=int, default=-1)
    parser.add_argument('-c', type=str, default=None)
    args = parser.parse_args()
    return args


def visualize(pred_mask, image_path, work_dir):
    visualizer = Visualizer()
    img = cv2.imread(image_path)
    visualizer.set_image(img)
    visualizer.draw_binary_masks(pred_mask, colors='g', alphas=0.4)
    visual_result = visualizer.get_image()

    output_path = os.path.join(work_dir, os.path.basename(image_path))
    visual_result = cv2.resize(visual_result, (256, 256))
    cv2.imwrite(output_path, visual_result)


if __name__ == "__main__":
    cfg = parse_args()
    model_path = cfg.model_path
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
        # revision="1059a41774e0541f4d2a333ae8e9b97b64901f89"
    )
    model.use_audio = False

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )

    if cfg.c:
        pretrained_state_dict = torch.load(cfg.c)['state_dict']
        model.wrap_llm_lora()
        # model.vision_model.load_state_dict({k.replace('mllm.model.vision_model.', ''): v for k, v in pretrained_state_dict.items() if 'mllm.model.vision_model' in k})
        model.mlp1.load_state_dict({k.replace('mllm.model.mlp1.', ''): v for k, v in pretrained_state_dict.items() if 'mllm.model.mlp1' in k}, strict=False)
        model.grounding_encoder.load_state_dict({k.replace('grounding_encoder.', ''): v for k, v in pretrained_state_dict.items() if 'grounding_encoder' in k}, strict=False)
        model.text_hidden_fcs.load_state_dict({k.replace('text_hidden_fcs.', ''): v for k, v in pretrained_state_dict.items() if 'text_hidden_fcs' in k}, strict=False)

        if 'audvid' in cfg.c:
            audio_model = BEATs(BEATsConfig())
            # audio_model.load_state_dict(torch.load('/home/kyoyachuan/Sa2VA/pretrained/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt')['model'])
            audio_model.load_state_dict({k.replace('mllm.model.audio_model.', ''): v for k, v in pretrained_state_dict.items() if 'mllm.model.audio_model' in k}, strict=False)
            model.audio_model = audio_model
            audio_out_dim = audio_model.cfg.encoder_embed_dim
            llm_token_dim = model.language_model.config.hidden_size
            model.audio_projector = torch.nn.Sequential(
                torch.nn.LayerNorm(audio_out_dim),
                torch.nn.Linear(audio_out_dim, llm_token_dim),
                torch.nn.GELU(),
                torch.nn.Linear(llm_token_dim, llm_token_dim)
            )
            model.audio_projector.load_state_dict({k.replace('mllm.model.audio_projector.', ''): v for k, v in pretrained_state_dict.items() if 'mllm.model.audio_projector' in k}, strict=False)
            model.use_audio = True
            add_aud_token(model, tokenizer)

        if 'scratch' in cfg.c:
            internvl_language = AutoModelForCausalLM.from_pretrained(
                'OpenGVLab/InternVL2_5-1B',
                torch_dtype="auto",
                device_map="auto",
                trust_remote_code=True
            ).language_model
            model.language_model.load_state_dict(internvl_language.state_dict(), strict=False)
        model.language_model.load_state_dict({k.replace('mllm.model.language_model.', ''): v for k, v in pretrained_state_dict.items() if 'mllm.model.language_model' in k}, strict=False)
        model.language_model.merge_and_unload()

        if 'audonly' in cfg.c:
            model.wo_img = True

    image_files = []
    image_paths = []
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff"}
    for filename in sorted(list(os.listdir(cfg.image_folder))):
        if os.path.splitext(filename)[1].lower() in image_extensions:
            image_files.append(filename)
            image_paths.append(os.path.join(cfg.image_folder, filename))

    vid_frames = []
    for img_path in image_paths:
        img = Image.open(img_path).convert('RGB')
        vid_frames.append(img)

    aud_path = f"{cfg.image_folder.replace('frames', '')}/audio.wav"
    # aud_path = f"/eva_data2/chuan/REFAVS/media/null_c-6yS2h5egiqM_768000_778000/audio.wav"
    aud = process_audio_file(aud_path)

    if cfg.select > 0:
        img_frame = vid_frames[cfg.select - 1]

        print(f"Selected frame {cfg.select}")
        print(f"The input is:\n{cfg.text}")
        with torch.no_grad():
            result = model.predict_forward(
                image=img_frame,
                text=cfg.text,
                tokenizer=tokenizer,
            )
    else:
        print(f"The input is:\n{cfg.text}")
        with torch.no_grad():
            result = model.predict_forward(
                video=vid_frames,
                text=cfg.text,
                # audio=aud,
                tokenizer=tokenizer,
            )

    prediction = result['prediction']
    print(f"The output is:\n{prediction}")
    # print(result)

    if '[SEG]' in prediction or '[SEG]' in cfg.text and Visualizer is not None:
        _seg_idx = 0
        pred_masks = result['prediction_masks'][_seg_idx]
        for frame_idx in range(len(vid_frames)):
            pred_mask = pred_masks[frame_idx]
            if cfg.work_dir:
                os.makedirs(cfg.work_dir, exist_ok=True)
                visualize(pred_mask, image_paths[frame_idx], cfg.work_dir)
            else:
                os.makedirs('./temp_visualize_results', exist_ok=True)
                visualize(pred_mask, image_paths[frame_idx], './temp_visualize_results')
    else:
        pass
