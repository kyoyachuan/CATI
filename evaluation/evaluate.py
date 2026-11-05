#!/usr/bin/env python3
"""
Evaluate MISA on C-Ref-AVSBench.

The base model is loaded from the directory staged by prepare_base_model.py, the
audio encoder and projector are attached, and the fine-tuned weights are loaded
from a checkpoint. One row is written per expression: every column of the input
metadata, followed by the per-sample metrics, so the results file is
self-describing and analyze.py needs nothing else.

    python evaluate.py \
        --model-path ./base_model \
        --checkpoint ./checkpoints/misa_cati.pth \
        --metadata ./data/c-ref-avsbench_metadata.csv \
        --data-root ./refavs \
        --out results.csv

--audio selects what the model hears, with the frames, the expression and the
ground-truth mask unchanged:

    original          the clip's own soundtrack (default)
    silent            zeros
    swap              the soundtrack of a random clip from --swap-metadata,
                      by default the Unseen split, whose object categories are
                      disjoint from those of the evaluated scenes
    counterfactual    <--cf-root>/<aid>/audio.wav, the manipulated mixture of
                      the counterfactual paired test set

--subset restricts the run to one modality subset, which is how the silent and
swap conditions are reported.

Metadata columns used: vid, fid, exp, and aid for --audio counterfactual. Every
other column is carried through untouched, so the counterfactual metadata
schema needs no special handling. Columns added: miou, F_score, is_null (the
ground truth is empty, so both metrics hold the Null metric instead) and
abstained (no [SEG] token was produced, i.e. the model answered with a
rejection).
Expected layout:

    <data-root>/media/<vid>/frames/<i>.jpg      i = 0 .. frames-1
    <data-root>/media/<vid>/audio.wav
    <data-root>/gt_mask/<vid>/fid_<fid>/0000<i>.png
    <cf-root>/<aid>/audio.wav                  --audio counterfactual only
"""

import argparse
import os
import random

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import (AutoModel, AutoModelForCausalLM, AutoTokenizer,
                          Wav2Vec2FeatureExtractor)

import metrics

AUDIO_ENCODER = "m-a-p/MERT-v1-330M"
AUDIO_SR = 24000
AUDIO_SECONDS = 10
AUDIO_DIM = 1024
# MERT frames for a 10 s clip at 24 kHz
NUM_AUD_TOKENS = 749
MASK_SIZE = 256
ADDED_COLUMNS = frozenset({"miou", "F_score", "is_null", "abstained"})
MOD_SPLITS = ("Audio-Centric", "AV-Grounded", "Visual-Centric")
PREFIX_TEXT = "<image>Please segment "
POSTFIX_TEXT = " given the audio and video."


def add_special_tokens(model, tokenizer):
    tokenizer.add_tokens(['[SEG]', '<p>', '</p>', '<vp>', '</vp>'],
                         special_tokens=True)
    model.language_model.resize_token_embeddings(len(tokenizer))
    model.seg_token_idx = tokenizer.convert_tokens_to_ids('[SEG]')


def add_audio_tokens(model, tokenizer):
    added = tokenizer.add_tokens(['<AUD_CONTEXT>', '<aud>', '</aud>'],
                                 special_tokens=True)
    if added > 0:
        model.language_model.resize_token_embeddings(len(tokenizer))
    model.aud_context_token_id = tokenizer.convert_tokens_to_ids('<AUD_CONTEXT>')
    model.aud_start_token_id = tokenizer.convert_tokens_to_ids('<aud>')
    model.aud_end_token_id = tokenizer.convert_tokens_to_ids('</aud>')


def take(state_dict, prefix):
    return {k.replace(prefix, ''): v for k, v in state_dict.items() if prefix in k}


def build_model(args):
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype="auto", device_map="auto",
        trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path,
                                              trust_remote_code=True)

    state_dict = torch.load(args.checkpoint, weights_only=False)['state_dict']
    model.grounding_encoder.load_state_dict(
        take(state_dict, 'grounding_encoder.'), strict=False)
    model.text_hidden_fcs.load_state_dict(take(state_dict, 'text_hidden_fcs.'))

    model.audio_model = AutoModel.from_pretrained(
        AUDIO_ENCODER, trust_remote_code=True).cuda()
    llm_dim = model.language_model.config.hidden_size
    model.audio_projector = torch.nn.Sequential(
        torch.nn.LayerNorm(AUDIO_DIM),
        torch.nn.Linear(AUDIO_DIM, llm_dim),
        torch.nn.GELU(),
        torch.nn.Linear(llm_dim, llm_dim),
    ).cuda()
    model.audio_projector.load_state_dict(
        take(state_dict, 'mllm.model.audio_projector.'))

    add_special_tokens(model, tokenizer)
    add_audio_tokens(model, tokenizer)

    # the fine-tuned language model is a LoRA adapter over the base weights
    model.wrap_llm_lora()
    model.language_model.load_state_dict(
        take(state_dict, 'mllm.model.language_model.'), strict=False)
    model.language_model.merge_and_unload()

    model.use_audio = True
    model.num_aud_tokens = NUM_AUD_TOKENS
    model.sampled_frames = args.sampled_frames

    for module in (model.vision_model, model.language_model,
                   model.grounding_encoder, model.audio_model,
                   model.audio_projector, model.text_hidden_fcs, model.mlp1):
        module.to(torch.bfloat16)
    model.eval()
    return model, tokenizer


def load_waveform(path):
    """A 10 s mono waveform at AUDIO_SR. The clip is cropped or zero-padded at
    the file's own rate and resampled afterwards, which is the order used in
    training."""
    import librosa
    import soundfile as sf

    wav, sr = sf.read(path)
    if wav.ndim == 2:
        wav = wav[:, 0]
    want = AUDIO_SECONDS * sr
    if len(wav) > want:
        wav = wav[:want]
    elif len(wav) < want:
        wav = np.pad(wav, (0, want - len(wav)))
    if sr != AUDIO_SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=AUDIO_SR,
                               res_type="fft")[:AUDIO_SR * AUDIO_SECONDS]
    return wav


def silent_waveform():
    """Zeros of the same length. The feature extractor normalises by the
    standard deviation, so a constant signal stays constant."""
    return np.zeros(AUDIO_SR * AUDIO_SECONDS, dtype=np.float64)


def audio_features(wav, processor):
    values = processor(torch.from_numpy(wav), sampling_rate=AUDIO_SR,
                       return_tensors="pt").input_values
    return values.to(torch.bfloat16).cuda()


def build_swap_pool(args):
    """The clips the negative audio is drawn from. The default is the Unseen
    split, whose object categories do not appear in the evaluated scenes, so a
    drawn soundtrack cannot name the right object by accident."""
    pool = pd.read_csv(args.swap_metadata)
    if "vid" not in pool.columns:
        raise SystemExit(f"[fatal] {args.swap_metadata} has no vid column")
    if args.swap_split:
        if "split" not in pool.columns:
            raise SystemExit(f"[fatal] {args.swap_metadata} has no split column, "
                             "so --swap-split cannot be applied")
        pool = pool.loc[pool.split == args.swap_split]
    vids = sorted(pool.vid.unique())
    if not vids:
        raise SystemExit(f"[fatal] no clips in {args.swap_metadata} with "
                         f"split == {args.swap_split!r}")
    missing = {v for v in vids
               if not os.path.isfile(f"{args.data_root}/media/{v}/audio.wav")}
    if missing:
        print(f"[warn] {len(missing)} of {len(vids)} candidate clips have no "
              f"audio.wav and are dropped, e.g. {sorted(missing)[:3]}")
        vids = [v for v in vids if v not in missing]
    print(f"[info] swap pool: {len(vids)} clips from "
          f"{args.swap_split or 'every split'} of {args.swap_metadata}")
    return vids


def resolve_audio(args, row, swap_pool, rng):
    """The file to read for this row, or None for silence."""
    if args.audio == "silent":
        return None
    if args.audio == "swap":
        vid = rng.choice(swap_pool)
        while vid == row.vid and len(swap_pool) > 1:
            vid = rng.choice(swap_pool)
        return f"{args.data_root}/media/{vid}/audio.wav"
    if args.audio == "counterfactual":
        return f"{args.cf_root}/{row.aid}/audio.wav"
    return f"{args.data_root}/media/{row.vid}/audio.wav"


def load_sample(args, row):
    images, gt = [], []
    for i in range(args.frames):
        images.append(Image.open(
            f"{args.data_root}/media/{row.vid}/frames/{i}.jpg").convert('RGB'))
        mask = cv2.imread(
            f"{args.data_root}/gt_mask/{row.vid}/fid_{row.fid}/0000{i}.png")
        mask = cv2.cvtColor(cv2.resize(mask, (MASK_SIZE, MASK_SIZE)),
                            cv2.COLOR_BGR2GRAY)
        gt.append(torch.as_tensor(mask > 0, dtype=torch.float32))
    return images, torch.stack(gt).view(-1, 1, MASK_SIZE, MASK_SIZE)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-path", default="./base_model",
                   help="directory produced by prepare_base_model.py")
    p.add_argument("--checkpoint", required=True, help="fine-tuned weights (.pth)")
    p.add_argument("--metadata", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", default="results.csv")
    p.add_argument("--frames", type=int, default=10,
                   help="frames read per video")
    p.add_argument("--sampled-frames", type=int, default=10,
                   help="frames passed to the language model")
    p.add_argument("--audio", default="original",
                   choices=("original", "silent", "swap", "counterfactual"),
                   help="what the model hears, the rest of the input unchanged")
    p.add_argument("--swap-metadata",
                   help="--audio swap: metadata the negative audio is drawn from, "
                        "normally ../data/ref-avsbench_metadata.csv")
    p.add_argument("--swap-split", default="test_u",
                   help="--audio swap: split the pool is restricted to, "
                        "empty string for all of it")
    p.add_argument("--cf-root",
                   help="--audio counterfactual: directory holding <aid>/audio.wav")
    p.add_argument("--seed", type=int, default=0,
                   help="--audio swap: seed of the draw")
    p.add_argument("--subset", default=None, choices=MOD_SPLITS,
                   help="restrict the run to one modality subset")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--verbose", action="store_true",
                   help="print the prompt and the generated text per sample")
    args = p.parse_args()
    if args.audio == "swap" and not args.swap_metadata:
        p.error("--audio swap needs --swap-metadata")
    if args.audio == "counterfactual" and not args.cf_root:
        p.error("--audio counterfactual needs --cf-root")

    metadata = pd.read_csv(args.metadata).reset_index(drop=True)
    if args.subset is not None:
        if "mod_split" not in metadata.columns:
            raise SystemExit(f"[fatal] --subset needs a mod_split column, which "
                             f"{args.metadata} does not have")
        metadata = (metadata.loc[metadata.mod_split == args.subset]
                    .reset_index(drop=True))
        if metadata.empty:
            raise SystemExit(f"[fatal] no rows with mod_split == {args.subset!r}")
    if args.limit:
        metadata = metadata.head(args.limit)
    clash = ADDED_COLUMNS.intersection(metadata.columns)
    if clash:
        raise SystemExit(f"[fatal] {args.metadata} already has the column(s) "
                         f"{sorted(clash)}, which this script writes")
    required = ["vid", "fid", "exp"] + (["aid"] if args.audio == "counterfactual"
                                        else [])
    missing = [c for c in required if c not in metadata.columns]
    if missing:
        raise SystemExit(f"[fatal] {args.metadata} is missing {missing}")
    print(f"[info] {len(metadata)} expressions | audio: {args.audio} "
          f"| subset: {args.subset or 'all'}")

    rng = random.Random(args.seed)
    swap_pool = build_swap_pool(args) if args.audio == "swap" else None

    model, tokenizer = build_model(args)
    processor = Wav2Vec2FeatureExtractor.from_pretrained(AUDIO_ENCODER,
                                                        trust_remote_code=True)

    results = []
    for _, row in tqdm(metadata.iterrows(), total=len(metadata)):
        text = PREFIX_TEXT + row.exp.lower().replace('.', '') + POSTFIX_TEXT
        images, gt_masks = load_sample(args, row)
        audio_path = resolve_audio(args, row, swap_pool, rng)
        wav = silent_waveform() if audio_path is None else load_waveform(audio_path)
        audio = audio_features(wav, processor)

        with torch.no_grad():
            result = model.predict_forward(video=images, text=text, audio=audio,
                                           tokenizer=tokenizer)
        if args.verbose:
            tqdm.write(f"{text}\n  -> {result['prediction']}")

        abstained = len(result['logit_masks']) == 0
        if not abstained:
            pred = torch.stack([
                F.interpolate(m.unsqueeze(0).unsqueeze(0),
                              size=(MASK_SIZE, MASK_SIZE), mode='bilinear',
                              align_corners=False)
                for m in result['logit_masks'][0]
            ], dim=0).squeeze().view(-1, 1, MASK_SIZE, MASK_SIZE).float().cpu()
        else:
            # no [SEG] token was produced: the model abstained
            pred = torch.full((args.frames, 1, MASK_SIZE, MASK_SIZE), -1e4).cpu()

        record = row.to_dict()
        record["is_null"] = int(gt_masks.sum() == 0)
        record["abstained"] = int(abstained)
        if record["is_null"]:
            s = metrics.metric_s_for_null(pred).item()
            record["miou"] = record["F_score"] = s
            tqdm.write(f"S: {s:.03f}")
        else:
            record["miou"] = metrics.mask_iou(pred, gt_masks).item()
            record["F_score"] = metrics.Eval_Fmeasure(pred, gt_masks)
            tqdm.write(f"miou: {record['miou']:.03f} | F: {record['F_score']:.03f}")
        results.append(record)

    df = pd.DataFrame(results)
    df.to_csv(args.out, index=False)
    scope = args.audio + (f", {args.subset}" if args.subset else "")
    print(f"\n[{scope}] J {df.miou.mean():.04f} | F {df.F_score.mean():.04f} "
          f"| J&F {(df.miou.mean() + df.F_score.mean()) / 2:.04f} "
          f"| rejection rate {df.abstained.mean():.04f}")
    if args.audio in ("silent", "swap"):
        print("[note] J&F under a perturbed input is not a score: under silence "
              "the correct output is a rejection, and under a swapped "
              "soundtrack the expression has no valid referent")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()