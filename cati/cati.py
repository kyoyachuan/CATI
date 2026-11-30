#!/usr/bin/env python3
"""
CATI -- Counterfactual Audio-Text Intervention.

Builds a counterfactual training set for Referring Audio-Visual Segmentation:
the visual frames and the mask stay fixed while a manipulated audio mixture is
paired with a matched referring expression, so the correct target changes with
the audio alone.

  separate   split each soundtrack into vocal / non-vocal stems
  generate   manipulate and compose the counterfactual mixtures
  verify     check each mixture against its assigned keyword (off by default)

The training augmentation is generated over both Ref-AVS splits in one run,
each split paired with its own half of the MUSIC21 solo recordings, so a solo
recording heard during training never appears in a held-out mixture:

  generate --split train test_s --music-split MUSIC21/train.csv MUSIC21/test.csv

The counterfactual paired test set is the same stage over different stems. Its
sources are separated with OmniSep from each clip's own soundtrack
(omnisep/infer_omnisep.py), never with ht-demucs or from MUSIC21, so the two
sets share no part of their separation front-end:

  generate --stems omnisep --skip-sampling \
           --sep-set data/counterfactual_for_composition.csv

The pairing is implicit in the selection, there and in training alike: a video
contributes one row per annotated source, so each keyword composes one mixture
per source, and the mixtures of one video and keyword differ only in which
source the audio makes the referent. The two manual validation stages of the
test set are judgements rather than code, so the command above reproduces its
construction but not the released set.

See README.md for the layout and usage.
"""

import argparse
import json
import os
import random
import sys
import uuid
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore")

TARGET_SR = 24000
CLIP_SECONDS = 10
STRETCH_CROP_SECONDS = 60
VOCAL_SUBCATEGORIES = {"man", "woman", "boy", "girl"}

# The gain factor alpha and the stretch factor gamma are drawn from the same
# ranges by design, so target and reference are separated by a comparable
# relative margin in both the volume and the rhythm conditions.
HI_RANGE = (1.25, 1.50)
LO_RANGE = (0.30, 0.50)
MASK_SECONDS_RANGE = (1, 5)
FIRST_ONSET_RANGE = (3, 6)
LAST_OFFSET_RANGE = (6, 10)

# verification estimator settings
VERIFY_SR = 22050
VAD_TOP_DB = 40.0
VAD_FLOOR_DB = -65.0
MIN_ONSETS = 4
N_BOOT = 200

METADATA_COLUMNS = ["vid", "subcategory", "fid", "split", "aid", "exp", "type"]


def make_aid():
    """
    Row label joining a metadata row to its audio directory: a uuid4 followed by
    the generation time, as in the released metadata. It is never a model input.
    """
    return f"{uuid.uuid4()}_{datetime.now():%Y%m%d_%H%M%S}"

EXPRESSIONS = {
    "loudest_volume": [
        "The object making the loudest sound.",
        "The loudest volume object.",
        "The object with the highest volume.",
        "The object making most intense sound.",
    ],
    "lowest_volume": [
        "The object making the lowest sound.",
        "The lowest volume object.",
        "The object with the lowest volume.",
        "The object making the least intense sound.",
    ],
    "fastest_speed": [
        "The object making the fastest rhythm.",
        "The object with the fastest tempo.",
        "The object rhythm is faster over the time.",
        "The entity's rhythm accelerates over time.",
    ],
    "slowest_speed": [
        "The object making the slowest rhythm.",
        "The object with the slowest tempo.",
        "The object rhythm is slower over the time.",
        "The entity's rhythm decelerates over time.",
    ],
    "longest_duration": [
        "The object with the longest sound duration.",
        "The object making the longest sound duration.",
        "The object sounding continuously.",
        "The object sounding the longest.",
    ],
    "shortest_duration": [
        "The object with the shortest sound duration.",
        "The object making the shortest sound duration.",
        "The object sounding the shortest.",
        "The object sounding the shortest time.",
    ],
    "first_sounding": [
        "The first object making the sound.",
        "The first object emitting the sound.",
        "The first object producing the sound.",
        "The first object generating the sound.",
        "The first object creating the sound.",
        "The initial object making the sound.",
    ],
    "last_sounding": [
        "The last object making the sound.",
        "The last object emitting the sound.",
        "The last object producing the sound.",
        "The last object generating the sound.",
        "The last object creating the sound.",
        "The final object making the sound.",
    ],
    "sounding_source": [
        "The object making the sound.",
        "The object emitting the sound.",
        "The object producing the sound.",
        "The object generating the sound.",
        "The object creating the sound.",
        "The sounding object.",
        "The source of the audio.",
    ],
    "muted_instrument": [
        "The instrument is muted.",
        "The instrument didn't make any sound.",
        "The instrument beside the sounding object.",
        "The instrument is not making any sound.",
    ],
}


# Rhythm is sampling-path only: time-stretching needs clean solo recordings.
SEPARATION_TYPES = ["loudest_volume", "lowest_volume", "first_sounding",
                    "last_sounding", "longest_duration", "shortest_duration",
                    "sounding_source"]
ALL_TYPES = ["loudest_volume", "lowest_volume", "fastest_speed",
             "slowest_speed", "first_sounding", "last_sounding",
             "longest_duration", "shortest_duration", "sounding_source",
             "muted_instrument"]


# ----------------------------------------------------------------------------- #
# audio helpers
# ----------------------------------------------------------------------------- #
def load_mono(path, sr=TARGET_SR):
    import librosa
    y, file_sr = librosa.load(path, sr=None, mono=False)
    y = np.asarray(y)
    if y.ndim == 2:
        y = y[0]
    if file_sr != sr:
        y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
    return np.nan_to_num(y.astype(np.float32))


def random_crop(y, seconds, rng, sr=TARGET_SR):
    want = int(seconds * sr)
    if y.size <= want:
        return np.pad(y, (0, want - y.size))
    start = rng.randint(0, y.size - want)
    return y[start:start + want]


def pad_to_match(a, b):
    if a.size == b.size:
        return a, b
    n = max(a.size, b.size)
    return np.pad(a, (0, n - a.size)), np.pad(b, (0, n - b.size))


def mix(target, reference):
    target, reference = pad_to_match(target, reference)
    mixed = target + reference
    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    if peak > 1.0:
        mixed = mixed / peak
    return target, reference, mixed


def write_sample(out_root, aid, target, reference, mixed, sr=TARGET_SR):
    import soundfile as sf
    d = os.path.join(out_root, aid)
    os.makedirs(d, exist_ok=True)
    sf.write(os.path.join(d, "target.wav"), target, sr)
    if reference is not None:
        sf.write(os.path.join(d, "ref.wav"), reference, sr)
    sf.write(os.path.join(d, "audio.wav"), mixed, sr)


# ----------------------------------------------------------------------------- #
# state manipulation
# ----------------------------------------------------------------------------- #
def scale_volume(target, reference, rng, target_dominates):
    hi, lo = rng.uniform(*HI_RANGE), rng.uniform(*LO_RANGE)
    return (target * hi, reference * lo) if target_dominates \
        else (target * lo, reference * hi)


def stretch_rhythm(target, reference, rng, target_faster, sr=TARGET_SR):
    """
    Pitch-preserving time stretch. The operator maps duration T to T/gamma, so a
    longer excerpt is cropped first and the leading CLIP_SECONDS is retained;
    with gamma <= 1.5 a full window always exists.
    """
    import librosa
    hi, lo = rng.uniform(*HI_RANGE), rng.uniform(*LO_RANGE)
    g_t, g_r = (hi, lo) if target_faster else (lo, hi)
    want = int(CLIP_SECONDS * sr)
    out = []
    for y, g in ((target, g_t), (reference, g_r)):
        y = librosa.effects.time_stretch(y, rate=g)
        out.append(np.pad(y, (0, max(0, want - y.size)))[:want])
    return out[0], out[1]


def mask_duration(target, reference, rng, target_longer, sr=TARGET_SR):
    span = int(rng.randint(*MASK_SECONDS_RANGE) * sr)
    short, long_ = (reference, target) if target_longer else (target, reference)
    span = min(span, short.size)
    start = rng.randint(0, max(0, short.size - span))
    gated = np.zeros_like(short)
    gated[start:start + span] = short[start:start + span]
    return (long_, gated) if target_longer else (gated, long_)


def shift_onset(target, reference, rng, target_first, sr=TARGET_SR):
    reference = reference.copy()
    if target_first:
        cut = int(rng.randint(*FIRST_ONSET_RANGE) * sr)
        reference[:min(cut, reference.size)] = 0.0
    else:
        cut = int(rng.randint(*LAST_OFFSET_RANGE) * sr)
        reference[min(cut, reference.size):] = 0.0
    return target, reference


MANIPULATION = {
    "loudest_volume":    lambda t, r, g: scale_volume(t, r, g, True),
    "lowest_volume":     lambda t, r, g: scale_volume(t, r, g, False),
    "fastest_speed":     lambda t, r, g: stretch_rhythm(t, r, g, True),
    "slowest_speed":     lambda t, r, g: stretch_rhythm(t, r, g, False),
    "longest_duration":  lambda t, r, g: mask_duration(t, r, g, True),
    "shortest_duration": lambda t, r, g: mask_duration(t, r, g, False),
    "first_sounding":    lambda t, r, g: shift_onset(t, r, g, True),
    "last_sounding":     lambda t, r, g: shift_onset(t, r, g, False),
}


# ----------------------------------------------------------------------------- #
# stage 1: separation
# ----------------------------------------------------------------------------- #
def run_separate(args):
    import demucs.separate
    vids = sorted(pd.read_csv(args.videos)["vid"].astype(str).unique())
    for vid in tqdm(vids, desc="separating"):
        src = os.path.join(args.media_root, vid, "audio.wav")
        dst = os.path.join(args.media_root, vid, "stems")
        if not os.path.isfile(src):
            print(f"[warn] missing soundtrack: {vid}")
            continue
        if os.path.isfile(os.path.join(dst, "vocals.wav")) and not args.overwrite:
            continue
        os.makedirs(dst, exist_ok=True)
        demucs.separate.main(["--two-stems", "vocals", "-n", args.model,
                              "-o", dst, "--filename", "{stem}.{ext}", src])


# ----------------------------------------------------------------------------- #
# stage 2: generation
# ----------------------------------------------------------------------------- #
def read_selection(path, label, split=None):
    df = pd.read_csv(path)
    missing = {"vid", "fid", "subcategory"} - set(df.columns)
    if missing:
        sys.exit(f"[fatal] {path} is missing {sorted(missing)}")
    has_split = "split" in df.columns
    if not has_split:
        df["split"] = ""
    df["vid"] = df["vid"].astype(str)
    if split:
        if not has_split:
            sys.exit(f"[fatal] {path} has no split column, so --split "
                     f"{split!r} cannot be applied")
        before = len(df)
        available = sorted(df.split.dropna().unique())
        df = df.loc[df.split == split].reset_index(drop=True)
        if df.empty:
            sys.exit(f"[fatal] no rows with split == {split!r} in {path}; "
                     f"it holds {available}")
        print(f"[info] {label}: {len(df)} of {before} rows in split {split!r}, "
              f"over {df.vid.nunique()} videos")
    else:
        print(f"[info] {label}: {len(df)} rows over {df.vid.nunique()} videos")
    return df


def read_music_split(path):
    """
    The MUSIC21 recordings this run may draw from, one name per line.

    The training augmentation is generated from MUSIC21's train list and the
    counterfactual test set from its test list, so a solo recording heard during
    training never appears in a test mixture. The file is MUSIC21's own
    train.csv / test.csv; the extension and any directory are ignored, so .mp4
    and .wav names match the index either way.
    """
    names = pd.read_csv(path, header=None)[0].astype(str)
    allow = {os.path.splitext(os.path.basename(n))[0] for n in names}
    print(f"[info] music split: {len(allow)} recordings allowed from {path}")
    return allow


def load_solo_index(index_path, music_root, ext, allow=None):
    """
    Read the solo-recording index: {"videos": {category: [id, ...]}}.

    A recording is looked for at <music-root>/<category>/<id><ext> and then at
    <music-root>/<id><ext>; only files present on disk are kept. When `allow` is
    given, a recording outside it is dropped, which is what keeps the splits
    disjoint.
    """
    with open(index_path) as f:
        meta = json.load(f)
    videos = meta.get("videos", meta)
    index, found, listed, excluded = {}, 0, 0, 0
    for category, ids in videos.items():
        paths = []
        for vid in ids:
            listed += 1
            if allow is not None and vid not in allow:
                excluded += 1
                continue
            for rel in (os.path.join(category, vid + ext), vid + ext):
                if os.path.isfile(os.path.join(music_root, rel)):
                    paths.append(rel)
                    found += 1
                    break
        if paths:
            index[category] = paths
    if not index:
        sys.exit(f"[fatal] none of the {listed} indexed recordings were found "
                 f"under {music_root!r}; check --music-root and --music-ext"
                 + (f" (and --music-split, which excluded {excluded} of them)"
                    if excluded else ""))
    print(f"[info] solo recordings: {found}/{listed} found, "
          f"{len(index)} categories"
          + (f"; {excluded} excluded by the music split" if excluded else ""))
    return index


def solo_candidates(index, subcategory):
    """
    A Ref-AVS subcategory may name an index category only in part, so a category
    also matches when the subcategory is one of its underscore-separated
    components: guitar -> acoustic_guitar, bass -> electric_bass. Matching whole
    components rather than substrings keeps bass from also matching bassoon.
    """
    key = str(subcategory).lower()
    out = []
    for category, paths in index.items():
        parts = category.lower().replace("-", "_").split("_")
        if key == category.lower() or key in parts:
            out.extend(paths)
    return out


def stem_paths(args, row, by_video):
    """
    The target and reference stem of a row, by the front-end that separated it.

    demucs splits the soundtrack in two, so the reference is whichever half the
    target is not. OmniSep separates one stem per annotated source, so the
    reference is the video's other annotated source, named by the selection; the
    stems are then of two objects in the same scene rather than of a voice
    against everything else, which is what lets the rhythm and muted keywords be
    composed from them.
    """
    if args.stems == "omnisep":
        others = [c for c in by_video.get(row.vid, []) if c != row.subcategory]
        if len(others) != 1:
            return None, None
        d = os.path.join(args.media_root, row.vid, args.stems_dir)
        return (os.path.join(d, f"{row.subcategory}.wav"),
                os.path.join(d, f"{others[0]}.wav"))
    d = os.path.join(args.media_root, row.vid, "stems")
    vocal = os.path.join(d, "vocals.wav")
    other = os.path.join(d, "no_vocals.wav")
    return (vocal, other) if row.subcategory in VOCAL_SUBCATEGORIES else (other, vocal)


def emit(records, row, aid, keyword, rng):
    records.append(dict(vid=row.vid, subcategory=row.subcategory, fid=row.fid,
                        split=row.split, aid=aid,
                        exp=rng.choice(EXPRESSIONS[keyword]), type=keyword))


def generate_from_separation(df, args, rng, records):
    """
    One mixture per row and keyword, from stems of the row's own soundtrack.

    The pairing is implicit in the selection: a video contributes one row per
    annotated source, so the mixtures of one video and one keyword share the
    video, the frames and the referred attribute and differ only in which source
    the manipulated audio makes the referent. That group is a counterfactual
    pair, and nothing here treats it specially -- it is the selection that
    decides whether a group forms.

    Which keywords are available depends on the stems. The rhythm and muted
    keywords need a stem of a single source, which OmniSep gives and a demucs
    vocal / non-vocal split of a mixed soundtrack does not.
    """
    by_video = df.groupby("vid")["subcategory"].apply(lambda s: sorted(set(s)))
    keywords = ALL_TYPES if args.stems == "omnisep" else SEPARATION_TYPES
    for row in tqdm(list(df.itertuples(index=False)), desc=f"{args.stems} stems"):
        tgt_path, ref_path = stem_paths(args, row, by_video)
        if tgt_path is None:
            print(f"[warn] {row.vid}/{row.subcategory}: the video does not hold "
                  "exactly one other annotated source to use as the reference")
            continue
        try:
            target_full = load_mono(tgt_path)
            reference_full = load_mono(ref_path)
        except Exception as e:
            print(f"[warn] {row.vid}: cannot read stems ({type(e).__name__})")
            continue
        for keyword in keywords:
            aid = make_aid()
            try:
                if keyword == "sounding_source":
                    write_sample(args.out_root, aid, target_full.copy(), None,
                                 target_full.copy())
                elif keyword == "muted_instrument":
                    # the referred instrument is the silent one
                    write_sample(args.out_root, aid, np.zeros_like(reference_full),
                                 reference_full, reference_full.copy())
                else:
                    # A stem is as long as the clip, so under the rhythm
                    # operators the faster one ends before the window closes and
                    # is zero-padded to fill it; the sampling path crops a longer
                    # excerpt first and does not.
                    t, r = pad_to_match(target_full.copy(), reference_full.copy())
                    t, r = MANIPULATION[keyword](t, r, rng)
                    t, r, mixed = mix(t, r)
                    write_sample(args.out_root, aid, t, r, mixed)
            except Exception as e:
                print(f"[warn] {row.vid}/{keyword}: {type(e).__name__}")
                continue
            emit(records, row, aid, keyword, rng)


def generate_from_sampling(df, args, rng, records, solo_index):
    """The reference category is another category annotated in the same video,
    so the pair is within-scene and timbre alone cannot resolve it."""
    by_video = df.groupby("vid")["subcategory"].apply(lambda s: sorted(set(s)))
    for row in tqdm(list(df.itertuples(index=False)), desc="sampling path"):
        others = [c for c in by_video.get(row.vid, []) if c != row.subcategory]
        if not others:
            continue
        tgt_files = solo_candidates(solo_index, row.subcategory)
        ref_files = solo_candidates(solo_index, rng.choice(others))
        if not tgt_files or not ref_files:
            continue
        try:
            target_full = load_mono(os.path.join(args.music_root, rng.choice(tgt_files)))
            reference_full = load_mono(os.path.join(args.music_root, rng.choice(ref_files)))
        except Exception as e:
            print(f"[warn] {row.vid}: cannot read recordings ({type(e).__name__})")
            continue
        for keyword in ALL_TYPES:
            aid = make_aid()
            crop = STRETCH_CROP_SECONDS if keyword in ("fastest_speed", "slowest_speed") \
                else CLIP_SECONDS
            try:
                t = random_crop(target_full, crop, rng)
                r = random_crop(reference_full, crop, rng)
                if keyword == "sounding_source":
                    write_sample(args.out_root, aid, t, None, t.copy())
                elif keyword == "muted_instrument":
                    # the referred instrument is the silent one
                    write_sample(args.out_root, aid, np.zeros_like(r), r, r.copy())
                else:
                    t, r = MANIPULATION[keyword](t, r, rng)
                    t, r, mixed = mix(t, r)
                    write_sample(args.out_root, aid, t, r, mixed)
            except Exception as e:
                print(f"[warn] {row.vid}/{keyword}: {type(e).__name__}")
                continue
            emit(records, row, aid, keyword, rng)


def run_generate(args):
    rng = random.Random(args.seed)
    os.makedirs(args.out_root, exist_ok=True)

    # Each split is generated in turn with its own half of the solo recordings,
    # so a recording used in the training augmentation cannot appear in a test
    # mixture. Running without --music-split draws from the whole index, which
    # is only safe when a single split is being built.
    splits = args.split or [None]
    music = args.music_split or []
    if music and len(music) != len(splits):
        sys.exit(f"[fatal] {len(splits)} split(s) against {len(music)} "
                 "--music-split file(s); give one per split, in the same order")
    if args.split and not music:
        print(f"[warn] --split {' '.join(args.split)} without --music-split: "
              "the solo recordings are drawn from the whole index, so one used "
              "in another split's augmentation can reappear here")

    records = []
    for split, music_file in zip(splits, music or [None] * len(splits)):
        if split:
            print(f"\n[info] ---- split {split!r} "
                  f"{'(' + music_file + ')' if music_file else ''} ----")
        allow = read_music_split(music_file) if music_file else None
        if not args.skip_separation:
            generate_from_separation(
                read_selection(args.sep_set, "separation set", split),
                args, rng, records)
        if not args.skip_sampling:
            generate_from_sampling(
                read_selection(args.samp_set, "sampling set", split),
                args, rng, records,
                load_solo_index(args.music_index, args.music_root,
                                args.music_ext, allow))

    out = pd.DataFrame(records, columns=METADATA_COLUMNS)
    out.to_csv(args.out_metadata, index=False)
    print(f"\n[done] {len(out)} samples -> {args.out_metadata}")

    if args.verify:
        run_verify(argparse.Namespace(metadata=args.out_metadata,
                                      data_root=args.out_root, out=None,
                                      workers=args.workers, limit=0, split=None,
                                      seed=args.seed))


# ----------------------------------------------------------------------------- #
# stage 3: verification
# ----------------------------------------------------------------------------- #
# keyword -> (family, direction); +1 means the target must exceed the reference.
# The presence keywords have no reference stem and are never removed.
TYPE_SPEC = {
    "loudest_volume":    ("volume",   +1),
    "lowest_volume":     ("volume",   -1),
    "fastest_speed":     ("rhythm",   +1),
    "slowest_speed":     ("rhythm",   -1),
    "longest_duration":  ("duration", +1),
    "shortest_duration": ("duration", -1),
    "first_sounding":    ("onsetpos", -1),
    "last_sounding":     ("onsetpos", +1),
    "sounding_source":   ("skip",      0),
    "muted_instrument":  ("skip",      0),
}
NEUTRAL = {"volume": 0.0, "rhythm": 1.0, "duration": 0.0, "onsetpos": 0.0}
VIOLATION = {"volume": "volume_order_violated",
             "rhythm": "rhythm_order_violated",
             "duration": "duration_order_violated",
             "onsetpos": "onset_position_violated"}

_METER = {}
_ROOT = ""
_SEED = 0


def _load(path):
    import librosa
    y, _ = librosa.load(path, sr=VERIFY_SR, mono=True)
    return None if y.size == 0 else np.nan_to_num(y.astype(np.float32))


def loudness_db(y):
    import pyloudnorm as pyln
    if y.size >= int(0.5 * VERIFY_SR):
        try:
            if VERIFY_SR not in _METER:
                _METER[VERIFY_SR] = pyln.Meter(VERIFY_SR)
            val = _METER[VERIFY_SR].integrated_loudness(y)
            if np.isfinite(val):
                return float(val)
        except Exception:
            pass
    return 20.0 * np.log10(max(float(np.sqrt(np.mean(y ** 2))), 1e-10))


def activity(y):
    """Energy VAD -> (active seconds, first active time, last active time)."""
    import librosa
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    if rms.size == 0:
        return 0.0, np.nan, np.nan
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-10))
    peak = float(rms_db.max())
    if peak <= VAD_FLOOR_DB:
        return 0.0, np.nan, np.nan
    act = rms_db >= max(peak - VAD_TOP_DB, VAD_FLOOR_DB)
    if not act.any():
        return 0.0, np.nan, np.nan
    hop = 256.0 / VERIFY_SR
    idx = np.flatnonzero(act)
    return float(act.sum() * hop), float(idx[0] * hop), float(idx[-1] * hop)


def onset_rate(y, seed=0):
    """
    Inverse of the median inter-onset interval, with a bootstrap interval.

    The onset count is deliberately not normalised by the active duration: for
    percussive material the active time grows with the onset count, so the tempo
    cancels from that ratio. The median inter-onset interval is what scales under
    a time stretch. The interval lets a statistically indistinguishable pair be
    kept rather than failed.
    """
    import librosa
    onsets = librosa.onset.onset_detect(y=y, sr=VERIFY_SR, units="time",
                                        backtrack=False)
    if len(onsets) < 2:
        return np.nan, np.nan, np.nan, len(onsets)
    iois = np.diff(np.asarray(onsets, dtype=np.float64))
    iois = iois[iois > 1e-3]
    if iois.size == 0 or np.median(iois) <= 1e-6:
        return np.nan, np.nan, np.nan, len(onsets)
    rate = 1.0 / float(np.median(iois))
    if iois.size < 3:
        return rate, np.nan, np.nan, len(onsets)
    rng = np.random.default_rng(seed)
    meds = np.median(iois[rng.integers(0, iois.size, size=(N_BOOT, iois.size))], axis=1)
    meds = meds[meds > 1e-6]
    if meds.size == 0:
        return rate, np.nan, np.nan, len(onsets)
    lo, hi = np.percentile(1.0 / meds, [2.5, 97.5])
    return rate, float(lo), float(hi), len(onsets)


def verify_row(task):
    """
    Returns (verdict, reason), with verdict one of

      pass      the measured relation holds
      fail      the measured relation contradicts the keyword
      untested  the keyword asserts that a source is present rather than a
                relation between two sources, the stems do not support the
                estimator, or the interval straddles equality so the ordering
                cannot be settled either way

    Only the ordering is tested, so there is no threshold to tune. An untested
    sample is reported as untested rather than folded into pass, so the
    consistency rate can be quoted against a stated denominator. The reason is
    summarised in the printed report rather than written to the metadata, since
    what matters per row is the verdict. Verification is diagnostic: nothing is
    removed on its verdict.
    """
    aid, keyword = task
    family, direction = TYPE_SPEC.get(keyword, (None, 0))
    if family is None:
        return "untested", "unknown_type"
    if family == "skip":
        # no reference stem exists for a presence keyword, by construction
        return "untested", "no_ref_by_design"

    ref_path = os.path.join(_ROOT, aid, "ref.wav")
    if not os.path.isfile(ref_path):
        return "untested", "missing_ref"
    try:
        yt = _load(os.path.join(_ROOT, aid, "target.wav"))
        yr = _load(ref_path)
    except Exception:
        return "untested", "unreadable"
    if yt is None:
        return "untested", "target_empty"
    if yr is None:
        return "untested", "ref_empty"

    lo = hi = np.nan
    if family == "volume":
        lt, lr = loudness_db(yt), loudness_db(yr)
        if not (np.isfinite(lt) and np.isfinite(lr)):
            return "untested", "loudness_undefined"
        margin = (lt - lr) * direction
    elif family == "rhythm":
        # both stems are resampled under the same seed, as before; only the
        # interval is random, so the seed can move a pair between untested and
        # decided but never between pass and fail
        rt, tlo, thi, nt = onset_rate(yt, seed=_SEED)
        rr, rlo, rhi, nr = onset_rate(yr, seed=_SEED)
        if not (np.isfinite(rt) and np.isfinite(rr)) or min(nt, nr) < MIN_ONSETS:
            return "untested", "too_few_onsets"
        margin = (rt / rr) if direction > 0 else (rr / rt)
        if all(np.isfinite(v) for v in (tlo, thi, rlo, rhi)) and min(rlo, rhi, tlo) > 0:
            lo = (tlo / rhi) if direction > 0 else (rlo / thi)
            hi = (thi / rlo) if direction > 0 else (rhi / tlo)
    else:
        a_t, f_t, l_t = activity(yt)
        a_r, f_r, l_r = activity(yr)
        if family == "duration":
            if a_t <= 0 or a_r <= 0:
                return "untested", "silent_signal"
            margin = (a_t - a_r) * direction
        else:
            vt, vr = (f_t, f_r) if direction < 0 else (l_t, l_r)
            if not (np.isfinite(vt) and np.isfinite(vr)):
                return "untested", "silent_signal"
            margin = (vt - vr) * direction

    neutral = NEUTRAL[family]
    # An interval straddling the neutral point cannot settle the ordering either
    # way, so the sample is kept rather than letting estimator noise fail it.
    if np.isfinite(lo) and np.isfinite(hi) and lo <= neutral <= hi:
        return "untested", "within_estimator_noise"
    if margin > neutral:
        return "pass", ""
    return "fail", VIOLATION[family]


def _init(root, seed=0):
    global _ROOT, _SEED
    _ROOT, _SEED = root, seed


def run_verify(args):
    df = pd.read_csv(args.metadata)
    for col in ("aid", "type"):
        if col not in df.columns:
            sys.exit(f"[fatal] {args.metadata} is missing column '{col}'")
    # the split is selected before --limit, so --limit takes the first rows of
    # the split rather than of the file
    if args.split:
        if "split" not in df.columns:
            sys.exit(f"[fatal] --split needs a split column, which "
                     f"{args.metadata} does not have")
        df = df.loc[df.split == args.split].reset_index(drop=True)
        if df.empty:
            sys.exit(f"[fatal] no rows with split == {args.split!r}")
    if args.limit:
        df = df.head(args.limit).copy()

    probe = df["aid"].astype(str).head(20).tolist()
    if not any(os.path.isfile(os.path.join(args.data_root, a, "target.wav"))
               for a in probe):
        tried = os.path.join(args.data_root, probe[0] if probe else "<aid>")
        sys.exit(f"[fatal] no target.wav under {tried!r}; check --data-root")
    print(f"[info] {len(df)} samples | split: {args.split or 'all'} "
          f"| workers={args.workers} | seed={args.seed}")

    tasks = list(zip(df["aid"].astype(str), df["type"].astype(str)))
    if args.workers > 1:
        import multiprocessing as mp
        ctx = mp.get_context("fork" if sys.platform != "win32" else "spawn")
        with ctx.Pool(args.workers, initializer=_init,
                      initargs=(args.data_root, args.seed)) as pool:
            res = list(tqdm(pool.imap(verify_row, tasks, chunksize=8),
                            total=len(tasks), desc="verifying"))
    else:
        _init(args.data_root, args.seed)
        res = [verify_row(t) for t in tqdm(tasks, desc="verifying")]

    verdict = pd.Series([v for v, _ in res], index=df.index)
    reason = pd.Series([r for _, r in res], index=df.index)

    out = df.copy()
    out["verdict"] = verdict.values
    out["is_inconsistent"] = (verdict == "fail").astype(int).values
    dst = args.out or os.path.splitext(args.metadata)[0] + "_verified.csv"
    out.to_csv(dst, index=False)

    report(len(df), verdict, reason)
    print(f"wrote {dst}")


def report(n, verdict, reason):
    """
    The verdict counts and the inconsistency rate against both denominators.

    Both are printed because they answer different questions and a rate without
    its base cannot be checked: the proportion of all generated samples, and the
    proportion of the ones the test settled. The untested rows are broken down
    by reason here rather than in a column, because the split matters in
    aggregate -- nearly all of them are untested by construction, not by
    estimator failure -- and not per row.

    The verdict is written per row, so a breakdown by keyword or by any other
    metadata column is a groupby over the output file.
    """
    count = {v: int((verdict == v).sum()) for v in ("pass", "fail", "untested")}
    tested = count["pass"] + count["fail"]

    print()
    for v in ("pass", "fail", "untested"):
        print(f"  {v:<10}{count[v]:>7}  {100.0 * count[v] / max(n, 1):>6.2f}%")
    print(f"  {'total':<10}{n:>7}")

    by_reason = reason[verdict == "untested"].value_counts()
    if len(by_reason):
        print("\nuntested by reason")
        for r, k in by_reason.items():
            print(f"  {r or '(none)':<26}{k:>7}")

    print(f"\n{count['fail']} inconsistent:")
    print(f"  {100.0 * count['fail'] / max(n, 1):.2f}% of all {n} samples")
    print(f"  {100.0 * count['fail'] / max(tested, 1):.2f}% of the {tested} "
          "tested (pass + fail)")


# ----------------------------------------------------------------------------- #
# command line
# ----------------------------------------------------------------------------- #
def build_parser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="stage", required=True)

    s = sub.add_parser("separate", help="split soundtracks into vocal/non-vocal stems")
    s.add_argument("--media-root", default="./media")
    s.add_argument("--videos", default="data/d_separation_sets.csv",
                   help="CSV with a 'vid' column; the Separation set by default")
    s.add_argument("--model", default="htdemucs_ft", help="Demucs model name")
    s.add_argument("--overwrite", action="store_true")
    s.set_defaults(func=run_separate)

    g = sub.add_parser("generate", help="manipulate and compose the mixtures")
    g.add_argument("--sep-set", default="data/d_separation_sets.csv")
    g.add_argument("--samp-set", default="data/d_sampling_sets.csv")
    g.add_argument("--media-root", default="./media")
    g.add_argument("--stems", default="demucs", choices=("demucs", "omnisep"),
                   help="which separation front-end wrote the stems the "
                        "separation path reads: demucs splits the soundtrack in "
                        "two, omnisep gives one stem per annotated source and "
                        "makes the rhythm and muted keywords available")
    g.add_argument("--stems-dir", default="omnisep",
                   help="stem directory under <media-root>/<vid> when --stems "
                        "omnisep, holding one <subcategory>.wav per annotated "
                        "source, as written by omnisep/infer_omnisep.py")
    g.add_argument("--music-root", default="./music_solo",
                   help="root of the solo recordings")
    g.add_argument("--music-index", default="data/MUSIC21_solo_videos.json",
                   help="MUSIC21 index: {\"videos\": {category: [id, ...]}}; "
                        "download MUSIC21_solo_videos.json from the MUSIC dataset")
    g.add_argument("--music-ext", default=".wav",
                   help="extension of the solo recordings (default: .wav)")
    g.add_argument("--split", nargs="+", default=None,
                   help="splits of the selection files to generate, e.g. "
                        "train test_s; all of them go into one metadata file")
    g.add_argument("--music-split", nargs="+", default=None,
                   help="one MUSIC21 list per split, in the same order, e.g. "
                        "train.csv test.csv; each restricts the solo recordings "
                        "to that list, so one heard in training never reaches a "
                        "test mixture")
    g.add_argument("--out-root", default="./augmented")
    g.add_argument("--out-metadata", default="augmented_metadata.csv")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--skip-separation", action="store_true")
    g.add_argument("--skip-sampling", action="store_true")
    g.add_argument("--verify", action="store_true",
                   help="verify afterwards (off by default)")
    g.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    g.set_defaults(func=run_generate)

    v = sub.add_parser("verify", help="check each mixture against its keyword")
    v.add_argument("--metadata", required=True)
    v.add_argument("--data-root", default="./augmented")
    v.add_argument("--split", default=None,
                   help="verify only this split of the metadata, e.g. train")
    v.add_argument("--seed", type=int, default=0,
                   help="seed of the rhythm bootstrap; the other three families "
                        "are deterministic, so only rhythm depends on it")
    v.add_argument("--out", default=None)
    v.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    v.add_argument("--limit", type=int, default=0)
    v.set_defaults(func=run_verify)
    return p


if __name__ == "__main__":
    a = build_parser().parse_args()
    a.func(a)