#!/usr/bin/env python3
"""
CATI -- Counterfactual Audio-Text Intervention.

Builds a counterfactual training set for Referring Audio-Visual Segmentation:
the visual frames and the mask stay fixed while a manipulated audio mixture is
paired with a matched referring expression, so the correct target changes with
the audio alone.

  separate   split each soundtrack into vocal / non-vocal stems
  generate   build the counterfactual set from the two selection files
  verify     check each mixture against its assigned keyword (off by default)

See README.md for the layout and usage.
"""

import argparse
import json
import os
import random
import sys
import uuid
import warnings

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
SAMPLING_TYPES = ["loudest_volume", "lowest_volume", "fastest_speed",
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
def read_selection(path, label):
    df = pd.read_csv(path)
    missing = {"vid", "fid", "subcategory"} - set(df.columns)
    if missing:
        sys.exit(f"[fatal] {path} is missing {sorted(missing)}")
    if "split" not in df.columns:
        df["split"] = ""
    df["vid"] = df["vid"].astype(str)
    print(f"[info] {label}: {len(df)} rows over {df.vid.nunique()} videos")
    return df


def load_solo_index(index_path, music_root, ext):
    """
    Read the solo-recording index: {"videos": {category: [id, ...]}}.

    A recording is looked for at <music-root>/<category>/<id><ext> and then at
    <music-root>/<id><ext>; only files present on disk are kept.
    """
    with open(index_path) as f:
        meta = json.load(f)
    videos = meta.get("videos", meta)
    index, found, listed = {}, 0, 0
    for category, ids in videos.items():
        paths = []
        for vid in ids:
            listed += 1
            for rel in (os.path.join(category, vid + ext), vid + ext):
                if os.path.isfile(os.path.join(music_root, rel)):
                    paths.append(rel)
                    found += 1
                    break
        if paths:
            index[category] = paths
    if not index:
        sys.exit(f"[fatal] none of the {listed} indexed recordings were found "
                 f"under {music_root!r}; check --music-root and --music-ext")
    print(f"[info] solo recordings: {found}/{listed} found, "
          f"{len(index)} categories")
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


def stem_paths(media_root, vid, subcategory):
    d = os.path.join(media_root, vid, "stems")
    vocal = os.path.join(d, "vocals.wav")
    other = os.path.join(d, "no_vocals.wav")
    return (vocal, other) if subcategory in VOCAL_SUBCATEGORIES else (other, vocal)


def emit(records, row, aid, keyword, rng):
    records.append(dict(vid=row.vid, subcategory=row.subcategory, fid=row.fid,
                        split=row.split, aid=aid,
                        exp=rng.choice(EXPRESSIONS[keyword]), type=keyword))


def generate_from_separation(df, args, rng, records):
    for row in tqdm(list(df.itertuples(index=False)), desc="separation path"):
        tgt_path, ref_path = stem_paths(args.media_root, row.vid, row.subcategory)
        try:
            target_full = load_mono(tgt_path)
            reference_full = load_mono(ref_path)
        except Exception as e:
            print(f"[warn] {row.vid}: cannot read stems ({type(e).__name__})")
            continue
        for keyword in SEPARATION_TYPES:
            aid = uuid.uuid4().hex
            try:
                if keyword == "sounding_source":
                    write_sample(args.out_root, aid, target_full.copy(), None,
                                 target_full.copy())
                else:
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
        for keyword in SAMPLING_TYPES:
            aid = uuid.uuid4().hex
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
    records = []
    if not args.skip_separation:
        generate_from_separation(read_selection(args.sep_set, "separation set"),
                                 args, rng, records)
    if not args.skip_sampling:
        generate_from_sampling(read_selection(args.samp_set, "sampling set"),
                               args, rng, records,
                               load_solo_index(args.music_index, args.music_root,
                                               args.music_ext))

    out = pd.DataFrame(records, columns=METADATA_COLUMNS)
    out.to_csv(args.out_metadata, index=False)
    print(f"\n[done] {len(out)} samples -> {args.out_metadata}")

    if args.verify:
        run_verify(argparse.Namespace(metadata=args.out_metadata,
                                      data_root=args.out_root, out=None,
                                      workers=args.workers, limit=0))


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

_METER = {}
_ROOT = ""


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
    Returns (verdict, margin, lo, hi) where verdict is one of
    pass | fail | skip | unverifiable. Only the ordering is tested, so there is
    no threshold to tune.
    """
    aid, keyword = task
    family, direction = TYPE_SPEC.get(keyword, (None, 0))
    if family is None:
        return "skip", np.nan, np.nan, np.nan

    tgt_path = os.path.join(_ROOT, aid, "target.wav")
    ref_path = os.path.join(_ROOT, aid, "ref.wav")
    try:
        yt = _load(tgt_path) if os.path.isfile(tgt_path) else None
    except Exception:
        yt = None
    if yt is None:
        return "unverifiable", np.nan, np.nan, np.nan

    if family == "skip":
        return "skip", np.nan, np.nan, np.nan
    if not os.path.isfile(ref_path):
        return "unverifiable", np.nan, np.nan, np.nan
    try:
        yr = _load(ref_path)
    except Exception:
        yr = None
    if yr is None:
        return "unverifiable", np.nan, np.nan, np.nan

    lo = hi = np.nan
    if family == "volume":
        lt, lr = loudness_db(yt), loudness_db(yr)
        if not (np.isfinite(lt) and np.isfinite(lr)):
            return "unverifiable", np.nan, lo, hi
        margin = (lt - lr) * direction
    elif family == "rhythm":
        rt, tlo, thi, nt = onset_rate(yt)
        rr, rlo, rhi, nr = onset_rate(yr)
        if not (np.isfinite(rt) and np.isfinite(rr)) or min(nt, nr) < MIN_ONSETS:
            return "unverifiable", np.nan, lo, hi
        margin = (rt / rr) if direction > 0 else (rr / rt)
        if all(np.isfinite(v) for v in (tlo, thi, rlo, rhi)) and min(rlo, rhi, tlo) > 0:
            lo = (tlo / rhi) if direction > 0 else (rlo / thi)
            hi = (thi / rlo) if direction > 0 else (rhi / tlo)
    else:
        a_t, f_t, l_t = activity(yt)
        a_r, f_r, l_r = activity(yr)
        if family == "duration":
            if a_t <= 0 or a_r <= 0:
                return "unverifiable", np.nan, lo, hi
            margin = (a_t - a_r) * direction
        else:
            vt, vr = (f_t, f_r) if direction < 0 else (l_t, l_r)
            if not (np.isfinite(vt) and np.isfinite(vr)):
                return "unverifiable", np.nan, lo, hi
            margin = (vt - vr) * direction

    neutral = NEUTRAL[family]
    # An interval straddling the neutral point cannot settle the ordering either
    # way, so the sample is kept rather than letting estimator noise remove it.
    if np.isfinite(lo) and np.isfinite(hi) and lo <= neutral <= hi:
        return "pass", margin, lo, hi
    return ("pass" if margin > neutral else "fail"), margin, lo, hi


def _init(root):
    global _ROOT
    _ROOT = root


def run_verify(args):
    df = pd.read_csv(args.metadata)
    for col in ("aid", "type"):
        if col not in df.columns:
            sys.exit(f"[fatal] {args.metadata} is missing column '{col}'")
    if args.limit:
        df = df.head(args.limit).copy()

    probe = df["aid"].head(20).tolist()
    if not any(os.path.isfile(os.path.join(args.data_root, a, "target.wav"))
               for a in probe):
        sys.exit(f"[fatal] no target.wav under {args.data_root!r}; check --data-root")
    print(f"[info] {len(df)} samples | workers={args.workers}")

    tasks = list(zip(df["aid"].astype(str), df["type"].astype(str)))
    if args.workers > 1:
        import multiprocessing as mp
        ctx = mp.get_context("fork" if sys.platform != "win32" else "spawn")
        with ctx.Pool(args.workers, initializer=_init, initargs=(args.data_root,)) as pool:
            res = list(tqdm(pool.imap(verify_row, tasks, chunksize=8),
                            total=len(tasks), desc="verifying"))
    else:
        _init(args.data_root)
        res = [verify_row(t) for t in tqdm(tasks, desc="verifying")]

    verdict = pd.Series([r[0] for r in res], index=df.index)
    is_remove = (verdict == "fail").astype(int)

    out = df.copy()
    out["is_remove"] = is_remove.values
    dst = args.out or os.path.splitext(args.metadata)[0] + "_verified.csv"
    out.to_csv(dst, index=False)

    n = len(df)
    removed = int(is_remove.sum())
    print(f"\n{removed}/{n} samples inconsistent ({100.0 * removed / n:.2f}%)"
          f" | unverifiable {int((verdict == 'unverifiable').sum())}"
          f" | no reference by design {int((verdict == 'skip').sum())}")
    print(f"wrote {dst}")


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

    g = sub.add_parser("generate", help="build the counterfactual set")
    g.add_argument("--sep-set", default="data/d_separation_sets.csv")
    g.add_argument("--samp-set", default="data/d_sampling_sets.csv")
    g.add_argument("--media-root", default="./media")
    g.add_argument("--music-root", default="./music_solo",
                   help="root of the solo recordings")
    g.add_argument("--music-index", default="data/MUSIC21_solo_videos.json",
                   help="MUSIC21 index: {\"videos\": {category: [id, ...]}}; "
                        "download MUSIC21_solo_videos.json from the MUSIC dataset")
    g.add_argument("--music-ext", default=".wav",
                   help="extension of the solo recordings (default: .wav)")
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
    v.add_argument("--out", default=None)
    v.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    v.add_argument("--limit", type=int, default=0)
    v.set_defaults(func=run_verify)
    return p


if __name__ == "__main__":
    a = build_parser().parse_args()
    a.func(a)