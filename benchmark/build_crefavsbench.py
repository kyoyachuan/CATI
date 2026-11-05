#!/usr/bin/env python3
"""
Build C-Ref-AVSBench from the Ref-AVSBench metadata.

Expressions are categorized by the modality they require, from keyword rules
over the expression text, and test clips that leak from training are removed: a
clip is excluded when its source YouTube ID occurs in any training clip, even
though the two cover different timestamps.

    input   ../data/ref-avsbench_metadata.csv
    output  ../data/c-ref-avsbench_metadata.csv
            ../data/removed_overlap_vids.csv

Columns written: vid, uid, split, fid, exp, subcategory, category, mod_split,
audio_subset.
"""

import os
import sys

import numpy as np
import pandas as pd

IN_PATH = "../data/ref-avsbench_metadata.csv"
OUT_PATH = "../data/c-ref-avsbench_metadata.csv"
REMOVED_PATH = "../data/removed_overlap_vids.csv"
SPLIT = "test_s"

OUT_COLUMNS = ["vid", "uid", "split", "fid", "exp", "subcategory", "category",
               "mod_split", "audio_subset"]

CATEGORY_MAP = {
    "cat": "animal", "dog": "animal", "pig": "animal", "lion": "animal",
    "sheep": "animal", "wolf": "animal", "leopard": "animal", "tiger": "animal",
    "man": "human", "woman": "human", "boy": "human", "girl": "human",
    "baby": "human",
    "piano": "music", "cello": "music", "violin": "music", "guitar": "music",
    "clarinet": "music", "guzheng": "music", "pipa": "music",
    "saxophone": "music", "flute": "music", "harp": "music", "sitar": "music",
    "ukulele": "music", "handpan": "music", "accordion": "music",
    "drum": "music", "bass": "music", "marimba": "music", "tabla": "music",
    "harmonica": "music", "tuba": "music",
    "hair-dryer": "machine", "car": "machine", "helicopter": "machine",
    "keyboard": "machine", "airplane": "machine", "clock": "machine",
    "razor": "machine", "vacuum-cleaner": "machine", "saw": "machine",
    "boat": "machine", "emergency-car": "machine", "motorcycle": "machine",
    "gun": "machine", "mower": "machine", "truck": "machine",
    "couch": "static", "chair": "static", "table": "static",
    "null": "null",
}

# An expression is Audio-Centric when it names an acoustic property and no
# visual one, Visual-Centric in the reverse case, and AV-Grounded when it names
# both. Naming an object category counts as a visual cue, since the category is
# recognisable from the frames alone.
AUDIO_CUES = (
    "sound|sounding|rhythm|duration|volume|valume|tempo|noise|emitting|emits|"
    "shouting|tones|silent|audio|decibel|intermittently|percussion|tone|"
    "vocalizing|speaking|speak|singing|sing"
)
VISUAL_CUES = (
    "white|black|red|yellow|green|blue|orange|purple|grey|brown|front|right|"
    "left|back|below|near|far|occupied|old|young|holding|played by|playing|"
    "appearing|golden|having|center|between|sitting|standing|gray|jumping|"
    "walking|length|flying|wearing|sat|seated|navigating|moving|motion|on the|"
    "off the|mowing|chewing|riding|adorned|laughing|stationary|biggest|lupine|"
    "sunglasses|adjacent|beside|center|above|behind|beneath|under|occupied|"
    "Occupied|held|driven|tapped"
)
# Spelling variants and categories absent from CATEGORY_MAP. Matched against
# the lowercased expression, so this group alone is case-insensitive.
EXTRA_OBJECT_CUES = (
    "erhu|saxphone|clairnet|bird|guiter|hair dryer|tank|women| men.|men |"
    "chicken|hanpan"
)
# A bare referring noun with no other cue describes a visible object.
GENERIC_OBJECT_CUES = "object|item|infant|canine|vehicle|entity|hair"

# Finer labels within Audio-Centric. The rules are independent, so an
# expression can match more than one; the first match in this order is used.
AUDIO_SUBSETS = [
    ("Volume", "volume|valume|decibel|loudest|louder| lower sound| lower than| lowest "),
    ("Rhythm", "rhythm|tempo"),
    ("Temporal", "duration|first|last|begin|end|longest|shortest|longer|shorter|"
                 "before|after|final"),
]


def contains(series, pattern, case=True):
    """Keyword match. The rules are case-sensitive, which is why VISUAL_CUES
    lists both "occupied" and "Occupied"; only the object-name lookup is not."""
    return series.str.contains(pattern, case=case, regex=True, na=False)


def main():
    if not os.path.isfile(IN_PATH):
        sys.exit(f"[fatal] {IN_PATH} not found; run this from the directory "
                 "holding the script, with ../data/ alongside")
    df = pd.read_csv(IN_PATH)
    missing = {"vid", "uid", "split", "fid", "exp"} - set(df.columns)
    if missing:
        sys.exit(f"[fatal] {IN_PATH} is missing {sorted(missing)}")
    print(f"[info] {len(df)} rows, {df.vid.nunique()} clips")

    # ---- the leaked source videos, taken over every row ------------------
    # A Ref-AVS clip ID is {youtube_id}_{start}_{end}, so dropping the two
    # timestamps leaves the source video.
    df["source_video"] = df.vid.apply(lambda v: "_".join(v.split("_")[:-2]))
    train_sources = set(df.loc[df.split == "train", "source_video"])

    # ---- object category -------------------------------------------------
    df["subcategory"] = df.uid.str.split("_").str[-2]
    df["category"] = df["subcategory"].map(CATEGORY_MAP)
    unmapped = sorted(df.loc[df.category.isna(), "subcategory"].dropna().unique())
    if unmapped:
        print(f"[warn] no category for {unmapped}; those rows keep an empty category")

    # ---- modality of the expression --------------------------------------
    exp = df.exp.fillna("")
    subcats = "|".join(CATEGORY_MAP)
    audio = contains(exp, AUDIO_CUES)
    visual = (contains(exp, VISUAL_CUES)
              | contains(exp, subcats + "|" + EXTRA_OBJECT_CUES, case=False))
    visual |= ~audio & ~visual & contains(exp, GENERIC_OBJECT_CUES)

    df["mod_split"] = np.select(
        [audio & ~visual, audio & visual, ~audio & visual],
        ["Audio-Centric", "AV-Grounded", "Visual-Centric"],
        default="",
    )

    # ---- acoustic attribute, within Audio-Centric ------------------------
    is_audio = df.mod_split == "Audio-Centric"
    masks = [is_audio & contains(exp, pat) for _, pat in AUDIO_SUBSETS]
    overlap = int((sum(m.astype(int) for m in masks) > 1).sum())
    if overlap:
        print(f"[warn] {overlap} expressions match several attributes; "
              f"the first of {[n for n, _ in AUDIO_SUBSETS]} is used")
    df["audio_subset"] = np.select(masks, [n for n, _ in AUDIO_SUBSETS],
                                   default="NA")

    # ---- the split, and the clips to drop --------------------------------
    out = df.loc[df.split == SPLIT].copy()
    print(f"[info] {SPLIT}: {len(out)} expressions over {out.vid.nunique()} clips")

    # The removal list is defined over the split itself, independently of the
    # expression-level drops below.
    removed = (out.loc[out.source_video.isin(train_sources), "vid"]
               .drop_duplicates().sort_values())
    os.makedirs(os.path.dirname(REMOVED_PATH) or ".", exist_ok=True)
    removed.to_frame("vid").to_csv(REMOVED_PATH, index=False)
    print(f"[info] {len(removed)} clips share a source video with training "
          f"-> {REMOVED_PATH}")

    unlabelled = out.mod_split == ""
    if unlabelled.any():
        print(f"[info] dropping {int(unlabelled.sum())} expressions that match "
              "no cue")
        out = out.loc[~unlabelled].copy()

    null_rows = out.uid.str.contains("null", na=False)
    if null_rows.any():
        print(f"[info] dropping {int(null_rows.sum())} null expressions, "
              "which are evaluated separately")
        out = out.loc[~null_rows].copy()

    leaked = out.vid.isin(removed)
    print(f"[info] dropping {int(leaked.sum())} expressions from those clips")
    out = out.loc[~leaked].copy()

    # ---- write ------------------------------------------------------------
    out = out[OUT_COLUMNS].sort_values(["vid", "uid"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(OUT_PATH) or ".", exist_ok=True)
    out.to_csv(OUT_PATH, index=False)

    print(f"\nC-Ref-AVSBench: {len(out)} expressions over {out.vid.nunique()} clips")
    for name in ("Audio-Centric", "AV-Grounded", "Visual-Centric"):
        print(f"  {name:<16} {int((out.mod_split == name).sum())}")
    for name, _ in AUDIO_SUBSETS:
        print(f"  {name:<16} {int((out.audio_subset == name).sum())}")
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()