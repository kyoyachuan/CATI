#!/usr/bin/env python3
"""
Inject label noise into the CATI augmentation metadata.

    python build_label_noise.py --metadata ../data/cati_train_metadata.csv \
        --ratio 0.10 --out ../data/cati_train_noisy_r10.csv

A noisy row keeps its audio and its target mask and carries an expression drawn
from a different keyword: the mixture was manipulated to satisfy one relation
and the text asks for another. That is the condition the label-noise study
varies, and `--ratio 1.0` reproduces the random-expression row of the
state-manipulation comparison.

The replacement is drawn from the expressions the metadata already uses for
some other keyword, so it is always a well-formed referring expression and the
noise lies only in the pairing. `type` is left alone, since it records what the
audio was manipulated for, and its disagreement with `exp` is the noise itself.

One ratio per run. Runs at different ratios NEST as long as --metadata and
--seed are the same: both the selection and the replacements are drawn from the
seed alone, before the ratio is applied, so the 20% set contains the 10% set
with the same expressions substituted and a difference between two ratios is
not confounded with a different draw. --ratio 0 writes the clean control
through the same path.

Columns written: those of the input, plus is_noisy and orig_exp.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

REQUIRED = ('vid', 'fid', 'aid', 'exp', 'type')
ADDED = ('is_noisy', 'orig_exp')


def load_inputs(paths):
    """Read and concatenate the metadata files, checking the schema."""
    frames = []
    for p in paths:
        if not os.path.isfile(p):
            sys.exit(f'[fatal] {p} not found')
        d = pd.read_csv(p)
        missing = [c for c in REQUIRED if c not in d.columns]
        if missing:
            sys.exit(f'[fatal] {p} is missing {missing}')
        clash = [c for c in ADDED if c in d.columns]
        if clash:
            sys.exit(f'[fatal] {p} already has the column(s) {clash}, which '
                     'this script writes')
        print(f'[info] {p}: {len(d)} rows, {d.vid.nunique()} videos')
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    dup = int(df.aid.duplicated().sum())
    if dup:
        print(f'[warn] {dup} duplicated aid(s) across the inputs; they are '
              'kept, so the same audio appears more than once')
    return df


def replacements(df, rng):
    """
    One replacement expression per row, drawn from another keyword.

    Every row is drawn for, whatever the ratio, so a row's replacement depends
    on the seed and the data alone and the sets at different ratios nest.
    """
    pool = {t: sorted(set(g)) for t, g in df.groupby('type', sort=False).exp}
    types = sorted(pool)
    if len(types) < 2:
        sys.exit(f'[fatal] {types} is the only keyword in the metadata, so an '
                 'expression cannot be reassigned to a different one')

    out = []
    for t, e in zip(df.type.astype(str), df.exp.astype(str)):
        others = [x for x in types if x != t]
        cand = pool[rng.choice(others)]
        # a string shared between two keywords would not be noise
        cand = [c for c in cand if c != e] or cand
        out.append(cand[rng.integers(len(cand))])
    return out, types


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--metadata', nargs='+', required=True,
                   help='one or more counterfactual metadata files')
    p.add_argument('--ratio', type=float, required=True,
                   help='fraction of rows whose expression is reassigned')
    p.add_argument('--out', required=True, help='output path')
    p.add_argument('--seed', type=int, default=0,
                   help='seed of the draw; runs sharing it nest')
    args = p.parse_args()

    if not 0.0 <= args.ratio <= 1.0:
        sys.exit(f'[fatal] --ratio must be in [0, 1], got {args.ratio}')

    df = load_inputs(args.metadata)
    print(f'[info] {len(df)} rows over {df.vid.nunique()} videos in total')

    # the permutation is drawn first and the replacements second, both from the
    # seed alone, so neither depends on the ratio
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(df))
    new_exp, types = replacements(df, rng)
    print(f'[info] {len(types)} keywords to draw a replacement from: {types}')

    take = int(round(args.ratio * len(df)))
    idx = order[:take]

    out = df.copy()
    out['is_noisy'] = 0
    out['orig_exp'] = out.exp
    if take:
        out.loc[out.index[idx], 'exp'] = [new_exp[i] for i in idx]
        out.loc[out.index[idx], 'is_noisy'] = 1

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    out.to_csv(args.out, index=False)

    print(f'\nratio {args.ratio:.3f}: {take} row(s) reassigned '
          f'(realized {take / len(df):.3f})')
    if take:
        same = int((out.loc[out.is_noisy == 1, 'exp']
                    == out.loc[out.is_noisy == 1, 'orig_exp']).sum())
        if same:
            print(f'[warn] {same} of them kept their expression, because it is '
                  'shared with the keyword drawn for them')
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()