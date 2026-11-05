#!/usr/bin/env python3
"""
Report the counterfactual flip rate on the paired test set.

    python evaluate.py ... --audio counterfactual --out results_cf.csv
    python analyze_counterfactual.py --results results_cf.csv

A pair is one (vid, type) group: the same video and the same keyword, with two
different correct targets because the audio was manipulated differently. A pair
counts as flipped only when BOTH members resolve to their own target, J > 0.5,
so a model that always names the same object scores 0 however well it segments.
A group with a single distinct target is dropped: there is nothing to flip
between.
"""

import argparse
import sys

import numpy as np
import pandas as pd
import tabulate

from analyze import (CI_LEVEL, N_BOOT, SEED, _resolve_video_col,
                     clustered_mean, fmt, load)

# A pair is the same video and the same keyword; the target is what the audio
# manipulation moved, so the two members differ in it.
PAIR_KEYS = ['vid', 'type']
TARGET_COL = 'fid'
FLIP_METRIC = 'miou'        # region similarity, which is what the paper thresholds
FLIP_THRESH = 0.5

# The keyword families reported in the paper. These read the type strings rather
# than partitioning them: "sounding" matches first_sounding and last_sounding
# but also sounding_source, which "source" matches too. Pass --by type for the
# exact type values instead.
TYPE_FAMILIES = ('volume', 'duration', 'sounding', 'speed', 'source', 'muted')


def build_pairs(f, seed_cols, args):
    """
    Collapse the rows into pairs, one per (vid, type) group, with a flip flag
    per training seed.

    Each seed gets its own flag because flipping is a property of one model's
    predictions: averaging the metric first and thresholding afterwards would
    count a pair as flipped that no single seed ever got right.
    """
    f = f.copy()
    for i, (mc, _) in enumerate(seed_cols, start=1):
        if not mc.startswith(FLIP_METRIC):      # defensive: seed_cols is (J, F)
            sys.exit(f'[fatal] expected a {FLIP_METRIC} column, got "{mc}"')
        f[f'_c{i}'] = pd.to_numeric(f[mc], errors='coerce') > args.flip_thresh

    rows, singles = [], 0
    for _, g in f.groupby(PAIR_KEYS, sort=False):
        if g[TARGET_COL].nunique() < 2:
            singles += 1
            continue
        row = {'vid': g['vid'].iloc[0], 'type': g['type'].iloc[0]}
        for i in range(1, len(seed_cols) + 1):
            row[f'flip_s{i}'] = float(g[f'_c{i}'].all())
        rows.append(row)

    if singles:
        print(f'[info] {singles} (vid, type) group(s) have a single distinct '
              f'{TARGET_COL} and are not pairs; they are excluded')
    return pd.DataFrame(rows)


def pair_subset(pairs, sub):
    """The pairs whose (vid, type) appears in this subset of the rows."""
    if len(pairs) == 0 or len(sub) == 0:
        return pairs.iloc[:0]
    keys = set(map(tuple, sub[PAIR_KEYS].drop_duplicates().to_numpy()))
    keep = [tuple(r) in keys for r in pairs[PAIR_KEYS].to_numpy()]
    return pairs.loc[keep]


def groups_for(f, args):
    """(label, rows) groups: the keyword families, or the values of --by."""
    if args.by:
        if args.by not in f.columns:
            sys.exit(f'[fatal] no column "{args.by}"; available columns: '
                     f'{list(f.columns)}')
        return [(str(v), f.loc[f[args.by].astype(str) == str(v)])
                for v in sorted(f[args.by].dropna().astype(str).unique())]
    t = f['type'].astype(str)
    return [(fam, f.loc[t.str.contains(fam, regex=False, na=False)])
            for fam in TYPE_FAMILIES]


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', nargs='+', required=True,
                   help='one file per training seed of the model')
    p.add_argument('--by', default=None,
                   help='group by this column instead of the keyword families, '
                        'e.g. type or subcategory')
    p.add_argument('--flip-thresh', type=float, default=FLIP_THRESH,
                   help=f'a member counts as correct above this {FLIP_METRIC}')
    p.add_argument('--n-boot', type=int, default=N_BOOT)
    p.add_argument('--seed', type=int, default=SEED)
    args = p.parse_args()

    f, seed_cols = load(args.results)
    for c in PAIR_KEYS + [TARGET_COL]:
        if c not in f.columns:
            sys.exit(f'[fatal] {args.results[0]} has no "{c}" column; this '
                     'script needs the counterfactual metadata, which '
                     'evaluate.py --audio counterfactual carries through')

    video_col = _resolve_video_col(f)
    rng = np.random.default_rng(args.seed)
    n_seeds = len(seed_cols)

    for i, path in enumerate(args.results, start=1):
        print(f'  seed{i}  : {path}')
    print(f'Bootstrap: {args.n_boot} replicates clustered on "{video_col}" '
          f'({f[video_col].nunique()} videos / {len(f)} expressions), '
          f'seed={args.seed}')
    print(f'Flip: both members of a (vid, type) pair above '
          f'{FLIP_METRIC} > {args.flip_thresh}, reported as mean ± '
          f'{CI_LEVEL:.0%} CI half-width.')
    if n_seeds > 1:
        print(f'Mean over {n_seeds} seeds; the interval combines the bootstrap '
              'and across-seed terms in quadrature (Welch-Satterthwaite df).')

    pairs = build_pairs(f, seed_cols, args)
    if len(pairs) == 0:
        sys.exit('[fatal] no (vid, type) group has two distinct targets, so no '
                 'pair is defined')
    flip_cols = [f'flip_s{i}' for i in range(1, n_seeds + 1)]

    rows = []
    for label, sub in [('overall', f)] + groups_for(f, args):
        if len(sub) == 0:
            continue
        q = pair_subset(pairs, sub)
        fr = clustered_mean(q, flip_cols, video_col, rng, args.n_boot)
        rows.append([label, len(q), fr[3], fmt(fr)])

    print('\nCounterfactual flip rate')
    print(tabulate.tabulate(
        rows, headers=[args.by or 'keyword', 'pairs', 'videos', 'flip rate ↑'],
        tablefmt='grid', numalign='right'))


if __name__ == '__main__':
    main()