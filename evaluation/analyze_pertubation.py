#!/usr/bin/env python3
"""
Compare an evaluation under the original audio against the same evaluation
under a perturbed one.

    python evaluate.py ... --audio original --out results.csv
    python evaluate.py ... --audio silent   --out results_silent.csv
    python analyze_perturbation.py --results results.csv \
        --negative results_silent.csv --negative-label silent

--subset restricts the report to one modality subset, and --by adds a breakdown
by any other column, for example audio_subset or category. The two runs are
matched on vid, fid and exp rather than by row order, so the perturbed run may
cover a subset of the original.
"""

import argparse
import sys

import numpy as np
import pandas as pd
import tabulate

from analyze import (CI_LEVEL, MOD_SPLITS, N_BOOT, SEED, _resolve_video_col,
                     clustered_mean, fmt, load, t_pvalue)

KEY_COLS = ('vid', 'fid', 'exp')


def align(base, neg, paths):
    """
    Match the two runs on the metadata keys.

    evaluate.py writes every metadata column into its results file, so this is
    a key merge rather than the positional join two-column result files needed:
    a perturbed run covering only one subset lines up correctly instead of
    silently pairing the wrong samples.
    """
    keys = [c for c in KEY_COLS if c in base.columns and c in neg.columns]
    if not keys:
        sys.exit(f'[fatal] {paths[1]} and {paths[0]} share none of {KEY_COLS}, '
                 'so the samples cannot be matched')
    for path, frame in zip(paths, (base, neg)):
        if frame.duplicated(subset=keys).any():
            sys.exit(f'[fatal] {path} has duplicate {keys} rows, so the pairing '
                     'is ambiguous')
    merged = base.merge(neg, on=keys, how='inner', suffixes=('', '_neg'),
                        validate='one_to_one')
    if len(merged) == 0:
        sys.exit(f'[fatal] {paths[1]} and {paths[0]} have no {keys} in common')
    for path, frame in zip(paths, (base, neg)):
        if len(merged) < len(frame):
            print(f'[info] {len(frame) - len(merged)} of {len(frame)} rows of '
                  f'{path} have no counterpart and are dropped; '
                  f'{len(merged)} rows are paired on {keys}')
    return merged, keys


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', nargs='+', required=True,
                   help='the original-audio run, one file per training seed')
    p.add_argument('--negative', nargs='+', required=True,
                   help='the perturbed run, one file per training seed')
    p.add_argument('--negative-label', default='perturbed',
                   help='silent or swap; used in the headers')
    p.add_argument('--subset', default=None, choices=MOD_SPLITS,
                   help='restrict the report to one modality subset')
    p.add_argument('--by', default=None,
                   help='also break the report down by this column, '
                        'e.g. audio_subset or category')
    p.add_argument('--include-null', action='store_true',
                   help='keep the rows whose ground truth is empty; they are '
                        'dropped by default, since an empty prediction is '
                        'already correct there under the original ground truth')
    p.add_argument('--n-boot', type=int, default=N_BOOT)
    p.add_argument('--seed', type=int, default=SEED)
    args = p.parse_args()

    pos, pos_cols = load(args.results)
    neg, neg_cols = load(args.negative)
    label = args.negative_label

    # Take only what the perturbed run contributes, renamed before the merge so
    # that no column is left ambiguous about which side it came from: both files
    # carry miou, F_score and abstained.
    ren, neg_src = {}, []
    for i, (mc, fc) in enumerate(neg_cols, start=1):
        ren[mc], ren[fc] = f'_neg_miou_s{i}', f'_neg_F_s{i}'
        neg_src.append((f'_neg_miou_s{i}', f'_neg_F_s{i}'))
    has_rej = 'abstained' in neg.columns
    if has_rej:
        ren['abstained'] = '_neg_abstained'
    keep = [c for c in KEY_COLS if c in neg.columns] + list(ren)
    f, keys = align(pos, neg[keep].rename(columns=ren),
                    (args.results[0], args.negative[0]))

    # ---- per-sample J&F on each side, then the paired change -------------
    def jf(frame, cols, prefix):
        out = []
        for i, (mc, fc) in enumerate(cols, start=1):
            name = f'{prefix}{i}'
            frame[name] = (pd.to_numeric(frame[mc], errors='coerce')
                           + pd.to_numeric(frame[fc], errors='coerce')) / 2.0
            out.append(name)
        return out

    pos_jf = jf(f, pos_cols, '_jf_pos_s')
    neg_jf = jf(f, neg_src, '_jf_neg_s')

    if len(pos_jf) == len(neg_jf):
        pairs = list(zip(pos_jf, neg_jf))
    else:
        # seeds cannot be matched one to one: average each side over its own
        # seeds and report a single delta, without the across-seed term
        print(f'[warn] {len(pos_jf)} original seed(s) against {len(neg_jf)} '
              f'{label} seed(s): each side is averaged over its own seeds and '
              'the across-seed term is omitted from the change.')
        f['_jf_pos_mean'] = f[pos_jf].mean(axis=1)
        f['_jf_neg_mean'] = f[neg_jf].mean(axis=1)
        pairs = [('_jf_pos_mean', '_jf_neg_mean')]

    delta_cols = []
    for i, (pc, nc) in enumerate(pairs, start=1):
        f[f'_delta_s{i}'] = f[pc] - f[nc]
        delta_cols.append(f'_delta_s{i}')

    bad = f[[c for pair in pairs for c in pair]].isna().any(axis=1)
    if bad.any():
        print(f'[info] dropping {int(bad.sum())} row(s) with a missing metric')
        f = f.loc[~bad].reset_index(drop=True)

    dropped_null = 0
    if not args.include_null and 'is_null' in f.columns:
        before = len(f)
        f = f.loc[f.is_null == 0].reset_index(drop=True)
        dropped_null = before - len(f)

    rej_cols = ['_neg_abstained'] if has_rej else []

    video_col = _resolve_video_col(f)
    rng = np.random.default_rng(args.seed)

    print(f'  original : {", ".join(args.results)}')
    print(f'  {label} : {", ".join(args.negative)}')
    print(f'Paired on {keys}' + (f'; {dropped_null} Null row(s) dropped'
                                 if dropped_null else ''))
    print(f'Bootstrap: {args.n_boot} replicates clustered on "{video_col}" '
          f'({f[video_col].nunique()} videos / {len(f)} expressions), '
          f'seed={args.seed}')
    print(f'Reported as mean ± {CI_LEVEL:.0%} CI half-width '
          '(t x video-clustered bootstrap SE, df = videos - 1).')
    print('dJ&F is PAIRED: computed per sample and then averaged, so the shared '
          'video variation cancels and the interval is tighter than the two '
          'marginal ones.')
    if not has_rej:
        print(f'[info] no "abstained" column in {args.negative[0]}: the '
              'rejection rate is omitted.')

    # ---- the groups to report --------------------------------------------
    if args.subset is not None:
        if 'mod_split' not in f.columns:
            sys.exit('[fatal] --subset needs a mod_split column, which these '
                     'results do not have')
        base = f.loc[f.mod_split == args.subset].reset_index(drop=True)
        if base.empty:
            sys.exit(f'[fatal] no rows with mod_split == {args.subset!r}')
        groups = [(args.subset, base)]
    else:
        base = f
        groups = [('overall', f)]
        if 'mod_split' in f.columns:
            groups += [(m, f.loc[f.mod_split == m]) for m in MOD_SPLITS]
    if args.by:
        if args.by not in base.columns:
            # the leading-underscore columns are this script's own working
            # columns, so they are not offered as something to group by
            sys.exit(f'[fatal] no column "{args.by}"; available columns: '
                     f'{[c for c in base.columns if not c.startswith("_")]}')
        groups += [(f'{args.by}=={v}',
                    base.loc[base[args.by].astype(str) == str(v)])
                   for v in sorted(base[args.by].dropna().astype(str).unique())]

    rows = []
    for lab, sub in groups:
        if len(sub) == 0:
            continue
        pm = clustered_mean(sub, [c for c, _ in pairs], video_col, rng,
                            args.n_boot)
        nm = clustered_mean(sub, [c for _, c in pairs], video_col, rng,
                            args.n_boot)
        dm = clustered_mean(sub, delta_cols, video_col, rng, args.n_boot)
        if np.isfinite(dm[1]) and dm[1] > 0:
            pv = t_pvalue(dm[0] / dm[1], dm[2])
            ptxt = f'{pv:.4f}' if np.isfinite(pv) else 'n/a'
        else:
            ptxt = 'n/a'
        row = [lab, len(sub), pm[3], fmt(pm), fmt(nm), fmt(dm, signed=True),
               ptxt]
        if has_rej:
            row.append(fmt(clustered_mean(sub, rej_cols, video_col, rng,
                                          args.n_boot)))
        rows.append(row)

    headers = ['Subset', 'samples', 'videos', 'original', label,
               'dJ&F (paired) ↑', 'p']
    if has_rej:
        headers.append(f'{label} rejection ↑')
    print('\nJ&F against the original ground truth, and the per-sample paired '
          'change')
    print(tabulate.tabulate(rows, headers=headers, tablefmt='grid',
                            numalign='right'))


if __name__ == '__main__':
    main()