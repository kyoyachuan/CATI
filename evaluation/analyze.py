#!/usr/bin/env python3
"""
Report J, F and J&F with video-clustered bootstrap confidence intervals.

Expressions from the same video share frames, objects and separation quality,
so the bootstrap resamples videos rather than expressions; treating expressions
as independent understates the uncertainty. The reported +- is the HALF-WIDTH of
a 95% interval (t x SE), not a standard error.

    python analyze.py --results results.csv

evaluate.py carries every metadata column into its results file, so nothing else
has to be loaded or joined. Several result files are treated as training seeds of
the same model, and the interval then combines the bootstrap and across-seed
terms:

    python analyze.py --results seed1.csv seed2.csv seed3.csv

--by adds a breakdown by any column of the results file, for example the object
category, optionally restricted to one modality subset with --subset:

    python analyze.py --results results.csv --by category --subset Audio-Centric

--compare adds a second model evaluated on the same rows and reports the paired
difference. Both models see the same videos, so the video-to-video variation
that makes each marginal interval wide is common to both and cancels in the
difference; comparing two marginal intervals instead is far more conservative
and can hide a real gain.

analyze_counterfactual.py and analyze_perturbation.py import the interval
machinery below, so the three tables are computed the same way.
"""

import argparse
import sys

import numpy as np
import pandas as pd
import tabulate

VIDEO_COL_CANDIDATES = ('vid', 'video_id', 'video', 'vid_id')
CATEGORY_COL_CANDIDATES = ('category', 'subcategory')
N_BOOT = 2000
SEED = 0

# ---- 95% CI machinery ----------------------------------------------------
CI_LEVEL = 0.95          # the table's +- is this interval's half-width

# Student-t critical values for the two-sided 95% interval, indexed by df.
# The multiplier follows the number of CLUSTERS, not the number of samples.
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160,
        14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
        20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
        26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042}


def t_crit(df):
    """Two-sided 95% t multiplier. Exact table to df=30, asymptotic beyond."""
    if df is None or not np.isfinite(df) or df < 1:
        return np.nan
    df = float(df)
    if df <= 30:
        return _T95[int(round(df))]
    z = 1.959964
    return z + (z ** 3 + z) / (4.0 * df)      # <1% error for df > 30


def welch_df(v1, df1, v2, df2):
    """Effective df for a variance that is the SUM of two independent components (Welch-Satterthwaite)."""
    tot = v1 + v2
    if tot <= 0:
        return np.nan
    denom = 0.0
    if v1 > 0 and df1 and df1 > 0:
        denom += (v1 ** 2) / df1
    if v2 > 0 and df2 and df2 > 0:
        denom += (v2 ** 2) / df2
    if denom <= 0:
        return np.nan
    return (tot ** 2) / denom


def _resolve_video_col(df):
    """Find the column that identifies the video (the resampling cluster)."""
    for c in VIDEO_COL_CANDIDATES:
        if c in df.columns:
            return c
    raise KeyError(
        f'No video-id column found. Tried {VIDEO_COL_CANDIDATES}; '
        f'available columns: {list(df.columns)}'
    )


def _resolve_category_col(df, requested):
    """The column to group the per-category table by, or None if there is none."""
    if requested not in (None, 'auto'):
        if requested not in df.columns:
            sys.exit(f'[fatal] no column "{requested}"; '
                     f'available columns: {list(df.columns)}')
        return requested
    for c in CATEGORY_COL_CANDIDATES:
        if c in df.columns:
            return c
    return None


def video_clustered_boot(sub, video_col, rng, seed_cols=None, n_boot=N_BOOT):
    """Video-clustered bootstrap for (miou, F_score, J&F), over one or more seeds."""
    if seed_cols is None:
        seed_cols = [('miou', 'F_score')]
    n_seeds = len(seed_cols)
    nan2 = (np.nan, np.nan)
    nan3 = (np.nan, np.nan, np.nan)
    empty = ({'miou': nan3, 'F_score': nan3, 'J&F': nan3},
             {'n_vid': 0, 'boot_se': np.nan, 'seed_se': np.nan,
              'df': np.nan, 'per_seed': []})
    if len(sub) == 0:
        return empty

    codes, _ = pd.factorize(sub[video_col].astype(str).to_numpy())
    n_vid = int(codes.max()) + 1 if len(codes) else 0

    # per-seed, per-video sums -> every mean is a ratio of sums
    cnt = np.bincount(codes, minlength=n_vid).astype(float)
    S_miou = np.empty((n_seeds, n_vid))
    S_fsc = np.empty((n_seeds, n_vid))
    per_seed_jf = []
    obs_miou_s, obs_fsc_s = [], []
    for i, (mc, fc) in enumerate(seed_cols):
        mi = pd.to_numeric(sub[mc], errors='coerce').to_numpy(dtype=float)
        fs = pd.to_numeric(sub[fc], errors='coerce').to_numpy(dtype=float)
        S_miou[i] = np.bincount(codes, weights=np.nan_to_num(mi), minlength=n_vid)
        S_fsc[i] = np.bincount(codes, weights=np.nan_to_num(fs), minlength=n_vid)
        om, of = float(np.nanmean(mi)), float(np.nanmean(fs))
        obs_miou_s.append(om)
        obs_fsc_s.append(of)
        per_seed_jf.append((om + of) / 2)

    # point estimate = mean over seeds of the observed subset mean
    obs_miou = float(np.mean(obs_miou_s))
    obs_fsc = float(np.mean(obs_fsc_s))
    obs_jf = (obs_miou + obs_fsc) / 2

    # --- seed component: SE of the mean across seeds -------------------
    if n_seeds > 1:
        seed_se_miou = float(np.std(obs_miou_s, ddof=1) / np.sqrt(n_seeds))
        seed_se_fsc = float(np.std(obs_fsc_s, ddof=1) / np.sqrt(n_seeds))
        seed_se_jf = float(np.std(per_seed_jf, ddof=1) / np.sqrt(n_seeds))
    else:
        seed_se_miou = seed_se_fsc = seed_se_jf = 0.0

    # --- test-set component: clustered bootstrap of the seed mean ------
    if n_vid < 2:
        # a single cluster carries no between-video information
        b_se_miou = b_se_fsc = b_se_jf = np.nan
    else:
        draws = rng.integers(0, n_vid, size=(n_boot, n_vid))
        denom = cnt[draws].sum(axis=1)
        denom[denom == 0] = np.nan
        bm = np.stack([S_miou[i][draws].sum(axis=1) / denom for i in range(n_seeds)])
        bf = np.stack([S_fsc[i][draws].sum(axis=1) / denom for i in range(n_seeds)])
        bm, bf = bm.mean(axis=0), bf.mean(axis=0)      # average over seeds
        b_se_miou = float(np.nanstd(bm, ddof=1))
        b_se_fsc = float(np.nanstd(bf, ddof=1))
        b_se_jf = float(np.nanstd((bm + bf) / 2, ddof=1))

    df_boot = n_vid - 1
    df_seed = (n_seeds - 1) if n_seeds > 1 else None

    def total(b, s):
        """(combined SE, effective df) for the sum of the two variance terms."""
        if not np.isfinite(b):
            return np.nan, np.nan
        se = float(np.sqrt(b ** 2 + s ** 2))
        if n_seeds > 1 and s > 0:
            dfe = welch_df(b ** 2, df_boot, s ** 2, df_seed)
        else:
            dfe = df_boot
        return se, dfe

    stats = {'miou': (obs_miou,) + total(b_se_miou, seed_se_miou),
             'F_score': (obs_fsc,) + total(b_se_fsc, seed_se_fsc),
             'J&F': (obs_jf,) + total(b_se_jf, seed_se_jf)}
    info = {'n_vid': n_vid, 'boot_se': b_se_jf,
            'seed_se': seed_se_jf if n_seeds > 1 else np.nan,
            'df': stats['J&F'][2], 'per_seed': per_seed_jf}
    return stats, info


def _jf_boot(sub, cols, codes, n_vid, cnt, draws):
    """Bootstrap replicates of J&F for one model, averaged over its seeds."""
    sM, sF = [], []
    for mc, fc in cols:
        mi = pd.to_numeric(sub[mc], errors='coerce').to_numpy(dtype=float)
        fs = pd.to_numeric(sub[fc], errors='coerce').to_numpy(dtype=float)
        sM.append(np.bincount(codes, weights=np.nan_to_num(mi), minlength=n_vid))
        sF.append(np.bincount(codes, weights=np.nan_to_num(fs), minlength=n_vid))
    denom = cnt[draws].sum(axis=1)
    denom[denom == 0] = np.nan
    bM = np.mean([x[draws].sum(axis=1) / denom for x in sM], axis=0)
    bF = np.mean([x[draws].sum(axis=1) / denom for x in sF], axis=0)
    return (bM + bF) / 2.0


def _jf_obs(sub, cols):
    """Observed J&F per seed, and their mean."""
    per = []
    for mc, fc in cols:
        mi = pd.to_numeric(sub[mc], errors='coerce').to_numpy(dtype=float)
        fs = pd.to_numeric(sub[fc], errors='coerce').to_numpy(dtype=float)
        per.append((float(np.nanmean(mi)) + float(np.nanmean(fs))) / 2.0)
    return float(np.mean(per)), per


def paired_diff(sub, video_col, rng, cols_a, cols_b, n_boot=N_BOOT):
    """Paired video-clustered bootstrap for J&F(A) - J&F(B) on the same rows."""
    out = {'diff': np.nan, 'se': np.nan, 'df': np.nan, 'n_vid': 0,
           'a': np.nan, 'b': np.nan, 'per_seed': []}
    if len(sub) == 0:
        return out
    codes, _ = pd.factorize(sub[video_col].astype(str).to_numpy())
    n_vid = int(codes.max()) + 1
    out['n_vid'] = n_vid
    a_mean, a_per = _jf_obs(sub, cols_a)
    b_mean, b_per = _jf_obs(sub, cols_b)
    out['a'], out['b'], out['diff'] = a_mean, b_mean, a_mean - b_mean
    if n_vid < 2:
        return out

    cnt = np.bincount(codes, minlength=n_vid).astype(float)
    draws = rng.integers(0, n_vid, size=(n_boot, n_vid))      # shared draw
    d_boot = (_jf_boot(sub, cols_a, codes, n_vid, cnt, draws)
              - _jf_boot(sub, cols_b, codes, n_vid, cnt, draws))
    se_boot = float(np.nanstd(d_boot, ddof=1))
    df_boot = n_vid - 1

    se_seed, df_seed = 0.0, None
    if len(cols_a) == len(cols_b) and len(cols_a) > 1:
        ds = np.array(a_per) - np.array(b_per)
        out['per_seed'] = [float(x) for x in ds]
        se_seed = float(np.std(ds, ddof=1) / np.sqrt(len(ds)))
        df_seed = len(ds) - 1

    se = float(np.sqrt(se_boot ** 2 + se_seed ** 2))
    df = welch_df(se_boot ** 2, df_boot, se_seed ** 2, df_seed) if se_seed > 0 else df_boot
    out.update(se=se, df=df, se_boot=se_boot, se_seed=se_seed)
    return out


def t_pvalue(t, df):
    """Two-sided p for a t statistic, without scipy (exact for integer-ish df)."""
    if not (np.isfinite(t) and np.isfinite(df)) or df < 1:
        return np.nan
    x = df / (df + t * t)                      # regularised incomplete beta
    a, b = df / 2.0, 0.5
    # continued-fraction-free series via numpy: use the relation to the
    ts = np.linspace(0.0, x, 20001)
    f = np.where(ts > 0, ts ** (a - 1) * (1 - ts) ** (b - 1), 0.0)
    ib = np.trapezoid(f, ts) if hasattr(np, 'trapezoid') else np.trapz(f, ts)
    from math import lgamma, exp
    beta = exp(lgamma(a) + lgamma(b) - lgamma(a + b))
    return float(min(1.0, max(0.0, ib / beta)))




def clustered_mean(frame, cols, video_col, rng, n_boot=N_BOOT):
    """
    Video-clustered bootstrap for the mean of one per-row quantity, given once
    per training seed as `cols`.

    The same decomposition as video_clustered_boot: the bootstrap term resamples
    videos, the seed term is the SE of the mean across seeds, and the two are
    added in quadrature with a Welch-Satterthwaite df. Rows whose value is NaN
    contribute nothing, so a column may legitimately cover part of the subset.

    Returns (mean, se, df, n_vid, n_used).
    """
    if len(frame) == 0:
        return np.nan, np.nan, np.nan, 0, 0

    per_seed, sums, used = [], [], 0
    codes, _ = pd.factorize(frame[video_col].astype(str).to_numpy())
    n_vid = int(codes.max()) + 1
    cnt = np.zeros(n_vid)
    for c in cols:
        x = pd.to_numeric(frame[c], errors='coerce').to_numpy(dtype=float)
        ok = np.isfinite(x)
        used = max(used, int(ok.sum()))
        per_seed.append(float(np.nanmean(x)) if ok.any() else np.nan)
        sums.append(np.bincount(codes, weights=np.nan_to_num(x), minlength=n_vid))
        cnt = np.maximum(cnt, np.bincount(codes, weights=ok.astype(float),
                                          minlength=n_vid))
    mean = float(np.mean(per_seed)) if np.isfinite(per_seed).all() else np.nan
    if not np.isfinite(mean) or n_vid < 2:
        return mean, np.nan, np.nan, n_vid, used

    n_seeds = len(cols)
    seed_se = (float(np.std(per_seed, ddof=1) / np.sqrt(n_seeds))
               if n_seeds > 1 else 0.0)
    draws = rng.integers(0, n_vid, size=(n_boot, n_vid))
    den = cnt[draws].sum(axis=1)
    den[den == 0] = np.nan
    b = np.mean([s[draws].sum(axis=1) / den for s in sums], axis=0)
    boot_se = float(np.nanstd(b, ddof=1))
    se = float(np.sqrt(boot_se ** 2 + seed_se ** 2))
    df = (welch_df(boot_se ** 2, n_vid - 1, seed_se ** 2, n_seeds - 1)
          if seed_se > 0 else n_vid - 1)
    return mean, se, df, n_vid, used


def fmt(stat, nd=4, signed=False):
    """'mean ± h' where h is the 95% CI HALF-WIDTH (t_crit x SE), so the printed interval is [mean - h, mean + h]."""
    mean, se, df = (stat + (np.nan,))[:3] if len(stat) < 3 else stat[:3]
    if not np.isfinite(mean):
        return 'n/a'
    m = f'{mean:+.{nd}f}' if signed else f'{mean:.{nd}f}'
    tc = t_crit(df)
    if not (np.isfinite(se) and np.isfinite(tc)):
        return f'{m} ± n/a'
    return f'{m} ± {tc * se:.{nd}f}'


KEY_COLS = ('vid', 'fid', 'exp')
METRIC_COLS = ('miou', 'F_score')


def _keys(df):
    """The columns that identify a row, for checking that two files line up."""
    return [c for c in KEY_COLS if c in df.columns]


def _same_rows(a, b, path, reference):
    """Fail unless b describes exactly the same rows, in the same order, as a."""
    if len(a) != len(b):
        sys.exit(f'[fatal] {path} has {len(b)} rows but {reference} has '
                 f'{len(a)}; they describe different selections')
    keys = _keys(a)
    if not keys:
        print(f'[warn] {path}: no {KEY_COLS} columns to check against '
              f'{reference}; falling back to row order alone')
        return
    for c in keys:
        if not a[c].astype(str).equals(b[c].astype(str)):
            sys.exit(f'[fatal] {path} does not line up with {reference}: '
                     f'column "{c}" differs')


def load(result_paths):
    """
    Read one or more result files written by evaluate.py.

    Each file already carries the metadata columns, so the first file is the
    frame everything else is checked against; later files contribute only their
    metric columns, as further training seeds of the same model.
    """
    base = pd.read_csv(result_paths[0]).reset_index(drop=True)
    for c in METRIC_COLS:
        if c not in base.columns:
            sys.exit(f'[fatal] {result_paths[0]} has no "{c}" column; it does '
                     'not look like a results file from evaluate.py')
    if base[list(METRIC_COLS)].isna().any().any():
        sys.exit(f'[fatal] {result_paths[0]} contains missing metric values')

    cols = [METRIC_COLS]
    for k, path in enumerate(result_paths[1:], start=2):
        m = pd.read_csv(path).reset_index(drop=True)
        _same_rows(base, m, path, result_paths[0])
        if m[list(METRIC_COLS)].isna().any().any():
            sys.exit(f'[fatal] {path} contains missing metric values')
        base[f'miou_s{k}'] = m['miou'].to_numpy()
        base[f'F_score_s{k}'] = m['F_score'].to_numpy()
        cols.append((f'miou_s{k}', f'F_score_s{k}'))
    return base, cols


# C-Ref-AVSBench reports the three modality subsets alongside the overall score.
MOD_SPLITS = ('Audio-Centric', 'AV-Grounded', 'Visual-Centric')
SUBSETS = [('overall', lambda f: f)] + [
    (name, (lambda n: lambda f: f.loc[f.mod_split == n])(name)) for name in MOD_SPLITS
]


def report_groups(groups, video_col, rng, seed_cols, cmp_cols, args, has_rej,
                  show_videos=False):
    """
    Statistics for a list of (label, rows) groups: the value rows, the per-seed
    decomposition, and the paired differences when a comparison is given. The
    modality subsets and the per-category breakdown share this path, so the two
    tables are computed identically.
    """
    rows, per_seed_rows, diff_rows = [], [], []
    for label, sub in groups:
        if len(sub) == 0:
            continue

        stats, info = video_clustered_boot(sub, video_col, rng,
                                           seed_cols=seed_cols,
                                           n_boot=args.n_boot)
        row = [label, len(sub)]
        if show_videos:
            row.append(info['n_vid'])
        row += [fmt(stats['miou']), fmt(stats['F_score']), fmt(stats['J&F'])]
        if has_rej:
            row.append(f"{100 * sub['abstained'].mean():.1f}")
        rows.append(row)
        per_seed_rows.append(
            [label, len(sub), info['n_vid']]
            + [f'{v:.4f}' for v in info['per_seed']]
            + [f"{info['boot_se']:.4f}" if np.isfinite(info['boot_se']) else 'n/a',
               f"{info['seed_se']:.4f}" if np.isfinite(info['seed_se']) else 'n/a',
               f"{info['df']:.0f}" if np.isfinite(info['df']) else 'n/a',
               fmt(stats['J&F'])])

        if cmp_cols:
            d = paired_diff(sub, video_col, rng, seed_cols, cmp_cols,
                            n_boot=args.n_boot)
            tc = t_crit(d['df'])
            if np.isfinite(d['se']) and np.isfinite(tc):
                h = tc * d['se']
                t = d['diff'] / d['se'] if d['se'] > 0 else np.nan
                pval = t_pvalue(t, d['df'])
                diff_rows.append([
                    label, len(sub), d['n_vid'], f"{d['a']:.4f}",
                    f"{d['b']:.4f}", f"{d['diff']:+.4f} ± {h:.4f}",
                    'yes' if (d['diff'] - h) * (d['diff'] + h) > 0 else 'no',
                    f'{pval:.4f}' if np.isfinite(pval) else 'n/a'])
            else:
                diff_rows.append([label, len(sub), d['n_vid'], 'n/a', 'n/a',
                                  'n/a', 'n/a', 'n/a'])
    return rows, per_seed_rows, diff_rows


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', nargs='+', required=True,
                   help='one file per training seed of the model')
    p.add_argument('--compare', nargs='*', default=[],
                   help='a second model on the same rows, one file per seed')
    p.add_argument('--compare-label', default='baseline')
    p.add_argument('--by', nargs='?', const='auto', default=None,
                   help='also report a breakdown by this column, e.g. category; '
                        'with no value the first category-like column is used')
    p.add_argument('--subset', default=None, choices=MOD_SPLITS,
                   help='restrict the --by breakdown to one modality subset')
    p.add_argument('--n-boot', type=int, default=N_BOOT)
    p.add_argument('--seed', type=int, default=SEED)
    args = p.parse_args()

    f, seed_cols = load(args.results)
    cmp_cols = []
    if args.compare:
        g, gcols = load(args.compare)
        _same_rows(f, g, args.compare[0], args.results[0])
        for k, (mc, fc) in enumerate(gcols, start=1):
            f[f'miou_c{k}'] = g[mc].to_numpy()
            f[f'F_score_c{k}'] = g[fc].to_numpy()
            cmp_cols.append((f'miou_c{k}', f'F_score_c{k}'))

    video_col = _resolve_video_col(f)
    rng = np.random.default_rng(args.seed)
    n_seeds = len(seed_cols)

    for i, path in enumerate(args.results, start=1):
        print(f'  seed{i}  : {path}')
    for i, path in enumerate(args.compare, start=1):
        print(f'  {args.compare_label} seed{i}: {path}')
    print(f'Bootstrap: {args.n_boot} replicates clustered on "{video_col}" '
          f'({f[video_col].nunique()} videos / {len(f)} expressions), '
          f'seed={args.seed}')
    if n_seeds > 1:
        print(f'Reported as the mean over {n_seeds} seeds ± {CI_LEVEL:.0%} CI '
              'half-width, combining the bootstrap and across-seed terms in '
              'quadrature (Welch-Satterthwaite df).')
    else:
        print(f'Reported as mean ± {CI_LEVEL:.0%} CI half-width '
              '(t x video-clustered bootstrap SE, df = videos - 1). Pass more '
              'result files to include training-seed variance.')
    if cmp_cols and len(cmp_cols) != n_seeds:
        print(f'[warn] {n_seeds} primary seed(s) against {len(cmp_cols)} '
              'comparison seed(s): the across-seed term is omitted from the '
              'paired difference.')

    has_rej = 'abstained' in f.columns
    groups = [(label, select(f)) for label, select in SUBSETS]
    rows, per_seed_rows, diff_rows = report_groups(
        groups, video_col, rng, seed_cols, cmp_cols, args, has_rej)

    def headers_for(first, show_videos=False):
        h = [first, 'samples'] + (['videos'] if show_videos else [])
        h += ['J', 'F', 'J&F']
        return h + ['rej. %'] if has_rej else h

    print()
    print(tabulate.tabulate(rows, headers=headers_for('Subset'),
                            tablefmt='grid', numalign='right'))

    if diff_rows:
        print(f'\nPaired difference in J&F, primary minus {args.compare_label} '
              '(the same videos are resampled for both)')
        print(tabulate.tabulate(
            diff_rows,
            headers=['Subset', 'samples', 'videos', 'primary',
                     args.compare_label, 'diff ± 95% CI', 'excl. 0', 'p'],
            tablefmt='grid', numalign='right'))

    if n_seeds > 1:
        print('\nPer-seed J&F and variance decomposition')
        print(tabulate.tabulate(
            per_seed_rows,
            headers=(['Subset', 'samples', 'videos']
                     + [f'seed{i}' for i in range(1, n_seeds + 1)]
                     + ['boot SE', 'seed SE', 'df', 'mean ± 95% CI']),
            tablefmt='grid', numalign='right'))

    if args.by is None:
        return
    cat_col = _resolve_category_col(f, args.by)
    if cat_col is None:
        print(f'\n[warn] no column to break down by; tried '
              f'{CATEGORY_COL_CANDIDATES}. Pass --by <column>.')
        return

    base = f if args.subset is None else f.loc[f.mod_split == args.subset]
    scope = 'all expressions' if args.subset is None else args.subset
    cat_groups = [(str(v), base.loc[base[cat_col].astype(str) == str(v)])
                  for v in sorted(base[cat_col].dropna().astype(str).unique())]
    cat_rows, cat_seed_rows, cat_diff_rows = report_groups(
        cat_groups, video_col, rng, seed_cols, cmp_cols, args, has_rej,
        show_videos=True)

    print(f'\nBy "{cat_col}" ({scope})')
    print(tabulate.tabulate(cat_rows,
                            headers=headers_for(cat_col, show_videos=True),
                            tablefmt='grid', numalign='right'))

    if cat_diff_rows:
        print(f'\nPaired difference in J&F by "{cat_col}", '
              f'primary minus {args.compare_label}')
        print(tabulate.tabulate(
            cat_diff_rows,
            headers=[cat_col, 'samples', 'videos', 'primary',
                     args.compare_label, 'diff ± 95% CI', 'excl. 0', 'p'],
            tablefmt='grid', numalign='right'))


if __name__ == '__main__':
    main()