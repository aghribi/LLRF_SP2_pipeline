#!/usr/bin/env python3
"""Departure-from-normal score per recorded signal, L-D2.

Design: anomalies_llrf_local/LLRF_SP2_design_L_D2_precursor_score_20261209.md
(approved 2026-12-10). Input: d1c_windows.parquet (R-0034).

One GroupShuffleSplit by event over faults and normal events. Models fit
on the criterion windows of the training normal events; test faults
matched to test normal events (dt, then nearest t_hi). Per recorded
signal (21 groups) a group error: S1 probabilistic PCA (k = 2, negative
log-likelihood), S2 autoencoder (hidden 32, latent 2, reconstruction
plus latent Mahalanobis distance, mean over 5 seeds), S2a the same on
analog columns only. Group term: -log of the survival probability of
the error under out-of-fold normal errors (5 folds by event) of the
same dt class; score = sum of terms. S0: the D1c detector parts over
their normal 99th percentiles, max of the two. S3: one logistic
regression, fault against matched normal criterion windows, on the
PCA components of all groups.

Comparisons at equal realised false-alarm rate: thresholds at the
99th percentile of the matched normal test criterion windows; event
bootstrap within each split; the rule uses the median over splits of
the lower bounds. Gates: onset windows (positive control), 34-100 ms
criterion windows for S2 and S2a against S0, near against far (> 300
ms), S2 against S1, conditional threshold (EpICL on cavity and dt of
out-of-fold normal scores) against the global and a per cavity x dt
empirical threshold. Explanation: excess contribution (fault share
minus normal share) per group, against 5 random partitions of the
columns.
"""
import argparse
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import investigate_time_to_trip as ttt  # noqa: E402

from utilities.reporting.manifest import save_manifest  # noqa: E402

# torch 2.14 routes some eager kernels through Triton, which compiles a
# C helper needing Python.h; CRIANN GPU nodes have no Python headers.
os.environ.setdefault('TORCH_DISABLE_NATIVE_JIT', '1')
TABLE = 'd1c_windows_v8/d1c_windows.parquet'
WINDOWS = 'L_D1c_windows.yaml'
OUT = ttt.STORE / 'd2_score_v8'
N_SPLITS, TEST_SIZE = 10, 0.3
N_FOLDS = 5
K = 2
HIDDEN = 32
SEEDS = (0, 1, 2, 3, 4)
EPOCHS, PATIENCE, BATCH, LR = 300, 20, 256, 1e-3
MIN_DT_CLASS = 100
RATE = 0.01
CLIP_P = 1e-7
Z_CLIP = -stats.norm.ppf(CLIP_P)
N_BOOT = 2000
N_NULL = 5
N_PERM = 3
NEAR = (34.0, 100.0)
FAR = 300.0
NEGATIVE_CONTROLS = ('Absence autorisation RF', 'Coupure externe rapide')
SMOKE_EVERY = 8


def groups_of(features, analog_only=False):
    """Columns per recorded signal; analog_only drops binary channels."""
    cols = [c for c in features if not analog_only
            or not ttt.WINDOW_FEATURE.sub('', c).endswith(' binary')]
    g = {}
    for c in cols:
        g.setdefault(ttt.signal_of(c), []).append(c)
    return dict(sorted(g.items()))


def random_partition(groups, seed):
    """The same column counts per group, columns shuffled."""
    cols = np.array([c for v in groups.values() for c in v])
    np.random.default_rng(seed).shuffle(cols)
    out, i = {}, 0
    for v in groups.values():
        out[f'r{len(out):02d}'] = cols[i:i + len(v)].tolist()
        i += len(v)
    return out


def dt_class(dt, counts):
    """dt, or -1 for dt values with under MIN_DT_CLASS training normal
    events."""
    small = {d for d, n in counts.items() if n < MIN_DT_CLASS}
    return np.where(np.isin(dt, list(small)) | ~np.isin(dt, list(counts)),
                    -1.0, dt)


class NormalQuantiles:
    """Empirical quantile transform to a standard normal, per column.

    sklearn's QuantileTransformer sends values within an absolute 1e-7
    of the fitted extremes to the clip bound, which collapses columns
    spanning ~1e-8 (trend accelerations) whatever the pre-scaling. Same
    two-sided interpolation for ties, without that margin; probabilities
    clipped at CLIP_P, so values beyond the fitted range sit at
    +/- 5.2.
    """

    def __init__(self, n_quantiles):
        self.n_quantiles = n_quantiles

    def fit(self, x):
        self.references_ = np.linspace(0, 1, self.n_quantiles)
        self.quantiles_ = np.quantile(x, self.references_, axis=0)
        return self

    def transform(self, x):
        r = self.references_
        p = np.empty_like(x, dtype=float)
        for j, q in enumerate(self.quantiles_.T):
            p[:, j] = 0.5 * (np.interp(x[:, j], q, r)
                             - np.interp(-x[:, j], -q[::-1], -r[::-1]))
        return stats.norm.ppf(np.clip(p, CLIP_P, 1 - CLIP_P))


def transform(train_norm, frames, features, cls_tr, cls_of):
    """Per dt class, quantile transform to a standard normal fitted on
    the training normal windows; returns transformed arrays."""
    fits = {}
    for c in np.unique(cls_tr):
        x = train_norm[features].to_numpy(float)[cls_tr == c]
        fits[c] = NormalQuantiles(min(1000, len(x))).fit(x)
    out = []
    for f, cls in zip(frames, cls_of):
        x = f[features].to_numpy(float)
        z = np.empty_like(x)
        for c in np.unique(cls):
            m = cls == c
            z[m] = fits.get(c, fits[-1.0] if -1.0 in fits else
                            next(iter(fits.values()))).transform(x[m])
        out.append(z)
    return out


def ppca_errors(z_fit, z_eval, idx, k):
    """Per group, -log-likelihood under probabilistic PCA with k
    components."""
    err = []
    for cols in idx:
        p = PCA(n_components=min(k, len(cols))).fit(z_fit[:, cols])
        err.append(-p.score_samples(z_eval[:, cols]))
    return np.stack(err, axis=1)


class GroupAE:
    """One autoencoder per group, trained as one batched model; groups
    do not share weights, early stopping is tracked per group."""

    def __init__(self, idx, seed, device, k):
        import torch
        self.t = torch
        self.idx, self.device, self.k = idx, device, k
        g, p = len(idx), max(len(c) for c in idx)
        self.mask = torch.zeros(g, p, device=device)
        for i, c in enumerate(idx):
            self.mask[i, :len(c)] = 1
        gen = torch.Generator().manual_seed(seed)

        def w(*shape):
            fan = shape[-2]
            return torch.nn.Parameter((torch.randn(*shape, generator=gen)
                                       / np.sqrt(fan)).to(device))
        self.params = [w(g, p, HIDDEN), w(g, 1, HIDDEN),
                       w(g, HIDDEN, k), w(g, 1, k),
                       w(g, k, HIDDEN), w(g, 1, HIDDEN),
                       w(g, HIDDEN, p), w(g, 1, p)]

    def pad(self, z):
        """(n, groups, width) with zeros outside each group."""
        t = self.t
        x = t.zeros(len(z), *self.mask.shape, device=self.device)
        for i, c in enumerate(self.idx):
            x[:, i, :len(c)] = t.as_tensor(z[:, c], dtype=t.float32,
                                           device=self.device)
        return x

    def forward(self, x, params=None):
        t = self.t
        w1, b1, w2, b2, w3, b3, w4, b4 = params or self.params
        h = t.relu(t.einsum('ngp,gph->ngh', x, w1) + b1.transpose(0, 1))
        lat = t.einsum('ngh,ghk->ngk', h, w2) + b2.transpose(0, 1)
        h = t.relu(t.einsum('ngk,gkh->ngh', lat, w3) + b3.transpose(0, 1))
        rec = t.einsum('ngh,ghp->ngp', h, w4) + b4.transpose(0, 1)
        err = (((rec - x) * self.mask) ** 2).sum(-1) / self.mask.sum(-1)
        return err, lat

    def fit(self, z, events, seed):
        """Adam on minibatches; a fifth of the events held out for early
        stopping, best weights kept per group."""
        t = self.t
        rng = np.random.default_rng(seed)
        ev = np.unique(events)
        val_ev = rng.choice(ev, max(1, len(ev) // 5), replace=False)
        val = np.isin(events, val_ev)
        x_tr, x_va = self.pad(z[~val]), self.pad(z[val])
        opt = t.optim.Adam(self.params, lr=LR)
        best = [p.detach().clone() for p in self.params]
        best_err = t.full((len(self.idx),), float('inf'),
                          device=self.device)
        wait = t.zeros(len(self.idx), device=self.device)
        for _ in range(EPOCHS):
            order = rng.permutation(len(x_tr))
            for s in range(0, len(order), BATCH):
                err, _ = self.forward(x_tr[order[s:s + BATCH]])
                opt.zero_grad()
                err.mean(0).sum().backward()
                opt.step()
            with t.no_grad():
                v = self.forward(x_va)[0].mean(0)
                better = v < best_err
                best_err = t.where(better, v, best_err)
                wait = t.where(better, t.zeros_like(wait), wait + 1)
                for b, p in zip(best, self.params):
                    b[better] = p.detach()[better]
            if bool((wait >= PATIENCE).all()):
                break
        with t.no_grad():
            for b, p in zip(best, self.params):
                p.copy_(b)
            _, lat = self.forward(self.pad(z))
            self.mu = lat.mean(0)
            d = lat - self.mu
            cov = t.einsum('ngk,ngl->gkl', d, d) / max(1, len(z) - 1)
            self.prec = t.linalg.inv(
                cov + 1e-6 * t.eye(self.k, device=self.device))
        return self

    def errors(self, z):
        """Reconstruction error plus squared latent Mahalanobis distance
        per group, (n, groups)."""
        t = self.t
        out = []
        with t.no_grad():
            for s in range(0, len(z), 4096):
                err, lat = self.forward(self.pad(z[s:s + 4096]))
                d = lat - self.mu
                m = t.einsum('ngk,gkl,ngl->ng', d, self.prec, d)
                out.append((err + m).cpu().numpy())
        return np.concatenate(out)


def ae_errors(z_fit, ev_fit, z_eval, idx, seed, device, k):
    """Group errors of one autoencoder fit."""
    return GroupAE(idx, seed, device, k).fit(z_fit, ev_fit, seed) \
        .errors(z_eval)


def terms(err_eval, err_oof, cls_eval, cls_oof):
    """-log survival probability of each group error under the
    out-of-fold normal errors of the same dt class, floored at
    1 / (n + 1)."""
    out = np.empty_like(err_eval)
    for c in np.unique(cls_eval):
        ref = err_oof[cls_oof == c] if (cls_oof == c).any() else err_oof
        n = len(ref)
        srt = np.sort(ref, axis=0)
        m = cls_eval == c
        for g in range(err_eval.shape[1]):
            above = n - np.searchsorted(srt[:, g], err_eval[m, g],
                                        side='left')
            out[m, g] = -np.log((above + 1) / (n + 1))
    return out


def learned_terms(kind, z_norm, ev_norm, cls_norm, z_eval, cls_eval, idx,
                  seeds, device, k=K):
    """Group terms of S1 ('ppca') or S2 ('ae', mean over seeds) on the
    evaluation rows, and the out-of-fold terms of the training normals."""
    folds = list(GroupKFold(N_FOLDS).split(z_norm, groups=ev_norm))
    t_eval, t_oof = [], []
    for seed in (seeds if kind == 'ae' else (0,)):
        oof = np.empty((len(z_norm), len(idx)))
        for fit, held in folds:
            oof[held] = (ppca_errors(z_norm[fit], z_norm[held], idx, k)
                         if kind == 'ppca' else
                         ae_errors(z_norm[fit], ev_norm[fit], z_norm[held],
                                   idx, seed, device, k))
        err = (ppca_errors(z_norm, z_eval, idx, k) if kind == 'ppca' else
               ae_errors(z_norm, ev_norm, z_eval, idx, seed, device, k))
        t_eval.append(terms(err, oof, cls_eval, cls_norm))
        t_oof.append(terms(oof, oof, cls_norm, cls_norm))
    return np.mean(t_eval, axis=0), np.mean(t_oof, axis=0)


def detector_score(train_norm, frame, features, cls_tr, cls_ev):
    """S0: the D1c detector parts over their training-normal 99th
    percentiles per dt class, max of the two."""
    sh_tr, va_tr = ttt.detector_parts(train_norm, features)
    sh, va = ttt.detector_parts(frame, features)
    out = np.empty(len(frame))
    for c in np.unique(cls_ev):
        ref = cls_tr == c if (cls_tr == c).any() else np.ones_like(cls_tr,
                                                                   bool)
        m = cls_ev == c
        out[m] = np.maximum(sh[m] / np.quantile(sh_tr[ref], 1 - RATE),
                            va[m] / np.quantile(va_tr[ref], 1 - RATE))
    return out


def detection(score, fault_ev, normal_s):
    """Per-event detection share at the 1 % threshold of the normal
    windows: (per-event values, event ids)."""
    thr = np.quantile(normal_s, 1 - RATE)
    det = pd.Series(score > thr).groupby(fault_ev).mean()
    return det.to_numpy(), det.index.to_numpy()


def boot_diff(a, b, fault_ev, normal_a, normal_b, normal_ev, seed):
    """Detection of score a minus score b on the same fault windows,
    each at its own 1 % threshold on the same normal windows; event
    bootstrap (faults and normal events resampled independently).
    Returns point value and 95 % interval."""
    fe, fi = np.unique(fault_ev, return_inverse=True)
    ne, ni = np.unique(normal_ev, return_inverse=True)
    by_n = [np.nonzero(ni == k)[0] for k in range(len(ne))]

    def stat(f_w, n_rows):
        ta = np.quantile(normal_a[n_rows], 1 - RATE)
        tb = np.quantile(normal_b[n_rows], 1 - RATE)
        n = np.bincount(fi, minlength=len(fe))
        da = np.bincount(fi, (a > ta).astype(float), len(fe)) / n
        db = np.bincount(fi, (b > tb).astype(float), len(fe)) / n
        return float(np.sum(f_w * (da - db)) / f_w.sum())
    point = stat(np.ones(len(fe)), np.arange(len(normal_ev)))
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(N_BOOT):
        f_w = np.bincount(rng.integers(0, len(fe), len(fe)),
                          minlength=len(fe))
        rows = np.concatenate([by_n[k] for k in
                               rng.integers(0, len(ne), len(ne))])
        boot.append(stat(f_w, rows))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {'diff': point, 'ci95': [float(lo), float(hi)]}


def near_far(score, fault_ev, t_ms, normal_s, seed):
    """Paired by event: detection at 34-100 ms minus detection beyond
    300 ms, threshold at 1 % of the normal windows; event bootstrap."""
    thr = np.quantile(normal_s, 1 - RATE)
    d = pd.DataFrame({'e': fault_ev, 'det': score > thr,
                      'near': (t_ms >= NEAR[0]) & (t_ms < NEAR[1]),
                      'far': t_ms >= FAR})
    near = d[d.near].groupby('e').det.mean()
    far = d[d.far].groupby('e').det.mean()
    both = near.index.intersection(far.index)
    diff = (near[both] - far[both]).to_numpy()
    if not len(diff):
        return {'diff': None, 'ci95': [None, None], 'n_events': 0}
    rng = np.random.default_rng(seed)
    boot = [diff[rng.integers(0, len(diff), len(diff))].mean()
            for _ in range(N_BOOT)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {'diff': float(diff.mean()), 'ci95': [float(lo), float(hi)],
            'n_events': len(diff)}


def excess(term, score, is_fault, sel):
    """Per group, mean share of the score on fault windows minus on
    normal windows, within the rows sel."""
    share = term / np.maximum(score, 1e-12)[:, None]
    return share[sel & is_fault].mean(0) - share[sel & ~is_fault].mean(0)


def epicl_tail(x_fit, y_fit, x_eval, y_eval):
    """EpICL regression of the log score; tail probability 1 - F."""
    from epicl import EpICLRegressor
    sc = StandardScaler().fit(x_fit)
    m = EpICLRegressor(kv_cache=True).fit(sc.transform(x_fit), y_fit)
    f = m.predict_cdf(sc.transform(x_eval), y_eval)
    return np.clip(1 - f, 1e-12, 1), m, sc


def epicl_qscore(x, y, ev):
    """Out-of-fold quantile score of EpICL on the normal log scores
    (5 folds by event), the CRPS approximation of the t_hi rule."""
    from epicl import EpICLRegressor
    loss = []
    for fit, held in GroupKFold(N_FOLDS).split(x, groups=ev):
        sc = StandardScaler().fit(x[fit])
        m = EpICLRegressor(kv_cache=True).fit(sc.transform(x[fit]), y[fit])
        q = m.predict_quantiles(sc.transform(x[held]), ttt.QUANTS[1:-1])
        a = ttt.QUANTS[1:-1][None, :]
        r = y[held][:, None] - q
        loss.append(np.mean(2 * np.maximum(a * r, (a - 1) * r)))
    return float(np.mean(loss))


def conditions(frame, cavities, with_thi):
    """Cavity one-hot, log dt, and log t_hi if kept."""
    x = [(frame.cavity.to_numpy()[:, None] == np.array(cavities)[None, :])
         .astype(float), np.log(frame.dt_us.to_numpy(float))[:, None]]
    if with_thi:
        x.append(np.log(frame.t_hi_ms.to_numpy(float))[:, None])
    return np.hstack(x)


def cell_tail(score, frame, ref_score, ref_frame):
    """Empirical survival of the score within its cavity x dt cell of
    the out-of-fold normal scores (dt alone under 20 normal windows)."""
    out = np.empty(len(score))
    key = frame.cavity.astype(str) + '|' + frame.dt_us.astype(str)
    rkey = ref_frame.cavity.astype(str) + '|' + ref_frame.dt_us.astype(str)
    for k in key.unique():
        m = (key == k).to_numpy()
        ref = ref_score[(rkey == k).to_numpy()]
        if len(ref) < 20:
            ref = ref_score[(ref_frame.dt_us == frame.dt_us[m].iloc[0])
                            .to_numpy()]
        if not len(ref):
            ref = ref_score
        out[m] = (1 + (ref[None, :] >= score[m][:, None]).sum(1)) \
            / (len(ref) + 1)
    return out


def run_split(a, features, groups, i, tr_ev, te_ev, full, device, seeds,
              smoke):
    """One split of one configuration: scores, gates, explanation."""
    train = a[a.event.isin(tr_ev)]
    test = a[a.event.isin(te_ev)]
    norm = train[~train.is_fault & (train.kind == 'criterion')]
    pairs = ttt.matched_pairs(test, 'dt_thi')
    test = test[test.event.isin(list(pairs) + list(pairs.values()))]
    counts = norm.groupby('event').dt_us.first().value_counts().to_dict()
    cls_n = dt_class(norm.dt_us.to_numpy(), counts)
    cls_t = dt_class(test.dt_us.to_numpy(), counts)
    z_n, z_t = transform(norm, [norm, test], features, cls_n,
                         [cls_n, cls_t])
    col = {c: k for k, c in enumerate(features)}
    ev_n = norm.event.to_numpy()
    is_f = test.is_fault.to_numpy()
    t_ms = test.t_ms.to_numpy()
    crit = (test.kind == 'criterion').to_numpy()
    onset = ~crit
    near = crit & (t_ms >= NEAR[0]) & (t_ms < NEAR[1])
    neg = crit & ~is_f

    def idx_of(gr):
        return [[col[c] for c in v] for v in gr.values()]

    s = {'S0': detector_score(norm, test, features, cls_n, cls_t)}
    tm, oof = {}, {}
    for name, kind, gr in (('S1', 'ppca', groups['all']),
                           ('S2', 'ae', groups['all']),
                           ('S2a', 'ae', groups['analog'])):
        tm[name], oof[name] = learned_terms(
            kind, z_n, ev_n, cls_n, z_t, cls_t, idx_of(gr), seeds, device)
        s[name] = tm[name].sum(1)
    at_clip = np.abs(z_t[is_f]) >= Z_CLIP - 1e-6
    clip = {g: float(at_clip[:, c].any(1).mean())
            for g, c in zip(groups['all'], idx_of(groups['all']))}

    # S3: joint logistic regression on the PCA components of all groups.
    tr_pairs = ttt.matched_pairs(train, 'dt_thi')
    s3_rows = train[(train.kind == 'criterion') & train.event.isin(
        list(tr_pairs) + list(tr_pairs.values()))]
    z3 = transform(norm, [s3_rows], features, cls_n,
                   [dt_class(s3_rows.dt_us.to_numpy(), counts)])[0]
    pcs = [PCA(n_components=min(K, len(c))).fit(z_n[:, c])
           for c in idx_of(groups['all'])]

    def comp(z):
        return np.hstack([p.transform(z[:, c]) for p, c in
                          zip(pcs, idx_of(groups['all']))])
    lr = LogisticRegression(max_iter=2000).fit(
        comp(z3), s3_rows.is_fault.to_numpy())
    s['S3'] = lr.decision_function(comp(z_t))

    r = {'split': i, 'n_fault_events': len(pairs),
         'n_unmatched_faults': int(a[a.event.isin(te_ev) & a.is_fault]
                                   .event.nunique() - len(pairs)),
         'n_normal_train_windows': len(norm), 'clipped_share': clip}
    fe, nrm = test.event.to_numpy(), s
    for name in s:
        r[f'det_{name}'] = {
            pop: float(detection(nrm[name][m & is_f], fe[m & is_f],
                                 nrm[name][neg])[0].mean())
            for pop, m in (('onset', onset), ('near', near),
                           ('100_300', crit & (t_ms >= 100) & (t_ms < 300)),
                           ('far', crit & (t_ms >= FAR)))
            if (m & is_f).any()}
        r[f'auc_{name}'] = {
            pop: auc(nrm[name][m & is_f], nrm[name][neg if pop != 'onset'
                                                    else onset & ~is_f])
            for pop, m in (('onset', onset), ('near', near),
                           ('far', crit & (t_ms >= FAR)))
            if (m & is_f).any()}
        # Deployable threshold: out-of-fold training normal 99th pct.
        if name in oof:
            thr = np.quantile(oof[name].sum(1), 1 - RATE)
            r[f'realised_fa_{name}'] = float((nrm[name][neg] > thr).mean())
    cmp = {'onset_S2_S0': ('S2', 'S0', onset),
           'near_S2_S0': ('S2', 'S0', near),
           'near_S2a_S0': ('S2a', 'S0', near),
           'near_S2_S1': ('S2', 'S1', near),
           'near_S1_S0': ('S1', 'S0', near)}
    for key, (x, y, m) in cmp.items():
        sel = m & is_f
        r[key] = boot_diff(nrm[x][sel], nrm[y][sel], fe[sel], nrm[x][neg],
                           nrm[y][neg], fe[neg], seed=i)
    for name in ('S2', 'S1'):
        r[f'near_far_{name}'] = near_far(nrm[name][crit & is_f],
                                         fe[crit & is_f], t_ms[crit & is_f],
                                         nrm[name][neg], seed=i)
    r['det_near_per_category'] = {
        str(c): float(detection(nrm['S2'][near & is_f & (cat == c)],
                                fe[near & is_f & (cat == c)],
                                nrm['S2'][neg])[0].mean())
        for cat in [test.category.to_numpy()] for c in np.unique(cat[is_f])
        if (near & is_f & (cat == c)).any()}
    r['det_near_per_dt'] = {
        str(d): float(detection(nrm['S2'][near & is_f & (dts == d)],
                                fe[near & is_f & (dts == d)],
                                nrm['S2'][neg])[0].mean())
        for dts in [test.dt_us.to_numpy()] for d in np.unique(dts[is_f])
        if (near & is_f & (dts == d)).any()}

    # Explanation: excess contributions on the primary population.
    for name in ('S1', 'S2', 'S2a'):
        gr = groups['analog' if name == 'S2a' else 'all']
        r[f'excess_{name}'] = dict(zip(gr, excess(
            tm[name], s[name], is_f, near).round(5).tolist()))
    if not full:
        return r, test.assign(**{f'score_{k}': v for k, v in s.items()})

    # Conditional threshold on S2 (EpICL on cavity and dt).
    cav = sorted(a.cavity.unique())
    y_n = np.log(np.maximum(oof['S2'].sum(1), 1e-9))
    q_without = epicl_qscore(conditions(norm, cav, False), y_n, ev_n)
    q_with = epicl_qscore(conditions(norm, cav, True), y_n, ev_n)
    with_thi = q_with < q_without
    tail, model, _ = epicl_tail(conditions(norm, cav, with_thi), y_n,
                                conditions(test, cav, with_thi),
                                np.log(np.maximum(s['S2'], 1e-9)))
    cell = cell_tail(s['S2'], test, oof['S2'].sum(1), norm)
    pit = np.histogram(1 - tail[neg], bins=10, range=(0, 1))[0]
    r['conditional'] = {
        'thi_kept': bool(with_thi), 'qscore_without_thi': q_without,
        'qscore_with_thi': q_with, 'pit_normal_test': pit.tolist(),
        'cond_minus_global': boot_diff(
            -np.log(tail[near & is_f]), s['S2'][near & is_f],
            fe[near & is_f], -np.log(tail[neg]), s['S2'][neg], fe[neg],
            seed=i),
        'cond_minus_cell': boot_diff(
            -np.log(tail[near & is_f]), -np.log(cell[near & is_f]),
            fe[near & is_f], -np.log(tail[neg]), -np.log(cell[neg]),
            fe[neg], seed=i)}
    del model

    # Random-partition null for the explanation (S1, S2).
    null = {}
    for p in range(1 if smoke else N_NULL):
        rp = random_partition(groups['all'], p)
        for name, kind in (('S1', 'ppca'), ('S2', 'ae')):
            t_e, _ = learned_terms(kind, z_n, ev_n, cls_n, z_t, cls_t,
                                   idx_of(rp), seeds, device)
            null.setdefault(name, []).append(
                excess(t_e, t_e.sum(1), is_f, near).round(5).tolist())
    r['null_excess'] = null

    # Group permutation of S3 on the primary population (AUC drop).
    rng = np.random.default_rng(i)
    sel = near | neg
    base = auc(s['S3'][sel & is_f], s['S3'][sel & ~is_f])
    zz = z_t[sel]
    perm = {}
    for g, c in zip(groups['all'], idx_of(groups['all'])):
        drops = []
        for _ in range(N_PERM):
            zp = zz.copy()
            zp[:, c] = zp[rng.permutation(len(zp))][:, c]
            v = lr.decision_function(comp(zp))
            drops.append(base - auc(v[is_f[sel]], v[~is_f[sel]]))
        perm[g] = float(np.mean(drops))
    r['s3_permutation'] = perm

    # k sensitivity of S1 and S2 (descriptive).
    for k in (1, 4):
        for name, kind in (('S1', 'ppca'), ('S2', 'ae')):
            t_e, _ = learned_terms(kind, z_n, ev_n, cls_n, z_t, cls_t,
                                   idx_of(groups['all']), seeds, device, k)
            r[f'det_near_{name}_k{k}'] = float(detection(
                t_e.sum(1)[near & is_f], fe[near & is_f],
                t_e.sum(1)[neg])[0].mean())
    return r, test.assign(**{f'score_{k}': v for k, v in s.items()},
                          tail_S2=tail)


def auc(pos, neg):
    """Mann-Whitney AUC."""
    if not len(pos) or not len(neg):
        return None
    allv = np.r_[pos, neg]
    rk = pd.Series(allv).rank().to_numpy()
    return float((rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg)))


def lower(rows, key):
    """Median over splits of the bootstrap lower bound, and the split
    count with a lower bound above 0."""
    lo = [r[key]['ci95'][0] for r in rows if r.get(key)
          and r[key]['ci95'][0] is not None]
    return {'median_lower': float(np.median(lo)) if lo else None,
            'n_positive': int(sum(v > 0 for v in lo)),
            'median_diff': float(np.median([r[key]['diff'] for r in rows
                                            if r.get(key)
                                            and r[key]['diff'] is not None]))
            if lo else None}


def stability(excesses):
    """Median Spearman between pairs of excess vectors."""
    v = [np.asarray(list(e.values()) if isinstance(e, dict) else e)
         for e in excesses]
    rho = [stats.spearmanr(v[i], v[j])[0] for i in range(len(v))
           for j in range(i + 1, len(v))]
    return float(np.nanmedian(rho)) if rho else None


def gates(rows, groups):
    """The decision rule of the design, in gatekeeping order."""
    g = {'positive_control': lower(rows, 'onset_S2_S0'),
         'primary_S2': lower(rows, 'near_S2_S0'),
         'primary_S2a': lower(rows, 'near_S2a_S0'),
         'near_far_S2': lower(rows, 'near_far_S2'),
         'ae_adds': lower(rows, 'near_S2_S1')}
    if rows[0].get('conditional'):
        g['conditional_global'] = lower(
            [r['conditional'] for r in rows], 'cond_minus_global')
        g['conditional_cell'] = lower(
            [r['conditional'] for r in rows], 'cond_minus_cell')
    passed = {k: (v['median_lower'] or -1) > 0 for k, v in g.items()}
    score = 'S2' if passed['ae_adds'] else 'S1'
    stab = stability([r[f'excess_{score}'] for r in rows])
    null = []
    if rows[0].get('null_excess'):
        for p in range(len(rows[0]['null_excess'][score])):
            null.append(stability([r['null_excess'][score][p]
                                   for r in rows]))
    mean_ex = pd.DataFrame([r[f'excess_{score}'] for r in rows]).mean()
    top = mean_ex.sort_values(ascending=False).index[:3].tolist()
    analog = set(groups['analog'])
    expl = {'score': score, 'stability': stab, 'null_stability': null,
            'beats_null': (sum(stab > n for n in null) >= 4) if null
            else None,
            'top3': top, 'top3_analog': all(t in analog for t in top),
            'mean_excess': mean_ex.round(5).to_dict()}
    order = ['positive_control', 'primary_S2', 'primary_S2a',
             'near_far_S2']
    reading = 'positive control failed: no better than a threshold'
    if passed['positive_control']:
        reading = 'primary not met: no detection 34-100 ms beyond S0'
        if passed['primary_S2'] and passed['primary_S2a']:
            reading = ('detection 34-100 ms beyond S0, not local in time'
                       if not passed['near_far_S2'] else
                       'detection 34-100 ms beyond S0, local in time')
    return {'gates': g, 'passed': passed, 'order': order,
            'reading': reading, 'explanation': expl}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device != 'cuda' and not args.smoke:
        sys.exit('no CUDA device')
    global EPOCHS
    if args.smoke:
        EPOCHS = 20
    seeds = SEEDS[:1] if args.smoke else SEEDS
    n_splits = 2 if args.smoke else N_SPLITS
    df = pd.read_parquet(ttt.STORE / TABLE)
    if args.smoke:
        df = df[df.event % SMOKE_EVERY == 0]
    want = yaml.safe_load((ttt.MANIFESTS / WINDOWS).read_text())['meta']
    features = want['feature_columns']
    groups = {'all': groups_of(features),
              'analog': groups_of(features, analog_only=True)}
    if len(groups['all']) != 21:
        sys.exit(f'{len(groups["all"])} signal groups, 21 expected')
    OUT.mkdir(parents=True, exist_ok=True)
    configs = (('event', 'filtered', True), ('event', 'unfiltered', False),
               ('cavity', 'filtered', False))
    summary, timing = {}, {}
    for split_by, arm, full in configs:
        a = df[df.arm == arm]
        ev = a.groupby('event')[['cavity']].first()
        gss = GroupShuffleSplit(n_splits=n_splits, test_size=TEST_SIZE,
                                random_state=0)
        key = ev.index if split_by == 'event' else ev.cavity
        rows, tabs = [], []
        t0 = time.time()
        for i, (tr, te) in enumerate(gss.split(ev, groups=key)):
            r, tab = run_split(a, features, groups, i, ev.index[tr],
                               ev.index[te], full, device, seeds,
                               args.smoke)
            rows.append(r)
            tabs.append(tab.drop(columns=features).assign(split=i))
            print(f'{split_by} {arm} split {i}: det near S0 '
                  f"{r['det_S0'].get('near', float('nan')):.3f} S1 "
                  f"{r['det_S1'].get('near', float('nan')):.3f} S2 "
                  f"{r['det_S2'].get('near', float('nan')):.3f}, onset S0 "
                  f"{r['det_S0'].get('onset', float('nan')):.3f} S2 "
                  f"{r['det_S2'].get('onset', float('nan')):.3f}, "
                  f'{time.time() - t0:.0f} s', flush=True)
        name = f'{split_by}_{arm}'
        timing[name] = time.time() - t0
        tag = 'smoke' if args.smoke else 'all'
        pd.concat(tabs).to_parquet(OUT / f'rows_{name}_{tag}.parquet')
        summary[name] = {'rows': rows, **gates(rows, groups)}
    packages = {p: version(p) for p in ('epicl', 'torch', 'scikit-learn',
                                        'numpy')}
    main_ = summary['event_filtered']
    print(packages, yaml.safe_dump({k: {kk: v[kk] for kk in
                                        ('passed', 'reading')}
                                    for k, v in summary.items()}),
          sep='\n')
    if args.smoke:
        return
    metrics = {}
    for k, v in main_['gates'].items():
        metrics[f'{k}_median_lower'] = {
            'value': v['median_lower'], 'fmt': '.4f',
            'label': f'{k}: median over splits of the bootstrap lower '
                     'bound'}
        metrics[f'{k}_median_diff'] = {
            'value': v['median_diff'], 'fmt': '.4f',
            'label': f'{k}: median over splits of the difference'}
    for name in ('S0', 'S1', 'S2', 'S2a', 'S3'):
        for pop in ('onset', 'near', 'far'):
            vals = [r[f'det_{name}'].get(pop) for r in main_['rows']]
            vals = [v for v in vals if v is not None]
            metrics[f'det_{name}_{pop}'] = {
                'value': float(np.mean(vals)) if vals else None,
                'fmt': '.3f',
                'label': f'{name} detection at 1 % false alarm, {pop}, '
                         'mean over splits'}
    metrics['reading'] = {'value': main_['reading'], 'fmt': None,
                          'label': 'Pre-registered reading, filtered arm'}
    save_manifest(
        phase='L_D2_precursor_score', metrics=metrics,
        pipeline_run={'dataset_version': 'V8',
                      'dataset_path': str(ttt.STORE / TABLE),
                      'script': f'pipeline/00_scripts/{Path(__file__).name}'},
        meta={'method': __doc__.strip(), 'summary': summary,
              'packages': packages, 'device': device,
              'timing_s': timing, 'groups': {k: list(v) for k, v in
                                             groups.items()}})


if __name__ == '__main__':
    main()
