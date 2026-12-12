#!/usr/bin/env python3
"""Excursion onset of every event, stage 1a of L-D1d, and gate 0.

Design: anomalies_llrf_local/LLRF_SP2_design_L_D1d_excursion_onset_20261209.md
(approved 2026-12-09).

Blocks of one window (34 ms), stepped by a quarter window, counted back
from the current onset (the earlier of the trigger and the AMPT onset)
to the end of the fixed reference (the 100 ms after high-pass
settling). Per block and analog channel: level, |mean - reference mean|
of the unfiltered signal, and spread, std of the high-pass filtered
signal (filter from the steady state of the first sample), each over
its reference std floored at the 5th percentile of normal events of
the same dt class. Thresholds: one upper quantile q of each part over
the normal blocks of a dt class, q set so that a share alpha of normal
search ranges, cut to lengths drawn from the fault search lengths of
the class, hold one block above threshold. Excursion onset: end of the
first block of the last run of blocks above threshold (gaps of at most
one block) that reaches the current onset; moved if at least one
window before it.

--chunk i --n-chunks n writes the block statistics of part i;
--calibrate joins them, writes the onsets per alpha and the manifest
L_D1d_onsets with gate 0.
"""
import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
win = importlib.import_module('extract_time_to_trip_windows')
probe = win.probe
from utilities.reporting.manifest import save_manifest  # noqa: E402

ANALOG = ('A Uamp', 'A Ucr', 'DPCI', 'I modulateur', 'IQ', 'MODP',
          'PhaseCav', 'PhaseUci', 'Q modulateur', 'Ucav', 'Uci',
          'courant pickup', 'vide')
PARTS = ('level', 'spread')
FLOOR_Q = 0.05
ALPHAS = (0.01, 0.05, 0.10, 0.20)
ALPHA = 0.05
MIN_DT_CLASS = 100
MAX_GAP = 1
MIN_POSITIVE_CONTROL = 0.5
MIN_MOVED = 300
OUT = Path(probe.LLRF_STORE) / f'd1d_excursion_{probe.VERSION_SUFFIX}'
COLS = [f'{p}|{c}' for p in PARTS for c in ANALOG]


def event_blocks(event, path, is_fault, category, n_settle):
    """Block statistics and reference stds of one event; None and the
    reason if the event is excluded."""
    signals, metadata, zero_idx, dt_us = probe.get_signals_and_zero_idx(
        path)
    analog = sorted(c for c in signals if not c.endswith(' binary'))
    if analog != sorted(ANALOG):
        sys.exit(f'event {event}: analog channels {analog}')
    onset, _, _ = win.current_onset(signals, metadata, zero_idx)
    w = probe.scale_samples(3000, dt_us)
    step = w // 4
    ref = (n_settle, n_settle + round(win.REFERENCE_MS * 1000 / dt_us))
    n_blocks = (onset - w - ref[1]) // step + 1
    if n_blocks < 1:
        return None, 'buffer shorter than settling, reference and window'
    starts = onset - w - step * np.arange(n_blocks)
    raw = probe.preprocess_signals(signals, metadata, onset, dt_us,
                                   norm_window=ref, highpass=None)
    filt = probe.preprocess_signals(signals, metadata, onset, dt_us,
                                    norm_window=ref, highpass='steady')
    block = {'event': np.full(n_blocks, event), 'k': np.arange(n_blocks)}
    head = {'event': event, 'is_fault': is_fault, 'category': category,
            'dt_us': dt_us, 'onset': onset, 'zero_idx': zero_idx,
            'ref_end': ref[1], 'w': w, 'step': step, 'n_blocks': n_blocks}
    for c in ANALOG:
        for part, x in (('level', raw), ('spread', filt)):
            x = x['signals_unscaled'][c][:onset]
            r = x[ref[0]:ref[1]]
            head[f'ref_std|{part}|{c}'] = float(np.std(r))
            x = x - np.mean(r)
            s1 = np.r_[0.0, np.cumsum(x)]
            mean = (s1[starts + w] - s1[starts]) / w
            if part == 'level':
                block[f'level|{c}'] = np.abs(mean).astype(np.float32)
            else:
                s2 = np.r_[0.0, np.cumsum(x * x)]
                var = (s2[starts + w] - s2[starts]) / w - mean ** 2
                block[f'spread|{c}'] = np.sqrt(np.clip(var, 0, None)) \
                    .astype(np.float32)
    return (head, pd.DataFrame(block)), None


def extract(chunk, n_chunks, smoke):
    """Block statistics of one chunk of events, as Parquet parts."""
    ev = win.events()
    if smoke:
        ev = [e for e in ev if e[2]][:10] + [e for e in ev if not e[2]][:10]
    ev = ev[chunk::n_chunks]
    n_settle = win.settle_samples()
    heads, blocks, excluded = [], [], []
    for event, path, is_fault, category, _ in ev:
        try:
            got, reason = event_blocks(event, path, is_fault, category,
                                       n_settle)
        # An unreadable raw file is counted, not fatal.
        except Exception as err:  # noqa: BLE001
            got, reason = None, f'read failed: {err}'
        if got is None:
            excluded.append({'event': event, 'is_fault': is_fault,
                             'category': category, 'reason': reason})
            continue
        heads.append(got[0])
        blocks.append(got[1])
    OUT.mkdir(parents=True, exist_ok=True)
    tag = 'smoke' if smoke else f'{chunk:03d}'
    pd.DataFrame(heads).to_parquet(OUT / f'events_{tag}.parquet')
    pd.concat(blocks, ignore_index=True).to_parquet(
        OUT / f'blocks_{tag}.parquet')
    pd.DataFrame(excluded, columns=['event', 'is_fault', 'category',
                                    'reason']) \
        .to_parquet(OUT / f'excluded_{tag}.parquet')
    print(f'{len(ev)} events, {len(heads)} kept, {len(excluded)} excluded',
          flush=True)


def dt_classes(ev):
    """dt class per event: the dt, or -1 for classes under MIN_DT_CLASS
    normal events, pooled."""
    n = ev[~ev.is_fault].dt_us.value_counts()
    small = set(n[n < MIN_DT_CLASS].index) | (set(ev.dt_us) - set(n.index))
    return np.where(ev.dt_us.isin(small), -1.0, ev.dt_us)


def scaled(ev, blocks):
    """Block parts over the floored reference stds; floors per channel,
    part and dt class from the normal events; count of event channels
    at the floor."""
    floors, at_floor = {}, {}
    scale = pd.DataFrame(index=ev.index)
    for col in COLS:
        std = ev[f'ref_std|{col}']
        fl = std[~ev.is_fault].groupby(ev.cls[~ev.is_fault]) \
            .quantile(FLOOR_Q)
        floors[col] = {float(k): float(v) for k, v in fl.items()}
        f = ev.cls.map(fl).to_numpy()
        if np.isnan(f).any():
            sys.exit(f'{col}: a dt class without normal events')
        scale[col] = np.maximum(std, f)
        at_floor[col] = int((std < f).sum())
    s = blocks[COLS].to_numpy(float) / scale.loc[blocks.event, COLS] \
        .to_numpy()
    return s, floors, at_floor


def matched_mask(ev, blocks, seed_of):
    """Blocks of the normal search ranges cut to lengths drawn from the
    fault search lengths of the same dt class (all faults if none)."""
    keep = np.zeros(len(blocks), bool)
    k = blocks.k.to_numpy()
    owner = blocks.event.to_numpy()
    fault_len = ev[ev.is_fault].groupby('cls').n_blocks.apply(np.array)
    all_len = ev[ev.is_fault].n_blocks.to_numpy()
    cut = {}
    for e, r in ev[~ev.is_fault].iterrows():
        pool = fault_len.get(r.cls, all_len)
        cut[e] = np.random.default_rng(seed_of(e)).choice(pool)
    lim = pd.Series(cut)
    normal = np.isin(owner, lim.index)
    keep[normal] = k[normal] < lim.loc[owner[normal]].to_numpy()
    return keep


def quantile_sorted(srt, q):
    """Per column, the q quantile (nearest rank) of sorted rows."""
    return srt[round(q * (len(srt) - 1))]


def peak(s, cls_block, thr):
    """S per block: largest column over its threshold."""
    t = np.stack([thr[c] for c in cls_block])
    return (s / t).max(axis=1), (s / t).argmax(axis=1)


def calibrate_q(s, cls_block, normal, matched, owner, alpha):
    """Per dt class, the quantile q giving an event-level rate alpha on
    the matched normal ranges (bisection on q), its thresholds and the
    rate reached."""
    q_out, thr_out, rate_out = {}, {}, {}
    for c in np.unique(cls_block):
        sel_c = cls_block == c
        srt = np.sort(s[normal & sel_c], axis=0)
        m = matched & sel_c
        lo, hi = 0.5, 1.0
        for _ in range(40):
            q = (lo + hi) / 2
            above = (s[m] / quantile_sorted(srt, q)).max(axis=1) > 1
            rate = pd.Series(above).groupby(owner[m]).any().mean()
            lo, hi = (q, hi) if rate > alpha else (lo, q)
        q_out[c], thr_out[c] = hi, quantile_sorted(srt, hi)
        above = (s[m] / thr_out[c]).max(axis=1) > 1
        rate_out[c] = float(pd.Series(above).groupby(owner[m]).any().mean())
    return q_out, thr_out, rate_out


def onsets(ev, blocks, S, arg):
    """Excursion onset, shift and moved flag per event from S."""
    rows = []
    for e, g in blocks.assign(S=S, arg=arg).groupby('event', sort=False):
        r = ev.loc[e]
        above = g.sort_values('k').S.to_numpy() > 1
        kmax, gap = None, 0
        for k, a in enumerate(above):
            if a:
                kmax, gap = k, 0
            else:
                gap += 1
                if gap > MAX_GAP:
                    break
        shift = 0 if kmax is None else kmax * r.step
        moved = shift >= r.w
        new = r.onset - shift if moved else r.onset
        lead = g.set_index('k').arg.get(kmax) if kmax is not None else -1
        rows.append({'event': e, 'control': bool(above[0]),
                     'shift_ms': shift * r.dt_us / 1000, 'moved': moved,
                     'new_onset': int(new),
                     'room': bool(new - r.ref_end >= 2 * r.w),
                     'channel': COLS[lead] if lead >= 0 else ''})
    return pd.DataFrame(rows).set_index('event')


def calibrate(smoke):
    """Join the parts, set floors and thresholds, write the onsets per
    alpha and the manifest with gate 0."""
    pat = 'smoke' if smoke else '[0-9]*'
    tag = 'smoke' if smoke else 'all'
    ev = pd.concat([pd.read_parquet(p) for p in
                    sorted(OUT.glob(f'events_{pat}.parquet'))]) \
        .set_index('event')
    blocks = pd.concat([pd.read_parquet(p) for p in
                        sorted(OUT.glob(f'blocks_{pat}.parquet'))],
                       ignore_index=True)
    ex = pd.concat([pd.read_parquet(p) for p in
                    sorted(OUT.glob(f'excluded_{pat}.parquet'))])
    ev['cls'] = dt_classes(ev)
    s, floors, at_floor = scaled(ev, blocks)
    owner = blocks.event.to_numpy()
    cls_block = ev.cls.loc[owner].to_numpy()
    normal = ~ev.is_fault.loc[owner].to_numpy()
    matched = matched_mask(ev, blocks, int) & normal
    per_alpha, out = {}, []
    for alpha in ALPHAS:
        q, thr, rate = calibrate_q(s, cls_block, normal, matched, owner,
                                   alpha)
        S, arg = peak(s, cls_block, thr)
        o = onsets(ev, blocks, S, arg).join(
            ev[['is_fault', 'category', 'dt_us', 'cls']])
        o['alpha'] = alpha
        out.append(o.reset_index())
        f, n = o[o.is_fault], o[~o.is_fault]
        per_alpha[alpha] = {
            'q': {float(c): float(v) for c, v in q.items()},
            'rate_reached': {float(c): round(v, 4) for c, v in rate.items()},
            'positive_control': float(f.control.mean()),
            'positive_control_per_dt': f.groupby('dt_us').control.mean()
            .round(4).to_dict(),
            'moved_fault': float(f.moved.mean()),
            'moved_normal': float(n.moved.mean()),
            'moved_fault_with_room': int((f.moved & f.room).sum()),
            'moved_per_category': o.groupby('category').moved.mean()
            .round(4).to_dict(),
            'shift_ms_quantiles_moved_fault': {
                str(p): float(v) for p, v in
                f[f.moved].shift_ms.quantile([0.05, 0.5, 0.95]).items()}
            if f.moved.any() else {},
            'excluded_no_room': {
                'fault': int((f.moved & ~f.room).sum()),
                'normal': int((n.moved & ~n.room).sum())},
            'channel_setting_onset': o[o.moved].channel.value_counts()
            .head(8).to_dict(),
        }
        if alpha == ALPHA:
            pd.DataFrame({'cls': list(thr)}).assign(
                **{col: [thr[c][i] for c in thr]
                   for i, col in enumerate(COLS)}) \
                .to_parquet(OUT / f'thresholds_{tag}.parquet')
    pd.concat(out, ignore_index=True).to_parquet(OUT / f'onsets_{tag}.parquet')
    main = per_alpha[ALPHA]
    gate = {'positive_control': main['positive_control']
            >= MIN_POSITIVE_CONTROL,
            'power': main['moved_fault_with_room'] >= MIN_MOVED}
    ref_std = ev.groupby('is_fault')[[f'ref_std|{c}' for c in COLS]] \
        .median()
    metrics = {
        'positive_control': {
            'value': main['positive_control'], 'fmt': '.3f',
            'label': 'Fault events whose block ending at the current onset '
                     'is above threshold (alpha 5 %)'},
        'moved_fault_with_room': {
            'value': main['moved_fault_with_room'], 'fmt': 'd',
            'label': 'Fault events moved by at least one window, with room '
                     'for a criterion window (alpha 5 %)'},
        'moved_fault': {'value': main['moved_fault'], 'fmt': '.3f',
                        'label': 'Share of fault events moved (alpha 5 %)'},
        'moved_normal': {'value': main['moved_normal'], 'fmt': '.3f',
                         'label': 'Share of normal events moved '
                                  '(alpha 5 %)'},
        'gate0_passed': {'value': all(gate.values()), 'fmt': None,
                         'label': 'Gate 0 passed'},
        'n_events': {'value': len(ev), 'fmt': 'd',
                     'label': 'Events with block statistics'},
        'n_excluded': {'value': len(ex), 'fmt': 'd',
                       'label': 'Events excluded before the blocks'},
    }
    meta = {
        'method': __doc__.strip(),
        'gate0': gate,
        'gate0_bars': {'positive_control': MIN_POSITIVE_CONTROL,
                       'moved_fault_with_room': MIN_MOVED},
        'per_alpha': {str(a): v for a, v in per_alpha.items()},
        'floors': floors,
        'event_channels_at_floor': at_floor,
        'ref_std_median': {('fault' if k else 'normal'):
                           v.round(6).to_dict()
                           for k, v in ref_std.iterrows()},
        'excluded_per_reason': ex.groupby(['category', 'reason']).size()
        .rename('n').reset_index().to_dict('records'),
        'n_blocks': len(blocks),
        'output': str(OUT / f'onsets_{tag}.parquet'),
    }
    print(metrics, gate, sep='\n')
    if smoke:
        return
    save_manifest(
        phase='L_D1d_onsets', metrics=metrics,
        pipeline_run={'dataset_version': probe.VERSION_SUFFIX.upper(),
                      'dataset_path': str(probe.COOKED_DIR),
                      'script': f'pipeline/00_scripts/{Path(__file__).name}'},
        meta=meta)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--chunk', type=int, default=0)
    ap.add_argument('--n-chunks', type=int, default=1)
    ap.add_argument('--calibrate', action='store_true')
    ap.add_argument('--smoke', action='store_true',
                    help='10 fault and 10 normal events, no manifest')
    args = ap.parse_args()
    if args.calibrate:
        calibrate(args.smoke)
    else:
        extract(args.chunk, args.n_chunks, args.smoke)


if __name__ == '__main__':
    main()
