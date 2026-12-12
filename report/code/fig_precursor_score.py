#!/usr/bin/env python3
"""Departure score against a threshold detector (fig:precursor_score).

Real data: analysis/results_manifest/L_D2_precursor_score.yaml, `meta`
block of CRIANN job 3458053 (filtered arm, event split, 10 splits). No
rerun. Panels: S2 minus S0 detection per split with the 95 % event
bootstrap, at the onset (gate 1) and 34-100 ms before it; detection per
stratum, mean over splits; S1 contribution excess per signal group.
"""
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from plot_style import (  # noqa: E402 (path set above)
    CATEGORICAL_ORDER,
    FULL_WIDTH,
    MARKERS,
    OKABE_ITO,
    apply_style,
    savefig_pdf,
)

REPO = Path(__file__).resolve().parents[2]
MANIFEST = (REPO / 'analysis' / 'results_manifest'
            / 'L_D2_precursor_score.yaml')
OUT = REPO / 'report' / 'figures' / 'precursor_score.pdf'
STRATA = (('onset', 'onset'), ('near', '34-100'), ('100_300', '100-300'),
          ('far', '>300'))
SCORES = ('S0', 'S1', 'S2', 'S3')


def main():
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    apply_style()
    meta = yaml.safe_load(MANIFEST.read_text())['meta']
    s = meta['summary']['event_filtered']
    rows = s['rows']
    fig, ax = plt.subplots(1, 3, figsize=(FULL_WIDTH, 2.4),
                           gridspec_kw={'width_ratios': [1.1, 1, 1]})

    for k, (key, label) in enumerate((('onset_S2_S0', 'onset (gate 1)'),
                                      ('near_S2_S0', '34-100 ms'))):
        d = np.array([r[key]['diff'] for r in rows])
        lo = np.array([r[key]['ci95'][0] for r in rows])
        hi = np.array([r[key]['ci95'][1] for r in rows])
        x = np.arange(len(rows)) + 0.2 * (k - 0.5)
        ax[0].errorbar(x, d, yerr=[d - lo, hi - d], fmt=MARKERS[k], ms=3,
                       capsize=1.5, color=CATEGORICAL_ORDER[k], label=label)
    ax[0].axhline(0, color='0.6', lw=0.6)
    ax[0].set_xticks(range(len(rows)))
    ax[0].set_xlabel('split')
    ax[0].set_ylabel('S2 $-$ S0 detection')
    ax[0].set_ylim(top=0.21)
    ax[0].legend(frameon=False, ncol=2, loc='upper center')
    ax[0].set_title('(a)', loc='left')

    for k, sc in enumerate(SCORES):
        v = [np.mean([r[f'det_{sc}'][st] for r in rows]) for st, _ in STRATA]
        ax[1].bar(np.arange(len(STRATA)) + 0.2 * (k - 1.5), v, 0.2,
                  color=CATEGORICAL_ORDER[k], label=sc)
    ax[1].set_xticks(range(len(STRATA)), [n for _, n in STRATA])
    ax[1].set_xlabel('ms before onset')
    ax[1].set_ylabel('fault windows flagged')
    ax[1].legend(frameon=False, ncol=2)
    ax[1].set_title('(b)', loc='left')

    ex = s['explanation']['mean_excess']
    order = sorted(ex, key=lambda g: -ex[g])
    analog = set(meta['groups']['analog'])
    ax[2].barh(range(len(order)), [ex[g] for g in order],
               color=[OKABE_ITO['blue'] if g in analog
                      else OKABE_ITO['orange'] for g in order])
    ax[2].set_yticks(range(len(order)), order, fontsize=5)
    ax[2].invert_yaxis()
    ax[2].axvline(0, color='0.6', lw=0.6)
    ax[2].set_xlabel('S1 excess, fault $-$ normal')
    ax[2].legend(handles=[Patch(color=OKABE_ITO['blue'], label='analog'),
                          Patch(color=OKABE_ITO['orange'], label='other')],
                 frameon=False, loc='center right')
    ax[2].set_title('(c)', loc='left')

    fig.tight_layout()
    savefig_pdf(fig, OUT)


if __name__ == '__main__':
    main()
