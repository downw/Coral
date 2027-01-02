"""Five paired seeds, two-sided comparisons with Naive only."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path, help='runs/DATASET/BACKBONE')
    parser.add_argument('--seeds', nargs=5, type=int, default=list(range(2020, 2025)))
    args = parser.parse_args()
    if len(set(args.seeds)) != 5:
        parser.error('Supply five distinct seeds')
    records = []
    signature = None
    for seed in args.seeds:
        result = json.loads((args.directory / str(seed) / 'offline.json').read_text())
        key = result['signature'].copy()
        if key.pop('seed') != seed or (signature is not None and signature != key):
            raise ValueError('Mixed seeds, datasets or model settings')
        signature = key
        records.append(result['results'])

    rows = []
    for cohort in ('overall', 'top20', 'top10'):
        for metric in ('Recall@10', 'MRR@10', 'EC', 'PS', 'PS_if_accepted'):
            base, coral = [np.array([r[cohort][method][metric] for r in records])
                           for method in ('Naive', 'CORAL')]
            p = None
            if np.std(coral - base) > 0:
                p = float(ttest_rel(coral, base, alternative='two-sided').pvalue)
            rows.append(dict(cohort=cohort, metric=metric, Naive=float(base.mean()),
                             CORAL=float(coral.mean()), p_paired_vs_naive=p))
    output = dict(seeds=args.seeds, signature=signature, comparisons=rows)
    (args.directory / 'summary.json').write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
