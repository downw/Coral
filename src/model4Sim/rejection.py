"""Fit Eq. (14) to the pre-decision intensity of the exposed Naive item."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path, help='Simulation output directory')
    root = parser.parse_args().directory
    with (root / 'events.jsonl').open() as stream:
        rows = [r for r in map(json.loads, stream) if r['method'] == 'Naive']
    if not rows or any(len(r['slate']) != 1 for r in rows):
        raise ValueError('Eq. (14) requires single-action Naive trajectories')
    y = np.array([1 - r['reward'] for r in rows])
    x = np.array([[1., r['intensity']] for r in rows])
    if len(np.unique(y)) < 2 or np.linalg.matrix_rank(x) < 2:
        raise ValueError('Logistic model needs varying responses and intensities')

    def nll(beta):
        z = x @ beta
        return np.sum(np.logaddexp(0., z) - y * z), x.T @ (expit(z) - y)

    result = minimize(nll, np.zeros(2), jac=True, method='BFGS')
    if not result.success:
        raise RuntimeError(result.message)
    prob = expit(x @ result.x)
    info = x.T @ (x * (prob * (1 - prob))[:, None])
    se = np.sqrt(np.diag(np.linalg.inv(info)))
    output = dict(n=len(y), coefficients=result.x.tolist(), model_based_se=se.tolist(),
                  p_two_sided=(2 * norm.sf(np.abs(result.x / se))).tolist())
    (root / 'rejection.json').write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
