"""Shared input, run configuration, checkpoint and ranking utilities."""
import argparse
import hashlib
import json
import pickle
import random
from pathlib import Path

import numpy as np
import torch

from .coral import Parameters, Policy
from .model import Backbone

ROOT = Path(__file__).resolve().parents[2]


def options():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['ML1m', 'Steam', 'Amazon'], default='ML1m')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'datasets')
    parser.add_argument('--runs', type=Path, default=ROOT / 'runs')
    parser.add_argument('--backbone', choices=['SASRec', 'BERT4Rec'], default='SASRec')
    parser.add_argument('--seed', type=int, default=2020)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--hiddenSize', type=int, default=100)
    parser.add_argument('--max_len', type=int, default=200)
    parser.add_argument('--n_layers', type=int, default=2)
    parser.add_argument('--n_heads', type=int, default=2)
    parser.add_argument('--dropout_local', type=float, default=0.2)
    parser.add_argument('--mask_prob', type=float, default=0.2)
    parser.add_argument('--lambda_max', type=float, default=0.7)
    parser.add_argument('--kappa', type=float, default=2.)
    parser.add_argument('--delta_conf', type=float, default=0.1)
    parser.add_argument('--rho', '--gamma', type=float, default=2.)
    parser.add_argument('--tau', type=float, default=2.)
    return parser


def policy(args):
    return Policy(args.lambda_max, args.kappa, args.delta_conf, args.rho)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str, allow_nan=False) + '\n')


def load_pickle(path):
    with path.open('rb') as stream:
        return pickle.load(stream)


class Data:
    def __init__(self, args):
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        self.args = args
        self.path = args.data_root / args.dataset / 'processed_data'
        self.run = args.runs / args.dataset / args.backbone / str(args.seed)
        self.run.mkdir(parents=True, exist_ok=True)
        catalog = load_pickle(self.path / 'id_map.pickle')
        if 'category' not in catalog:
            raise ValueError("Legacy data. Regenerate using this release's preprocessing scripts.")
        self.category = np.asarray(catalog['category'], dtype=np.int64)
        self.names = list(sorted(catalog['cat2id'], key=catalog['cat2id'].get))
        self.titles = catalog['title']
        self.items = len(self.category) - 1
        self.categories = len(self.names)
        self.groups = [np.flatnonzero(self.category == c) for c in range(self.categories)]
        self.train = load_pickle(self.path / 'train.txt')
        self.user_ids = [int(u[0]) for u in self.train[1]]
        self.index = {u: i for i, u in enumerate(self.user_ids)}
        if len(self.index) != len(self.user_ids):
            raise ValueError("Duplicate training users")
        digest = hashlib.sha256()
        for name in ('id_map.pickle', 'train.txt', 'valid.txt'):
            with (self.path / name).open('rb') as stream:
                for chunk in iter(lambda: stream.read(1048576), b''):
                    digest.update(chunk)
        self.signature = dict(data=digest.hexdigest(), version=2, **{
            field: getattr(args, field) for field in ('dataset','backbone','seed','hiddenSize',
            'max_len','n_layers','n_heads','dropout_local','mask_prob','tau')})

    def split(self, name):
        data = load_pickle(self.path / f'{name}.txt')
        if name == 'test':
            validation = self.split('valid')
            previous = {u[0]: y for u, y in zip(validation[1], validation[3])}
        for seq, uid, cats, target, rates in zip(data[0], data[1], data[2], data[3], data[5]):
            idx = self.index[uid[0]]
            prefix = self.train[0][idx]
            if name == 'test':
                prefix = prefix + [previous[uid[0]]]
            if (seq != prefix or len(cats) != len(seq) or len(rates) != len(seq)
                    or not 1 <= target <= self.items):
                raise ValueError(f'Invalid {name} prefix or target for user {uid[0]}')
        if sorted(u[0] for u in data[1]) != sorted(self.user_ids):
            raise ValueError(f'{name} must contain exactly one row per training user')
        return data

    def history(self, data, row):
        return [(int(c), r >= self.args.tau) for c, r in zip(data[2][row], data[5][row])]

    def batches(self, rows):
        for start in range(0, len(rows), self.args.batch_size):
            yield rows[start:start + self.args.batch_size]

    def load_model(self):
        state = torch.load(self.run / 'model.pt', map_location='cpu', weights_only=True)
        if state['signature'] != self.signature:
            raise ValueError("Checkpoint mismatch. Train again with these data and options.")
        model = Backbone(self.args, self.items)
        model.load_state_dict(state['weights'])
        return model.to(self.args.device).eval()

    def load_fits(self):
        with np.load(self.run / 'hawkes.npz', allow_pickle=False) as saved:
            if (json.loads(str(saved['signature'])) != self.signature or
                    saved['uids'].tolist() != self.user_ids):
                raise ValueError("Hawkes checkpoint does not match this data or user order")
            arrays = [saved[key] for key in ('mu', 'alpha', 'beta')]
        return [Parameters(*row) for row in zip(*arrays)]


def best_by_category(scores, groups, k):
    """Keep only each category's best k. No global top-k truncation before CORAL."""
    pools = []
    for group in groups:
        values = scores[group]
        ix = np.argpartition(-values, min(k, len(group)) - 1)[:k]
        pools.append(group[ix[np.argsort(-values[ix], kind='stable')]])
    return pools


def rank(agent, pools, scores, k):
    # Extend Algorithm 1 to a slate by ordering categories, then items.
    # Equal category scores are resolved by their best backbone score.
    order = np.lexsort(([-scores[p[0]] for p in pools], -agent.scores()))
    result = []
    for c in order:
        result.extend(pools[c][:k - len(result)].tolist())
        if len(result) == k:
            break
    return result
