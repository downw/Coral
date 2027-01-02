"""Train the backbone and evaluate both policies on chronological holdouts."""
import itertools
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.static_offline.coral import CoralAgent, Policy, fit_batch
from src.static_offline.model import Backbone
from src.static_offline.utils import Data, best_by_category, options, policy, rank, write_json


def validation_recall(model, data, valid):
    hits = 0
    for rows in data.batches(range(len(valid[0]))):
        scores = model.predict([valid[0][i] for i in rows])
        top = scores.topk(min(10, data.items), dim=1).indices.cpu().tolist()
        hits += sum(valid[3][i] in rec for i, rec in zip(rows, top))
    return hits / len(valid[0])


def train(data, valid):
    args = data.args
    model = Backbone(args, data.items).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.l2)
    best, stale = -1., 0
    for epoch in range(args.epoch):
        model.train()
        for rows in tqdm(data.batches(np.random.permutation(len(data.user_ids))),
                         desc=f'Epoch {epoch + 1}'):
            optimizer.zero_grad(set_to_none=True)
            model.train_batch([data.train[0][i] for i in rows])
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
        recall = validation_recall(model, data, valid)
        print(f'Validation Recall@10 {recall:.6f}')
        if recall > best:
            best, stale = recall, 0
            torch.save(dict(signature=data.signature, weights=model.state_dict(),
                            epoch=epoch + 1, validation_recall=recall), data.run / 'model.pt')
        else:
            stale += 1
            if stale >= args.patience:
                break


def fit_training_histories(data):
    args = data.args
    # Similar lengths avoid unnecessary padding. Store back in training ID order.
    order = sorted(range(len(data.user_ids)), key=lambda i: len(data.train[0][i]))
    fitted = [None] * len(order)
    for rows in tqdm(data.batches(order), desc='Fitting Hawkes'):
        histories = [data.history(data.train, i) for i in rows]
        batch = fit_batch(histories, data.categories, args.hawkes_epochs, args.device)
        for idx, params in zip(rows, batch):
            fitted[idx] = params
    np.savez(data.run / 'hawkes.npz', signature=json.dumps(data.signature),
             uids=data.user_ids, **{key: np.stack([getattr(p, key) for p in fitted])
                                    for key in ('mu', 'alpha', 'beta')})
    return fitted


def metrics(records, method, data):
    """One row per user. Include categories with no exposures in Eq. (15)."""
    rec = np.asarray([r[method] for r in records])
    labels = np.asarray([r['target'] for r in records])
    hits = rec == labels[:, None]
    counts = np.bincount(data.category[rec].ravel(), minlength=data.categories)
    ec = np.abs(counts[:, None] - counts[None, :]).sum() / (2 * len(counts) * counts.sum())
    values = dict(users=len(records), EC=float(ec), PS=max(r['peak'] for r in records),
                  PS_if_accepted=max(r[method + '_if_accepted'] for r in records))
    for k in (5, 10):
        match = hits[:, :k]
        values[f'Recall@{k}'] = float(match.any(1).mean())
        values[f'MRR@{k}'] = float((match / np.arange(1, match.shape[1] + 1)).sum(1).mean())
    return values


def evaluate(model, data, fitted, split, cfg):
    started = time.perf_counter()
    records = []
    k = min(10, data.items)
    for rows in tqdm(data.batches(range(len(split[0]))), desc='Scoring held-out items'):
        batch = model.predict([split[0][i] for i in rows])
        top = batch.topk(k).indices.cpu().tolist()
        for i, scores, naive in zip(rows, batch.cpu().numpy(), top):
            uid = split[1][i][0]
            history = data.history(split, i)
            agent = CoralAgent(fitted[data.index[uid]], cfg, len(history)+1).replay(history)
            pools = best_by_category(scores, data.groups, k)
            coral = rank(agent, pools, scores, k)
            record = dict(uid=uid, target=split[3][i], D=agent.saturation(), peak=agent.peak,
                          Naive=naive, CORAL=coral)
            for method in ('Naive', 'CORAL'):
                c = data.category[record[method][0]]
                record[method + '_if_accepted'] = max(agent.peak, agent.saturation(agent.next_intensity(c, True)))
            records.append(record)

    # Naive and CORAL see the same logged state before the held-out decision.
    records.sort(key=lambda r: (-r['peak'], r['uid']))
    summary = {'joint_eval_seconds': time.perf_counter() - started}
    for label, fraction in [('overall', 1.), ('top20', .2), ('top10', .1)]:
        cohort = records[:math.ceil(len(records)*fraction)]
        summary[label] = {name: metrics(cohort, name, data) for name in ('Naive', 'CORAL')}
    with (data.run / 'recommendations.jsonl').open('w') as stream:
        for record in records:
            stream.write(json.dumps(record, allow_nan=False) + '\n')
    return summary


def search(model, data, fitted, valid):
    """Appendix C.1 grid. Rank validation utility and exposure inequality equally."""
    grid = list(itertools.product((.3, .5, .7, .9, 1.1), (.5, 1., 2., 3.), (.01, .05, .1, .2)))
    totals = np.zeros((len(grid), 2))
    counts = np.zeros((len(grid), data.categories), dtype=np.int64)
    k = min(data.items, 10)
    for rows in tqdm(data.batches(range(len(valid[0]))), desc='Validation grid'):
        scores = model.predict([valid[0][i] for i in rows]).cpu().numpy()
        for i, logits in zip(rows, scores):
            uid = valid[1][i][0]
            history = data.history(valid, i)
            # State and rewards are independent of the limit under logged replay.
            # Reuse these values, but count violations for each grid limit.
            horizon = len(history) + 1
            agent = CoralAgent(fitted[data.index[uid]], policy(data.args), horizon)
            d = np.array([agent.observe(c, e, float(e)) for c, e in history])
            cats = np.array([c for c, _ in history])
            pools = best_by_category(logits, data.groups, k)
            previous = None
            for j, (limit, kappa, delta) in enumerate(grid):
                if previous != limit:
                    agent.violations = np.bincount(cats[d > limit], minlength=data.categories)
                    previous = limit
                agent.policy = Policy(limit, kappa, delta, data.args.rho)
                rec = rank(agent, pools, logits, k)
                target = valid[3][i]
                if target in rec:
                    totals[j] += [1., 1. / (rec.index(target) + 1)]
                counts[j] += np.bincount(data.category[rec], minlength=data.categories)
    totals /= len(valid[0])
    ec = np.abs(counts[:, :, None] - counts[:, None, :]).sum((1, 2))
    ec = ec / (2 * data.categories * counts.sum(1))
    objective = (totals[:, 0] + totals[:, 1]) / 2 - ec
    write_json(data.run / 'validation_grid.json', [
        dict(lambda_max=limit, kappa=kappa, delta_conf=delta, recall10=totals[j, 0],
             mrr10=totals[j, 1], EC=ec[j], objective=objective[j])
        for j, (limit, kappa, delta) in enumerate(grid)])
    return Policy(*grid[int(objective.argmax())], data.args.rho)


def main():
    parser = options()
    parser.add_argument('--epoch', type=int, default=20)
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--l2', type=float, default=1e-5)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--hawkes-epochs', type=int, default=50)
    parser.add_argument('--reuse', action='store_true', help='Require matching saved weights and fits')
    parser.add_argument('--grid', action='store_true', help='Select policy using only validation')
    args = parser.parse_args()
    if min(args.batch_size, args.max_len, args.epoch, args.hawkes_epochs, args.patience) < 1:
        parser.error("Batch, length and epoch options must be positive")
    data = Data(args)
    valid = data.split('valid')
    if not args.reuse:
        train(data, valid)
        write_json(data.run / 'training.json', vars(args))
    model = data.load_model()
    fitted = data.load_fits() if args.reuse else fit_training_histories(data)
    cfg = search(model, data, fitted, valid) if args.grid else policy(args)
    results = evaluate(model, data, fitted, data.split('test'), cfg)
    write_json(data.run / 'offline.json', dict(options=vars(args), signature=data.signature,
                                               policy=vars(cfg), results=results))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
