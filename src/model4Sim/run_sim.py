"""Paired Gemma simulations with policy-specific feedback and Hawkes fits."""
import json
from pathlib import Path
import random
import re
import sys

import numpy as np
import torch
from tqdm import trange
from transformers import AutoTokenizer, Gemma3ForConditionalGeneration

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.static_offline.coral import CoralAgent, Policy, fit_batch
from src.static_offline.utils import Data, best_by_category, options, policy, rank, write_json

DOMAIN = {'ML1m': 'movie', 'Steam': 'game', 'Amazon': 'shopping'}
PERSONAS = ('get bored very quickly', 'have an obsessive personality')


def prompt(data, user, items, echo):
    def describe(item):
        title = data.titles[item] or f'Item {item}'
        return f'{title} ({data.names[data.category[item]]})'

    history = ', '.join(map(describe, user['clicks']))
    preferred = ', '.join(user['preferences'])
    recs = '\n'.join(f'{i}. {describe(item)}' for i, item in enumerate(items, 1))
    suffix = ' and strongly prefer items similar to your history' if echo else ''
    text = (f"Role: {DOMAIN[data.args.dataset]} user simulator.\n"
            f"Context: You have a history of {history} and prefer categories {preferred}. "
            f"You {user['persona']}{suffix}.\nTask: Evaluate the recommendation list\n{recs}\n"
            f"Select an ID from 1 to {len(items)} if interested, or 0 to reject due to "
            "boredom or mismatch. Output one integer only.")
    return [{'role': 'user', 'content': text}]


class Simulator:
    def __init__(self, args):
        self.tokenizer = AutoTokenizer.from_pretrained(args.llm_model, padding_side='left')
        self.model = Gemma3ForConditionalGeneration.from_pretrained(
            args.llm_model, device_map='auto', dtype='auto').eval()
        self.batch = args.llm_batch
        # The default choice is a single digit. Restrict the first generated
        # token to valid decisions when the tokenizer represents each by one ID.
        encoded = [self.tokenizer.encode(str(i), add_special_tokens=False)
                   for i in range(args.top_k + 1)]
        self.allowed = [ids[0] for ids in encoded] if all(len(ids) == 1 for ids in encoded) else None

    @torch.inference_mode()
    def decide(self, prompts, size):
        choices = []
        for start in range(0, len(prompts), self.batch):
            texts = [self.tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True)
                     for p in prompts[start:start + self.batch]]
            inputs = self.tokenizer(texts, padding=True, return_tensors='pt',
                                    add_special_tokens=False).to(self.model.device)
            if self.allowed is not None:
                generated = self.model.generate(**inputs, max_new_tokens=1, do_sample=False,
                                                prefix_allowed_tokens_fn=lambda *_: self.allowed)
            else:
                generated = self.model.generate(**inputs, max_new_tokens=8, do_sample=False)
            answers = self.tokenizer.batch_decode(generated[:, inputs.input_ids.shape[1]:],
                                                  skip_special_tokens=True)
            for answer in answers:
                match = re.fullmatch(r'\s*(\d+)\s*', answer)
                if not match or int(match[1]) > size:
                    raise ValueError(f"Invalid simulator decision {answer!r}")
                choices.append(int(match[1]))
        return choices


def initialize(data, indices, fitted, cfg, steps, variant):
    users = []
    for slot, row in enumerate(indices):
        items = list(data.train[0][row][-5:])
        history = data.history(data.train, row)[-5:]
        horizon = len(history) + steps
        users.append(dict(uid=data.user_ids[row], clicks=items, history=history,
                          preferences=list(dict.fromkeys(data.names[c] for c, _ in history)),
                          persona=PERSONAS[slot % 2], reward=0, exposed=set(),
                          agent=CoralAgent(fitted[row], cfg, horizon, variant=variant).replay(history)))
    return users


def refresh(data, users, epochs):
    """Refit each arm on its own observations. Keep the realized violations."""
    for rows in data.batches(range(len(users))):
        histories = [users[i]['history'] for i in rows]
        agents = [users[i]['agent'] for i in rows]
        fitted = fit_batch(histories, data.categories, epochs, data.args.device,
                           initial=[a.params for a in agents])
        for idx, params, old, hist in zip(rows, fitted, agents, histories):
            updated = CoralAgent(params, old.policy, old.horizon, variant=old.variant).replay(hist)
            updated.violations = old.violations.copy()
            users[idx]['agent'] = updated


def recommend(data, model, users, method, k):
    slates = []
    for rows in data.batches(range(len(users))):
        scores = model.predict([users[i]['clicks'] for i in rows])
        if method == 'Naive':
            slates.extend(scores.topk(k).indices.cpu().tolist())
        else:
            for idx, logits in zip(rows, scores.cpu().numpy()):
                pools = best_by_category(logits, data.groups, k)
                slates.append(rank(users[idx]['agent'], pools, logits, k))
    return slates


def step(data, users, method, t, model, simulator, log):
    args = data.args
    slates = recommend(data, model, users, method, args.top_k)
    prompts = [prompt(data, u, slate, args.echo_chamber) for u, slate in zip(users, slates)]
    choices = simulator.decide(prompts, args.top_k)
    post = []
    for user, recs, choice in zip(users, slates, choices):
        agent = user['agent']
        # A single action by default. For a slate, assign a rejection to its first item.
        item = recs[choice - 1] if choice else recs[0]
        cat = int(data.category[item])
        user['exposed'].update(data.category[recs].tolist())
        before = agent.saturation()
        intensity = float(agent.intensity[data.category[recs[0]]])
        clicked = choice > 0
        if clicked:
            user['clicks'].append(item)
            user['reward'] += 1
        user['history'].append((cat, clicked))
        after = agent.observe(cat, clicked, float(clicked))
        post.append(after)
        record = dict(step=t, uid=user['uid'], persona=user['persona'], method=method,
                      slate=recs, choice=choice, category=cat, reward=int(clicked),
                      intensity=intensity, D_pre=before, D_post=after,
                      violation=int(after > agent.policy.limit))
        log.write(json.dumps(record, allow_nan=False) + '\n')
    return dict(step=t, method=method, D_post=float(np.mean(post)),
                CR=sum(u['reward'] for u in users) / (len(users) * t),
                SCC=sum(len(u['exposed']) for u in users) / (len(users) * data.categories))


def main():
    parser = options()
    parser.add_argument('--variant', choices=['full', 'no-risk', 'no-adaptive', 'no-explore', 'sma'],
                        default='full')
    parser.add_argument('--llm-model', default='google/gemma-3-12b-it')
    parser.add_argument('--llm-batch', type=int, default=4)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--users', type=int, default=50)
    parser.add_argument('--update-freq', type=int, default=10)
    parser.add_argument('--online-epochs', type=int, default=10)
    parser.add_argument('--top-k', type=int, default=1)
    parser.add_argument('--echo_chamber', '--echo-chamber', action='store_true')
    parser.add_argument('--override-policy', action='store_true',
                        help='Use CLI limits instead of the offline validation selection')
    args = parser.parse_args()
    if min(args.users, args.steps, args.update_freq, args.top_k, args.batch_size,
           args.llm_batch, args.online_epochs) < 1:
        parser.error('All sizes, epochs and update intervals must be positive')
    data = Data(args)
    model = data.load_model()
    fitted = data.load_fits()
    offline = json.loads((data.run / 'offline.json').read_text())
    if offline['signature'] != data.signature:
        raise ValueError("Offline run and simulation configuration differ")
    cfg = policy(args) if args.override_policy else Policy(**offline['policy'])
    eligible = [i for i, seq in enumerate(data.train[0]) if len(seq) >= 5]
    if len(eligible) < args.users or args.top_k > data.items:
        parser.error('Requested sample or slate exceeds available users or items')
    if not any(t and t != 'Unknown' for t in data.titles):
        parser.error("Regenerate the data with --include-title to build text prompts")
    indices = random.Random(args.seed).sample(eligible, args.users)
    arms = {'Naive': initialize(data, indices, fitted, cfg, args.steps, 'full'),
            'CORAL': initialize(data, indices, fitted, cfg, args.steps, args.variant)}
    del fitted
    path = data.run / ('echo' if args.echo_chamber else 'standard')
    if args.variant != 'full':
        path = path / args.variant
    path.mkdir(exist_ok=True)
    simulator = Simulator(args)
    write_json(path / 'config.json', dict(options=vars(args), policy=vars(cfg),
                                          signature=data.signature))
    curves = []
    with (path / 'events.jsonl').open('w') as log:
        for t in trange(1, args.steps + 1):
            for name, users in arms.items():
                curves.append(step(data, users, name, t, model, simulator, log))
                if name == 'CORAL' and args.variant == 'sma':
                    continue
                if t % args.update_freq == 0 and t < args.steps:
                    refresh(data, users, args.online_epochs)
            log.flush()
    write_json(path / 'metrics.json', dict(options=vars(args), policy=vars(cfg),
                                         signature=data.signature, trajectory=curves))
    print(json.dumps(curves[-2:], indent=2))


if __name__ == '__main__':
    main()
