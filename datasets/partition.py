"""Build time-ordered, user-keyed train/validation/test data and catalog metadata."""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


def partition(csv_file, output_dir, k=5):
    frame = pd.read_csv(csv_file, dtype={'item_id': str, 'user_id': str}, keep_default_na=False)
    value = 'hours' if 'hours' in frame else 'rating'
    for key in ('user_id', 'item_id', 'timestamp', 'category', value):
        if key not in frame or frame[key].eq('').any():
            raise ValueError(f"Missing {key} in {csv_file}")
    frame[value] = pd.to_numeric(frame[value], errors='raise')
    if k < 4 or not np.isfinite(frame[value]).all():
        raise ValueError("Need finite feedback and k >= 4 for two training items and two holdouts")
    while True:
        size = len(frame)
        for key in ('user_id', 'item_id'):
            frame = frame.loc[frame.groupby(key)[key].transform('size') >= k]
        if frame.empty:
            raise ValueError("No interactions left after k-core filtering")
        if len(frame) == size:
            break
    # Preprocessors emit Unix seconds or sortable ISO dates.
    frame = frame.sort_values(['user_id', 'timestamp'], kind='stable').copy()
    if frame.groupby('item_id')['category'].nunique().max() != 1:
        raise ValueError("Each item must have one category under the selected taxonomy")
    maps = {}
    for col, name, start in [('user_id','user2id',1), ('item_id','item2id',1), ('category','cat2id',0)]:
        mapping = {str(v): i for i, v in enumerate(frame[col].unique(), start)}
        maps[name] = mapping
        frame[col] = frame[col].astype(str).map(mapping)

    catalog = frame.drop_duplicates('item_id').sort_values('item_id')
    maps['category'] = [-1] + catalog.category.tolist()
    maps['title'] = [''] + (catalog.title.astype(str).tolist() if 'title' in frame else [''] * len(catalog))
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'id_map.pickle').open('wb') as out:
        pickle.dump(maps, out)
    # Preserve the six-list layout. The training target field is deliberately blank.
    splits = {name: [[] for _ in range(6)] for name in ('train', 'valid', 'test')}
    for uid, group in frame.groupby('user_id', sort=False):
        items, cats, times, scores = (group[c].tolist() for c in ('item_id','category','timestamp',value))
        for name, end in [('train', -2), ('valid', -2), ('test', -1)]:
            row = (items[:end], [int(uid)], cats[:end], 0 if name == 'train' else items[end],
                   times[:end], scores[:end])
            for column, data in zip(splits[name], row):
                column.append(data)
    for name, data in splits.items():
        with (root / f'{name}.txt').open('wb') as out:
            pickle.dump(data, out, protocol=pickle.HIGHEST_PROTOCOL)
    stats = dict(users=len(maps['user2id']), items=len(catalog), categories=len(maps['cat2id']),
                 interactions=len(frame), k=k, format_version=2)
    (root / 'stats.json').write_text(json.dumps(stats, indent=2) + '\n')
    print(stats)
