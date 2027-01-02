"""Amazon raw data preparation. Run from datasets/Amazon or pass explicit paths."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from partition import partition
import gc
import gzip
import json
import os
from contextlib import contextmanager
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm


@contextmanager
def open_jsonl_gzip(path: str, double_gzip: bool = False):
    """Open a JSONL gzip file, supporting both single and double gzip formats."""
    if double_gzip:
        with gzip.open(path, "rb") as f_outer:
            with gzip.open(f_outer, mode="rt", encoding="utf-8") as f_inner:
                yield f_inner
    else:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            yield f


def iter_jsonl_gzip(path: str, desc: str, double_gzip: bool = False) -> Iterable[dict]:
    """Yield JSON objects from a compressed JSONL file."""
    with open_jsonl_gzip(path, double_gzip=double_gzip) as f:
        for line in tqdm(f, desc=desc):
            try:
                yield json.loads(line.strip())
            except Exception:
                continue


def detect_double_gzip(path: str) -> bool:
    """Return True when the first decompressed bytes look like another gzip stream."""
    with gzip.open(path, "rb") as f:
        magic = f.read(2)
    return magic == b"\x1f\x8b"


def scan_cutoff_timestamp(review_file: str, target_size: int) -> int:
    """Find the timestamp cutoff needed to keep the most recent target_size reviews."""
    print("Phase 1: scanning timestamps to find cutoff time...")
    from array import array
    all_timestamps = array("q")

    for entry in iter_jsonl_gzip(review_file, desc="Reading timestamps"):
        ts = entry.get("unixReviewTime")
        if ts is not None:
            all_timestamps.append(int(ts))

    print(f"Total records found: {len(all_timestamps)}")

    if len(all_timestamps) > target_size:
        cutoff_index = len(all_timestamps) - target_size
        partitioned = np.frombuffer(all_timestamps, dtype=np.int64)
        partitioned.partition(cutoff_index)
        cutoff_time = int(partitioned[cutoff_index])
        del partitioned
        print(f"Cutoff timestamp determined: {cutoff_time}")
        print("Keeping data on or after this timestamp.")
    else:
        cutoff_time = 0
        print("Dataset size is smaller than target size. Keeping all records.")

    del all_timestamps
    gc.collect()
    return cutoff_time


def load_metadata_fields(
    meta_file: str,
    need_title: bool = False,
    allowed_items=None,
    fine=False,
    double_gzip: Optional[bool] = None,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Load ASIN to category and, optionally, ASIN to title from Amazon metadata."""
    if double_gzip is None:
        double_gzip = detect_double_gzip(meta_file)

    category_map: Dict[str, str] = {}
    title_map: Dict[str, str] = {}
    mode = "double gzip" if double_gzip else "single gzip"
    print(f"Loading metadata from {meta_file} using {mode} mode...")

    for entry in iter_jsonl_gzip(meta_file, desc="Parsing metadata", double_gzip=double_gzip):
        asin = entry.get("asin")
        if not asin or (allowed_items is not None and asin not in allowed_items):
            continue

        categories = entry.get("category", [])
        category_map[asin] = (categories[-1 if fine else 0] if isinstance(categories, list) else categories) if categories else "Unknown"

        if need_title:
            title = entry.get("title")
            if title:
                title_map[asin] = title

    print(f"Loaded category information for {len(category_map)} items.")
    if need_title:
        print(f"Loaded titles for {len(title_map)} items.")
    return category_map, title_map


def build_recent_amazon_csv(
    review_file: str,
    meta_file: str,
    output_csv: str,
    target_size: int = 2_000_000,
    min_item_count: int = 5,
    min_seq_len: int = 5,
    batch_size: int = 1_000_000,
    include_title: bool = False,
    meta_double_gzip: Optional[bool] = None,
    fine=False,
) -> None:
    """
    Build a filtered CSV from raw Amazon review and metadata files.

    The output columns are:
    user_id, item_id, timestamp, category, rating

    If include_title is True, a title column is appended.
    """
    if target_size <= 0:
        raise ValueError("target-size must be positive")
    cutoff_time = scan_cutoff_timestamp(review_file, target_size)

    print("\nPhase 2: loading recent reviews with chunking...")
    chunks: List[pd.DataFrame] = []
    batch_data: List[dict] = []

    for entry in iter_jsonl_gzip(review_file, desc="Loading recent reviews"):
        ts = entry.get("unixReviewTime")
        if ts is None or int(ts) < cutoff_time:
            continue

        review_text = entry.get("reviewText", "") or ""

        rating = entry.get("overall", 0.0)

        batch_data.append(
            {
                "user_id_raw": entry.get("reviewerID"),
                "item_id_raw": entry.get("asin"),
                "timestamp": int(ts),
                "text": review_text,
                "rating": rating,
            }
        )

        if len(batch_data) >= batch_size:
            chunk = pd.DataFrame(batch_data)
            chunk["timestamp"] = chunk["timestamp"].astype("int32")
            chunk["rating"] = chunk["rating"].astype("float32")
            chunks.append(chunk)
            batch_data = []
            gc.collect()

    if batch_data:
        chunk = pd.DataFrame(batch_data)
        chunk["timestamp"] = chunk["timestamp"].astype("int32")
        chunk["rating"] = chunk["rating"].astype("float32")
        chunks.append(chunk)
        del batch_data
        gc.collect()

    print(f"Loaded {len(chunks)} chunks. Concatenating...")
    if not chunks:
        raise ValueError("No review records were loaded after timestamp filtering.")

    df = pd.concat(chunks, ignore_index=True)
    del chunks
    gc.collect()

    # Break timestamp ties deterministically before filtering.
    df = df.sort_values("timestamp", kind="stable").tail(target_size).copy()
    print(f"Original raw shape: {df.shape}")

    print("Applying review deduplication...")
    df["review_date"] = pd.to_datetime(df["timestamp"], unit="s").dt.date
    initial_len = len(df)
    df.drop_duplicates(subset=["user_id_raw", "item_id_raw", "review_date", "text"], keep="first", inplace=True)
    print(f"Removed {initial_len - len(df)} duplicate reviews.")
    df.drop(columns=["review_date", "text"], inplace=True)
    gc.collect()

    print("Filtering unpopular items...")
    item_counts = df["item_id_raw"].value_counts()
    valid_items = item_counts[item_counts >= min_item_count].index
    df = df[df["item_id_raw"].isin(valid_items)].copy()

    print("Filtering short user sequences...")
    user_counts = df["user_id_raw"].value_counts()
    valid_users = user_counts[user_counts >= min_seq_len].index
    df = df[df["user_id_raw"].isin(valid_users)].copy()
    print(f"Shape after filtering: {df.shape}")

    print("\nPhase 3: loading metadata and mapping categories...")
    category_map, title_map = load_metadata_fields(
        meta_file,
        need_title=include_title,
        allowed_items=set(df["item_id_raw"]),
        fine=fine,
        double_gzip=meta_double_gzip,
    )
    df["category"] = df["item_id_raw"].map(category_map).fillna("Unknown")
    if include_title:
        df["title"] = df["item_id_raw"].map(title_map).fillna("Unknown")

    del category_map
    del title_map
    gc.collect()

    print("\nPhase 4: final reindexing and CSV saving...")
    df.sort_values(by=["user_id_raw", "timestamp", "item_id_raw"], inplace=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")

    unique_users = df["user_id_raw"].unique()
    unique_items = df["item_id_raw"].unique()
    user_map = {u: i + 1 for i, u in enumerate(unique_users)}
    item_map = {item: i + 1 for i, item in enumerate(unique_items)}

    df["user_id"] = df["user_id_raw"].map(user_map)
    df["item_id"] = df["item_id_raw"].map(item_map)

    final_cols = ["user_id", "item_id", "timestamp", "category", "rating"]
    if include_title:
        final_cols.append("title")
    final_df = df[final_cols]

    print("\nFiltered CSV statistics:")
    print(f"Total users: {final_df['user_id'].nunique()}")
    print(f"Total items: {final_df['item_id'].nunique()}")
    print(f"Total interactions: {len(final_df)}")

    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    print(f"Saving CSV to {output_csv}...")
    final_df.to_csv(output_csv, index=False)
    print("CSV generation done.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified Amazon preprocessing and partitioning pipeline.")
    parser.add_argument("--fine", action="store_true", help="Use the leaf of each category path")
    parser.add_argument("--review-file", default="All_Amazon_Review_5.json.gz")
    parser.add_argument("--meta-file", default="All_Amazon_Meta.json.gz")
    parser.add_argument("--intermediate-csv", default="amazon_recent_2m_dataset.csv")
    parser.add_argument("--output-dir", default="processed_data")
    parser.add_argument("--target-size", type=int, default=2_000_000)
    parser.add_argument("--min-item-count", type=int, default=5)
    parser.add_argument("--min-seq-len", type=int, default=5)
    parser.add_argument("--k-core-threshold", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1_000_000)
    parser.add_argument("--include-title", action="store_true")
    parser.add_argument("--skip-raw-build", action="store_true")
    parser.add_argument("--only-build-csv", action="store_true")
    parser.add_argument(
        "--meta-compression",
        choices=["auto", "single", "double"],
        default="auto",
        help="Metadata gzip format. The original notebook used double gzip.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    meta_double_gzip = None
    if args.meta_compression == "single":
        meta_double_gzip = False
    elif args.meta_compression == "double":
        meta_double_gzip = True

    if not args.skip_raw_build:
        build_recent_amazon_csv(
            review_file=args.review_file,
            meta_file=args.meta_file,
            output_csv=args.intermediate_csv,
            target_size=args.target_size,
            min_item_count=args.min_item_count,
            min_seq_len=args.min_seq_len,
            batch_size=args.batch_size,
            include_title=args.include_title,
            meta_double_gzip=meta_double_gzip,
            fine=args.fine,
        )
    else:
        if not os.path.exists(args.intermediate_csv):
            raise FileNotFoundError(f"Intermediate CSV not found: {args.intermediate_csv}")
        print(f"Skipping raw build. Using existing CSV: {args.intermediate_csv}")

    if not args.only_build_csv:
        partition(args.intermediate_csv, args.output_dir, args.k_core_threshold)


if __name__ == "__main__":
    main()
