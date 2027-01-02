#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""ML1m raw data preparation. Run from datasets/ML1m or pass explicit paths."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from partition import partition
import os

import pandas as pd


def map_movielens_category(genre_str):
    """
    Map MovieLens combined genres to a single main category.

    The priority order follows the notebook logic: more specific genres are
    preferred over broader genres.
    """
    if pd.isna(genre_str) or genre_str == "(no genres listed)":
        return "Unknown"

    genres = str(genre_str).split("|")

    priority_map = [
        "Film-Noir",
        "Documentary",
        "War",
        "Western",
        "Musical",
        "Animation",
        "Children's",
        "Fantasy",
        "Sci-Fi",
        "Horror",
        "Crime",
        "Thriller",
        "Mystery",
        "Action",
        "Adventure",
        "Romance",
        "Comedy",
        "Drama",
    ]

    for genre in priority_map:
        if genre in genres:
            return genre

    return genres[0] if genres else "Unknown"


def build_movielens_sequential_csv(
    movies_file="movies.dat",
    ratings_file="ratings.dat",
    output_file="movielens_sequential_dataset.csv",
    min_item_count=5,
    min_seq_len=5,
    include_title=False,
    fine=False,
    title_output_file="movielens_sequential_dataset_with_title.csv",
):
    """
    Build a cleaned sequential MovieLens CSV from the original MovieLens 1M files.

    Input files should follow MovieLens 1M format:
        movies.dat:  MovieID::Title::Genres
        ratings.dat: UserID::MovieID::Rating::Timestamp

    The produced main CSV columns are:
        user_id, item_id, rating, timestamp, category
    """
    print("--- Building MovieLens sequential CSV ---")
    print(f"Movies file: {movies_file}")
    print(f"Ratings file: {ratings_file}")
    print(f"Output CSV: {output_file}")
    print(f"Min item count: {min_item_count}")
    print(f"Min user sequence length: {min_seq_len}")

    if not os.path.exists(movies_file):
        raise FileNotFoundError(f"Movies file not found: {movies_file}")
    if not os.path.exists(ratings_file):
        raise FileNotFoundError(f"Ratings file not found: {ratings_file}")

    print("Loading movies data...")
    movies_df = pd.read_csv(
        movies_file,
        sep="::",
        header=None,
        names=["MovieID", "Title", "Genres"],
        engine="python",
        encoding="latin-1",
    )

    movies_df["category"] = movies_df["Genres"] if fine else movies_df["Genres"].apply(map_movielens_category)
    item_category_map = dict(zip(movies_df["MovieID"], movies_df["category"]))
    item_title_map = dict(zip(movies_df["MovieID"], movies_df["Title"]))

    print(f"Loaded movies: {len(movies_df)}")

    print("Loading ratings data...")
    ratings_df = pd.read_csv(
        ratings_file,
        sep="::",
        header=None,
        names=["UserID", "MovieID", "Rating", "Timestamp"],
        engine="python",
    )

    ratings_df = ratings_df[["UserID", "MovieID", "Rating", "Timestamp"]]

    print("Filtering unpopular items...")
    original_len = len(ratings_df)
    item_counts = ratings_df["MovieID"].value_counts()
    valid_items = item_counts[item_counts >= min_item_count].index
    ratings_df = ratings_df[ratings_df["MovieID"].isin(valid_items)].copy()

    print(f"Original interactions: {original_len}")
    print(f"After item filtering: {len(ratings_df)}")

    print("Filtering short user sequences...")
    user_counts = ratings_df["UserID"].value_counts()
    valid_users = user_counts[user_counts >= min_seq_len].index
    ratings_df = ratings_df[ratings_df["UserID"].isin(valid_users)].copy()

    print(f"After user sequence filtering: {len(ratings_df)}")

    print("Remapping user and item IDs...")
    ratings_df.sort_values(by=["UserID", "Timestamp"], inplace=True)

    unique_users = ratings_df["UserID"].unique()
    unique_items = ratings_df["MovieID"].unique()

    user_map = {uid: idx + 1 for idx, uid in enumerate(unique_users)}
    item_map = {iid: idx + 1 for idx, iid in enumerate(unique_items)}

    ratings_df["user_id"] = ratings_df["UserID"].map(user_map)
    ratings_df["item_id"] = ratings_df["MovieID"].map(item_map)
    ratings_df["rating"] = ratings_df["Rating"]
    ratings_df["timestamp"] = pd.to_datetime(ratings_df["Timestamp"], unit="s")
    ratings_df["category"] = ratings_df["MovieID"].map(item_category_map)

    final_df = ratings_df[["user_id", "item_id", "rating", "timestamp", "category"]].copy()

    print_statistics(final_df)

    print(f"Saving sequential CSV to {output_file}...")
    final_df.to_csv(output_file, index=False)

    if include_title:
        ratings_df["title"] = ratings_df["MovieID"].map(item_title_map)
        final_df_with_title = ratings_df[
            ["user_id", "item_id", "rating", "timestamp", "category", "title"]
        ].copy()
        print(f"Saving title enriched CSV to {title_output_file}...")
        final_df_with_title.to_csv(title_output_file, index=False)

    print("Sequential CSV generation completed.")
    return output_file


def print_statistics(final_df):
    """Print basic statistics for the sequential CSV."""
    print("\n" + "=" * 40)
    print("Dataset Statistics")
    print("=" * 40)

    n_users = final_df["user_id"].nunique()
    n_items = final_df["item_id"].nunique()
    n_interactions = len(final_df)

    seq_lens = final_df.groupby("user_id").size()
    avg_seq_len = seq_lens.mean() if len(seq_lens) > 0 else 0
    avg_unique_cats = (
        final_df.groupby("user_id")["category"].nunique().mean()
        if len(seq_lens) > 0
        else 0
    )

    sparsity = 1 - (n_interactions / (n_users * n_items)) if n_users and n_items else 0

    print(f"Total Users: {n_users}")
    print(f"Total Items: {n_items}")
    print(f"Total Interactions: {n_interactions}")
    print(f"Sparsity: {sparsity:.5f}")

    if len(seq_lens) > 0:
        print("-" * 30)
        print(f"Min Sequence Length: {seq_lens.min()}")
        print(f"Max Sequence Length: {seq_lens.max()}")
        print(f"Average Sequence Length: {avg_seq_len:.2f}")
        print(f"Avg Unique Categories per User: {avg_unique_cats:.2f}")

    print("=" * 40)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Unified MovieLens 1M preprocessing and partitioning script."
    )

    parser.add_argument("--fine", action="store_true", help="Keep complete genre combinations")
    parser.add_argument("--movies-file", default="movies.dat", help="Path to movies.dat")
    parser.add_argument("--ratings-file", default="ratings.dat", help="Path to ratings.dat")
    parser.add_argument(
        "--intermediate-csv",
        default="movielens_sequential_dataset.csv",
        help="Path to save or read the sequential CSV",
    )
    parser.add_argument(
        "--output-dir",
        default="processed_data",
        help="Directory for train, valid, test, and mapping files",
    )
    parser.add_argument(
        "--min-item-count",
        type=int,
        default=5,
        help="Minimum number of interactions required for an item",
    )
    parser.add_argument(
        "--min-seq-len",
        type=int,
        default=5,
        help="Minimum sequence length required for a user",
    )
    parser.add_argument(
        "--skip-raw-build",
        action="store_true",
        help="Skip raw MovieLens processing and only partition the existing CSV",
    )
    parser.add_argument(
        "--include-title",
        action="store_true",
        help="Also save a title enriched CSV",
    )
    parser.add_argument(
        "--title-output-file",
        default="movielens_sequential_dataset_with_title.csv",
        help="Output path for the optional title enriched CSV",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if not args.skip_raw_build:
        build_movielens_sequential_csv(
            movies_file=args.movies_file,
            ratings_file=args.ratings_file,
            output_file=args.intermediate_csv,
            min_item_count=args.min_item_count,
            min_seq_len=args.min_seq_len,
            include_title=args.include_title,
            fine=args.fine,
            title_output_file=args.title_output_file,
        )
    else:
        print("Skipping raw MovieLens CSV build.")

    source = args.title_output_file if args.include_title and not args.skip_raw_build else args.intermediate_csv
    partition(source, args.output_dir)


if __name__ == "__main__":
    main()
