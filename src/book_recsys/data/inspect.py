from pathlib import Path

from book_recsys.data.source import load_goodbooks
from book_recsys.data.split import make_pilot


def prepare(data_dir: Path, n_users: int, seed: int) -> None:
    books, ratings = load_goodbooks(data_dir)
    print("Goodbooks-10k | Source files")
    print(f"Books: {len(books):,} | Ratings: {len(ratings):,} | Readers: {ratings.user_id.nunique():,}")
    print(f"Duplicate reader–book rows: {ratings.duplicated(['user_id', 'book_id']).sum():,}")
    print(f"Books with missing publication year: {books.original_publication_year.isna().sum():,}")
    pilot = make_pilot(ratings, n_users, seed)
    print(f"Pilot split | Readers: {n_users:,} | Seed: {seed}")
    print(f"{'Split':<12}{'Ratings':>10}{'Readers':>10}{'Books':>10}")
    for label, rows in (("Train", pilot.train), ("Validation", pilot.validation), ("Test", pilot.test)):
        print(f"{label:<12}{len(rows):>10,}{rows.user_id.nunique():>10,}{rows.book_id.nunique():>10,}")
