import numpy as np
import pandas as pd

BOOK_INDEX_FIELDS = ("book_index", "author_index", "language_index")
INDEX_FIELDS = ("user_index", *BOOK_INDEX_FIELDS)
FLOAT_FIELDS = ("year", "year_missing")


def make_catalog(books: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    catalog = books[books.book_id.isin(train.book_id)].sort_values("book_id").reset_index(drop=True)
    author = catalog.authors.str.split(", ", n=1).str[0].fillna("unknown")
    language = catalog.language_code.fillna("unknown")
    year = catalog.original_publication_year
    center = float(year.mean()) if year.notna().any() else 0.0
    spread = float(year.std(ddof=0)) if year.notna().any() else 1.0

    return pd.DataFrame({
        "book_id": catalog.book_id,
        "title": catalog.title,
        "authors": catalog.authors,
        "book_index": np.arange(len(catalog), dtype=np.int32),
        "author_index": pd.factorize(author, sort=True)[0].astype(np.int32),
        "language_index": pd.factorize(language, sort=True)[0].astype(np.int32),
        "year": ((year.fillna(center) - center) / (spread or 1.0)).astype(np.float32),
        "year_missing": year.isna().astype(np.float32),
    })


def encode_ratings(
    ratings: pd.DataFrame, catalog: pd.DataFrame, reader_ids: pd.Index
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    encoded = ratings.merge(catalog, on="book_id", how="left", validate="many_to_one")
    encoded["user_index"] = reader_ids.get_indexer(encoded.user_id)
    features = {
        field: encoded[field].to_numpy(dtype=np.int32).reshape(-1, 1) for field in INDEX_FIELDS
    }
    features.update({
        field: encoded[field].to_numpy(dtype=np.float32).reshape(-1, 1) for field in FLOAT_FIELDS
    })
    return features, encoded.rating.to_numpy(dtype=np.float32).reshape(-1, 1)
