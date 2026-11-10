import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from book_recsys.data.features import BOOK_INDEX_FIELDS, FLOAT_FIELDS
from book_recsys.models.dcn import build_dcn, configure_tensorflow


class Recommender:
    def __init__(
        self,
        model: tf.keras.Model,
        catalog: pd.DataFrame,
        reader_ids: pd.Index,
        seen: pd.DataFrame,
    ) -> None:
        self.catalog = catalog
        self.reader_ids = reader_ids
        self.predict = tf.function(model, reduce_retracing=True)
        book_ids = pd.Index(catalog.book_id)
        known = seen.assign(position=book_ids.get_indexer(seen.book_id))
        self.seen = {
            int(reader): group.position.to_numpy()
            for reader, group in known[known.position >= 0].groupby("user_id")
        }
        self.book_features = {
            field: catalog[field].to_numpy(dtype=np.int32) for field in BOOK_INDEX_FIELDS
        }
        self.book_features.update({
            field: catalog[field].to_numpy(dtype=np.float32) for field in FLOAT_FIELDS
        })

    @classmethod
    def load(cls, run_dir: Path) -> "Recommender":
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        catalog = pd.read_csv(run_dir / "catalog.csv", keep_default_na=False)
        seen = pd.read_csv(run_dir / "seen.csv")
        model = build_dcn(config["cardinalities"])
        model.load_weights(run_dir / "model.weights.h5")
        return cls(model, catalog, pd.Index(config["reader_ids"]), seen)

    def rank(self, reader_ids: list[int], k: int) -> list[tuple[np.ndarray, np.ndarray]]:
        reader_indexes = self.reader_ids.get_indexer(reader_ids)
        if (reader_indexes < 0).any():
            unknown = reader_ids[int(np.flatnonzero(reader_indexes < 0)[0])]
            raise ValueError(f"Reader {unknown} is not in the training sample")

        n_books = len(self.catalog)
        features = {
            field: np.tile(values, len(reader_ids)).reshape(-1, 1)
            for field, values in self.book_features.items()
        }
        features["user_index"] = np.repeat(reader_indexes.astype(np.int32), n_books).reshape(-1, 1)
        scores = self.predict(features, training=False).numpy().reshape(len(reader_ids), n_books)

        results = []
        for reader, scores_for_reader in zip(reader_ids, scores):
            if reader in self.seen:
                scores_for_reader[self.seen[reader]] = -np.inf
            order = np.argsort(-scores_for_reader, kind="stable")[:k]
            selected = order[np.isfinite(scores_for_reader[order])]
            results.append((selected, scores_for_reader[selected]))
        return results


def recommend(run_dir: Path, user_id: int | None, top_k: int) -> None:
    configure_tensorflow()
    service = Recommender.load(run_dir)
    if user_id is None:
        user_id = int(service.reader_ids[0])
    [(positions, scores)] = service.rank([user_id], top_k)

    print(f"Reader {user_id} | Top {len(positions)} recommendations")
    print(f"{'Rank':>4}  {'Book':>5}  {'Score':>6}  Title")
    for rank, (position, score) in enumerate(zip(positions, scores), start=1):
        book = service.catalog.iloc[position]
        print(f"{rank:>4}  {book.book_id:>5}  {score:>6.3f}  {book.title}")
