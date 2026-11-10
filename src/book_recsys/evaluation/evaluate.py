import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from book_recsys.data.features import encode_ratings
from book_recsys.models.dcn import configure_tensorflow
from book_recsys.serving.recommend import Recommender

TOP_K = 10
USERS_PER_BATCH = 8


def ranking_metrics(
    service: Recommender, warm_test: pd.DataFrame
) -> tuple[float, float, int]:
    positives = warm_test[warm_test.rating >= 4]
    relevant = {int(user): set(rows.book_id) for user, rows in positives.groupby("user_id")}
    if not relevant:
        raise ValueError("No test readers with relevant books in the training catalog")

    readers = list(relevant)
    discounts = 1 / np.log2(np.arange(2, TOP_K + 2))
    catalog_ids = service.catalog.book_id.to_numpy()
    recall = []
    ndcg = []
    for offset in range(0, len(readers), USERS_PER_BATCH):
        group = readers[offset:offset + USERS_PER_BATCH]
        for reader, (positions, _) in zip(group, service.rank(group, TOP_K)):
            targets = relevant[reader]
            hits = np.fromiter((book in targets for book in catalog_ids[positions]), dtype=bool)
            recall.append(float(hits.sum() / len(targets)))
            dcg = np.dot(hits, discounts[:len(hits)])
            ideal_dcg = discounts[:min(TOP_K, len(targets))].sum()
            ndcg.append(float(dcg / ideal_dcg))
    return float(np.mean(recall)), float(np.mean(ndcg)), len(readers)


def evaluate(run_dir: Path) -> None:
    configure_tensorflow()
    service = Recommender.load(run_dir)
    test = pd.read_csv(run_dir / "test.csv")
    warm_test = test[test.book_id.isin(service.catalog.book_id)]
    if warm_test.empty:
        raise ValueError("No test ratings for books present in training")
    features, observed = encode_ratings(warm_test, service.catalog, service.reader_ids)
    predicted = service.predict(features, training=False).numpy()
    rmse = float(np.sqrt(np.mean(np.square(predicted - observed), dtype=np.float64)))
    recall, ndcg, n_readers = ranking_metrics(service, warm_test)

    metrics = {
        "test_ratings": len(test),
        "scored_ratings": len(warm_test),
        "cold_book_ratings": len(test) - len(warm_test),
        "ranked_readers": n_readers,
        "rmse": rmse,
        "recall_at_10": recall,
        "ndcg_at_10": ndcg,
    }
    print(f"Test ratings: {len(test):,} | Scored: {len(warm_test):,}")
    print(f"Ratings for books absent from training: {metrics['cold_book_ratings']:,}")
    print(f"Readers in ranking evaluation: {n_readers:,}")
    print(f"RMSE: {rmse:.4f} | Recall@10: {recall:.4f} | NDCG@10: {ndcg:.4f}")

    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=run_dir, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            with stream:
                json.dump(metrics, stream, indent=2, allow_nan=False)
                stream.write("\n")
            temporary.replace(run_dir / "metrics.json")
        finally:
            temporary.unlink(missing_ok=True)
