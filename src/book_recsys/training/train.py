from json import dumps
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import tensorflow as tf

from book_recsys.data.features import BOOK_INDEX_FIELDS, encode_ratings, make_catalog
from book_recsys.data.source import load_goodbooks
from book_recsys.data.split import make_pilot
from book_recsys.models.dcn import build_dcn, configure_tensorflow


def rating_dataset(
    rows: pd.DataFrame,
    catalog: pd.DataFrame,
    reader_ids: pd.Index,
    batch_size: int,
    shuffle_seed: int | None = None,
) -> tf.data.Dataset:
    features, targets = encode_ratings(rows, catalog, reader_ids)
    dataset = tf.data.Dataset.from_tensor_slices((features, targets))
    if shuffle_seed is not None:
        dataset = dataset.shuffle(len(rows), seed=shuffle_seed)

    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    return dataset.batch(batch_size).with_options(options).prefetch(1)


def train(
    data_dir: Path, run_dir: Path, n_users: int, seed: int, epochs: int, batch_size: int
) -> None:
    if run_dir.exists():
        raise ValueError(f"Run directory already exists: {run_dir}")
    configure_tensorflow(seed)
    books, ratings = load_goodbooks(data_dir)
    pilot = make_pilot(ratings, n_users, seed)
    catalog = make_catalog(books, pilot.train)
    reader_ids = pd.Index(np.sort(pilot.train.user_id.unique()))
    warm_validation = pilot.validation[pilot.validation.book_id.isin(catalog.book_id)]
    if warm_validation.empty:
        raise ValueError("No validation ratings for books present in training")

    print(f"Readers: {len(reader_ids):,} | Books in training catalog: {len(catalog):,}")
    print(
        f"Train: {len(pilot.train):,} | Validation: {len(pilot.validation):,} "
        f"({len(warm_validation):,} scored) | Test: {len(pilot.test):,}"
    )

    cardinalities = {"user_index": len(reader_ids)}
    cardinalities.update({field: int(catalog[field].max()) + 1 for field in BOOK_INDEX_FIELDS})
    model = build_dcn(cardinalities)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss=tf.keras.losses.MeanSquaredError(),
        metrics=[tf.keras.metrics.RootMeanSquaredError(name="rmse")],
    )
    history = model.fit(
        rating_dataset(pilot.train, catalog, reader_ids, batch_size, seed),
        validation_data=rating_dataset(warm_validation, catalog, reader_ids, batch_size),
        epochs=epochs,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_rmse", mode="min", patience=3, restore_best_weights=True
            )
        ],
        shuffle=False,
        verbose=2,
    )
    best = int(np.argmin(history.history["val_rmse"]))
    print(f"Best epoch: {best + 1} | Validation RMSE: {history.history['val_rmse'][best]:.4f}")

    run_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=run_dir.parent) as staging:
        output = Path(staging) / "run"
        output.mkdir()
        model.save_weights(output / "model.weights.h5")
        catalog.to_csv(output / "catalog.csv", index=False)
        pd.concat([pilot.train, pilot.validation])[["user_id", "book_id"]].to_csv(
            output / "seen.csv", index=False
        )
        pilot.test.to_csv(output / "test.csv", index=False)
        pd.DataFrame(history.history).rename_axis("epoch_index").to_csv(output / "history.csv")
        metadata = {
            "reader_ids": reader_ids.tolist(),
            "cardinalities": cardinalities,
            "seed": seed,
            "best_epoch": best + 1,
            "validation_rmse": float(history.history["val_rmse"][best]),
        }
        (output / "config.json").write_text(dumps(metadata, indent=2) + "\n", encoding="utf-8")
        output.rename(run_dir)
    print(f"Saved model: {run_dir / 'model.weights.h5'}")
