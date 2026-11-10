import tensorflow as tf
import tensorflow_recommenders as tfrs

from book_recsys.data.features import FLOAT_FIELDS, INDEX_FIELDS

EMBEDDING_SIZES = {"user_index": 24, "book_index": 24, "author_index": 12, "language_index": 4}


def build_dcn(cardinalities: dict[str, int]) -> tf.keras.Model:
    layers = tf.keras.layers
    inputs = {name: tf.keras.Input((1,), dtype="int32", name=name) for name in INDEX_FIELDS}
    inputs.update({name: tf.keras.Input((1,), dtype="float32", name=name) for name in FLOAT_FIELDS})

    vectors = [
        layers.Flatten()(
            layers.Embedding(cardinalities[name], EMBEDDING_SIZES[name], name=f"{name}_embedding")(
                inputs[name]
            )
        )
        for name in INDEX_FIELDS
    ]
    features = layers.Concatenate(name="features")(vectors + [inputs[name] for name in FLOAT_FIELDS])
    crossed = tfrs.layers.dcn.Cross(projection_dim=16, name="cross")(features)
    hidden = layers.Dense(64, activation="relu", name="hidden_64")(crossed)
    hidden = layers.Dense(32, activation="relu", name="hidden_32")(hidden)
    score = layers.Dense(1, name="rating")(hidden)
    return tf.keras.Model(inputs, score, name="book_dcn_v2")


def configure_tensorflow(seed: int | None = None) -> None:
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    if seed is not None:
        tf.keras.utils.set_random_seed(seed)
        tf.config.experimental.enable_op_determinism()
