"""Target-shifting TODO and provided training/checkpoint helpers."""
import json
from pathlib import Path
import time
import numpy as np
import tensorflow as tf
from .config import PAD, RunConfig
from .layers import TranslationModel


def shift_targets(target_tokens):
    """Decoder inputs and next-token targets, each [batch, time-1]."""
    # TODO 3
    # Create the decoder input and target by shifting the padded target sequence
    # by one position. Both returned sequences must have the same length.
    ########################################################################
    # YOUR CODE HERE
    ########################################################################

    decoder_inputs = target_tokens[:, :-1]
    targets = target_tokens[:, 1:]
    return decoder_inputs, targets

    ########################################################################
    # END YOUR CODE
    ########################################################################


def masked_loss(targets, logits):
    """Mean cross-entropy over non-padding target tokens, including EOS."""
    loss = tf.keras.losses.sparse_categorical_crossentropy(targets, logits, from_logits=True)
    mask = tf.cast(targets != PAD, loss.dtype)
    return tf.math.divide_no_nan(tf.reduce_sum(loss * mask), tf.reduce_sum(mask))


def create_model(data, config, model_class=TranslationModel):
    model = model_class(len(data.source_vocab), len(data.target_vocab), width=config.width,
                        num_layers=config.num_layers, dropout=config.dropout,
                        max_decode_steps=data.max_decode_steps)
    x, y = data.splits["train"]
    model((x[:1], y[:1, :-1]), training=False)
    return model


def scheduled_logits(model, source, decoder_inputs, teacher_forcing_ratio):
    """Provided training loop for partial/no teacher forcing.

    Every sequence starts with SOS. At each following timestep, independently
    for each example, choose the correct preceding token with the given
    probability; otherwise choose the preceding model prediction. Gradients
    pass through the recurrent states, not through the discrete argmax choice.
    Unlike inference, training continues to the reference length after EOS so
    that every non-padding reference token contributes to the same loss.
    """
    states = model.encoder(source, training=True)
    token = decoder_inputs[:, :1]
    time_steps = tf.shape(decoder_inputs)[1]
    outputs = tf.TensorArray(tf.float32, size=time_steps)
    for time_step in tf.range(time_steps):
        logits, states = model.decoder(token, states, training=True)
        logits = logits[:, -1, :]
        outputs = outputs.write(time_step, logits)
        predicted = tf.argmax(logits, axis=-1, output_type=tf.int32)
        # The clipped index is only used after the final prediction, whose
        # next input is never consumed. It keeps both graph branches valid.
        next_index = tf.minimum(time_step + 1, time_steps - 1)
        correct = decoder_inputs[:, next_index]
        use_reference = tf.random.uniform(tf.shape(predicted)) < teacher_forcing_ratio
        token = tf.where(use_reference, correct, predicted)[:, None]
    return tf.transpose(outputs.stack(), (1, 0, 2))


def train_run(data, config, output_dir, model_class=TranslationModel):
    """Train a fresh model with the fixed seed, or restore a completed run."""
    if not isinstance(config, RunConfig):
        config = RunConfig.from_dict(config)
    folder = Path(output_dir).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "run.json").exists():
        from .evaluation import restore_run
        model, saved_config, receipt = restore_run(data, folder / "run.json", model_class)
        if saved_config != config:
            raise FileExistsError(f"{folder.name} has a different configuration. Choose a new run directory.")
        print(f"Restored completed run: {folder.name} (no retraining)")
        return {"model": model, "receipt": receipt, "directory": folder}
    if (folder / "final.weights.h5").exists():
        raise FileExistsError(f"{folder.name} contains an incomplete run. Choose a new directory.")
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(config.seed)
    model = create_model(data, config, model_class)
    optimizer = tf.keras.optimizers.Adam(learning_rate=config.learning_rate)

    @tf.function(reduce_retracing=True)
    def train_step(x, y):
        # Trim only trailing batch-wide padding; no sentence tokens are removed.
        source_steps = tf.reduce_max(tf.reduce_sum(tf.cast(x != PAD, tf.int32), axis=1))
        target_steps = tf.reduce_max(tf.reduce_sum(tf.cast(y != PAD, tf.int32), axis=1))
        x, y = x[:, :source_steps], y[:, :target_steps]
        decoder_inputs, targets = shift_targets(y)
        with tf.GradientTape() as tape:
            if config.teacher_forcing_ratio == 1.0:
                logits = model((x, decoder_inputs), training=True)
            else:
                logits = scheduled_logits(model, x, decoder_inputs, config.teacher_forcing_ratio)
            loss = masked_loss(targets, logits)
        gradients = tape.gradient(loss, model.trainable_variables)
        gradients, _ = tf.clip_by_global_norm(gradients, 5.0)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        token_count = tf.reduce_sum(tf.cast(targets != PAD, tf.float32))
        return loss, token_count

    x, y = data.splits["train"]
    ds = (tf.data.Dataset.from_tensor_slices((x, y))
          .shuffle(len(x), seed=config.seed, reshuffle_each_iteration=True)
          .batch(config.batch_size).prefetch(tf.data.AUTOTUNE))
    history, training_seconds = [], 0.0
    print(f"Teacher-forcing ratio: {config.teacher_forcing_ratio:.1f}")
    for epoch in range(1, config.epochs + 1):
        start = time.perf_counter()
        total_loss, total_tokens = 0.0, 0.0
        for bx, by in ds:
            loss, token_count = train_step(bx, by)
            count = float(token_count)
            total_loss += float(loss) * count
            total_tokens += count
        elapsed = time.perf_counter() - start
        training_seconds += elapsed
        history.append({"epoch": epoch, "loss": total_loss / total_tokens,
                        "seconds": elapsed, "tokens": int(total_tokens)})
        print(f"Epoch {epoch:2d}/{config.epochs}: loss={history[-1]['loss']:.4f} ({elapsed:.1f}s)")
    model.save_weights(folder / "final.weights.h5")
    receipt = {"schema_version": 1, "config": config.to_dict(), "dataset_id": data.dataset_id,
               "training_examples": len(x), "epochs_completed": len(history),
               "training_seconds": training_seconds, "history": history,
               "checkpoint": "final.weights.h5", "tensorflow": tf.__version__,
               "keras": tf.keras.__version__}
    from .evaluation import evaluate_model
    receipt["development"] = evaluate_model(model, data, "development")
    (folder / "run.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Development corpus BLEU: {receipt['development']['bleu']:.2f}")
    return {"model": model, "receipt": receipt, "directory": folder}
