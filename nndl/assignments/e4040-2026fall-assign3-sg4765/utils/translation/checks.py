"""Provided fast numerical checks: 15 implementation points, no training needed."""
from pathlib import Path
import numpy as np
import tensorflow as tf


def run_implementation_checks(model_class=None, decoder_class=None, shift_fn=None, fixture_path=None):
    if model_class is None or decoder_class is None:
        from .layers import TranslationModel, Decoder
        model_class = model_class or TranslationModel; decoder_class = decoder_class or Decoder
    if shift_fn is None:
        from .train_funcs import shift_targets
        shift_fn = shift_targets
    fixture_path = fixture_path or Path(__file__).with_name("fixtures.npz")
    with np.load(fixture_path, allow_pickle=False) as stream:
        fixture = {key: stream[key] for key in stream.files}

    def weights(prefix):
        return [fixture[f"{prefix}_weight_{i}"] for i in range(int(fixture[prefix + "_weight_count"]))]

    def states():
        return ((tf.constant(fixture["initial_hidden"]), tf.constant(fixture["initial_cell"])),)

    def decoder():
        item = decoder_class(9, 4)
        item(fixture["tokens"], states(), training=False)
        item.set_weights(weights("decoder"))
        return item

    def close(actual, expected):
        np.testing.assert_allclose(np.asarray(actual), expected, rtol=1e-4, atol=1e-5)

    def structure():
        item = decoder_class(9, 4, num_layers=2, dropout=.1)
        assert isinstance(item.embedding, tf.keras.layers.Embedding) and item.embedding.mask_zero
        assert item.embedding.input_dim == 9 and item.embedding.output_dim == 4
        assert len(item.rnns) == 2
        assert all(isinstance(r, tf.keras.layers.LSTM) and r.units == 4 and r.return_sequences
                   and r.return_state and not r.go_backwards and r.dropout == .1 for r in item.rnns)
        assert isinstance(item.projection, tf.keras.layers.Dense) and item.projection.units == 9

    def decoder_forward():
        logits, updated = decoder()(fixture["tokens"], states(), training=False)
        close(logits, fixture["decoder_logits"])
        close(updated[0][0], fixture["decoder_hidden"]); close(updated[0][1], fixture["decoder_cell"])

    def bridge():
        item = model_class(15, 9, width=4)
        encoder_states = item.encoder(fixture["source"], training=False)
        item.decoder(fixture["tokens"], encoder_states, training=False)
        item.encoder.set_weights(weights("encoder")); item.decoder.set_weights(weights("decoder"))
        close(item((fixture["source"], fixture["tokens"]), training=False), fixture["bridge_logits"])

    def shifted_targets():
        y = tf.constant([[1, 3, 3, 2, 0], [1, 5, 2, 0, 0]], dtype=tf.int32)
        decoder_inputs, targets = shift_fn(y)
        np.testing.assert_array_equal(decoder_inputs, [[1, 3, 3, 2], [1, 5, 2, 0]])
        np.testing.assert_array_equal(targets, [[3, 3, 2, 0], [5, 2, 0, 0]])

    def generation_step():
        item = model_class(15, 9, width=4)
        item.decoder(fixture["tokens"], states(), training=False)
        item.decoder.set_weights(weights("decoder"))
        current, memory = tf.constant(fixture["step_token"]), states()
        for step in [1, 2]:
            prediction, memory = item.decode_step(current, memory)
            np.testing.assert_array_equal(prediction, fixture[f"step{step}_prediction"])
            assert prediction.dtype == tf.int32
            close(memory[0][0], fixture[f"step{step}_hidden"]); close(memory[0][1], fixture[f"step{step}_cell"])
            current = prediction[:, None]

    checks = []
    for name, points, check in [("Decoder layers", 3, structure), ("Decoder forward pass", 4, decoder_forward),
                                ("Encoder-state handoff", 4, bridge), ("Teacher-forcing shift", 2, shifted_targets),
                                ("Autoregressive step and states", 2, generation_step)]:
        try:
            check(); passed, detail = True, "passed"
        except Exception as exc:
            passed, detail = False, f"{type(exc).__name__}: {str(exc)[:350]}"
        checks.append(dict(name=name, passed=passed, points=points if passed else 0, maximum=points, detail=detail))
    return {"checks": checks, "points": sum(c["points"] for c in checks), "maximum": 15}


def print_implementation_checks(report):
    for check in report["checks"]:
        label = "PASS" if check["passed"] else "TODO/FAIL"
        print(f"{label:9s} {check['name']:32s} {check['points']}/{check['maximum']}")
        if not check["passed"]:
            print("  " + check["detail"])
    print(f"Implementation: {report['points']}/15")
