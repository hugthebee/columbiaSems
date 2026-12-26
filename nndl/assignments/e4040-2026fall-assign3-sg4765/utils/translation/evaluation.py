"""Provided corpus BLEU evaluation, saved-run comparison, and submission summary."""
import json
from pathlib import Path
import time
import numpy as np
import tensorflow as tf
from sacrebleu.metrics import BLEU
from .checks import run_implementation_checks
from .config import BASELINE_CONFIG, RunConfig, UNK
from .text_data import decode_text, normalize_text, tokenize


def corpus_bleu(hypotheses, references):
    """One case-sensitive corpus BLEU score, with the same settings for every run."""
    if not hypotheses or len(hypotheses) != len(references):
        raise ValueError("BLEU needs a nonempty hypothesis/reference pair for every example")
    # Generated words are already separated with 13a; another application is
    # idempotent. References remain the original English text from the dataset.
    metric = BLEU(lowercase=False, tokenize="13a", smooth_method="exp", force=True)
    result = metric.corpus_score(hypotheses, [references])
    return {"bleu": float(result.score), "signature": str(metric.get_signature()),
            "brevity_penalty": float(result.bp), "hypothesis_length": int(result.sys_len),
            "reference_length": int(result.ref_len)}


def evaluate_model(model, data, split="development", batch_size=64):
    if split not in data.splits:
        raise ValueError(f"{split!r} data is not included in this distribution")
    source, _ = data.splits[split]
    start = time.perf_counter()
    hypotheses = []
    for i in range(0, len(source), batch_size):
        # Evaluation never supplies reference tokens to the model.
        generated = np.asarray(model.generate(source[i:i + batch_size]))
        if generated.shape != (len(source[i:i + batch_size]), data.max_decode_steps):
            raise ValueError("Generation returned an unexpected shape")
        hypotheses.extend(decode_text(row, data.target_vocab) for row in generated)
    references = [english for _, english in data.pairs[split]]
    return {"split": split, "n": len(source), **corpus_bleu(hypotheses, references),
            "seconds": time.perf_counter() - start}


def prediction_examples(model, data, split="development", count=10, errors_only=False):
    """Show actual outputs; a reference mismatch still needs semantic inspection."""
    source, _ = data.splits[split]
    examples = []
    for start in range(0, len(source), 64):
        generated = np.asarray(model.generate(source[start:start + 64]))
        for offset, row in enumerate(generated):
            index = start + offset
            german, reference = data.pairs[split][index]
            prediction = decode_text(row, data.target_vocab)
            correct = normalize_text(prediction) == normalize_text(reference)
            if errors_only and correct:
                continue
            examples.append({"index": index, "source": german, "reference": reference,
                             "prediction": prediction, "correct": correct,
                             "source_tokens": len(tokenize(german)),
                             "unknown_tokens": int(np.count_nonzero(source[index] == UNK))})
            if len(examples) == count:
                return examples
    return examples


def _validate_model(model, data, config):
    for component, vocabulary in [(model.encoder, data.source_vocab), (model.decoder, data.target_vocab)]:
        if not isinstance(component.embedding, tf.keras.layers.Embedding):
            raise ValueError("Use the supplied embedding + unidirectional LSTM design")
        if (component.embedding.input_dim != len(vocabulary) or not component.embedding.mask_zero
                or component.embedding.output_dim != config.width or len(component.rnns) != config.num_layers):
            raise ValueError("Saved model layers do not match its configuration")
        if any(not isinstance(rnn, tf.keras.layers.LSTM) or rnn.go_backwards or rnn.units != config.width
               or not rnn.return_state or rnn.dropout != config.dropout or rnn.recurrent_dropout != 0.
               for rnn in component.rnns):
            raise ValueError("Keep the unidirectional LSTM encoder-decoder family")
    if (not all(rnn.return_sequences for rnn in model.decoder.rnns)
            or model.max_decode_steps != data.max_decode_steps):
        raise ValueError("Keep the supplied decoder and generation settings")
    if model.decoder.projection.units != len(data.target_vocab):
        raise ValueError("The output projection must cover the fixed target vocabulary")


def restore_run(data, receipt_path, model_class=None):
    from .layers import TranslationModel
    from .train_funcs import create_model
    receipt_path = Path(receipt_path).resolve()
    receipt = json.loads(receipt_path.read_text())
    config = RunConfig.from_dict(receipt["config"])
    if receipt.get("schema_version") != 1 or receipt.get("dataset_id") != data.dataset_id:
        raise ValueError("Run receipt does not match this dataset/version")
    if (receipt.get("epochs_completed") != config.epochs
            or receipt.get("training_examples") != len(data.splits["train"][0])):
        raise ValueError("Run receipt does not describe a completed run on the fixed training data")
    history = receipt.get("history", [])
    if len(history) != config.epochs or [row["epoch"] for row in history] != list(range(1, config.epochs + 1)):
        raise ValueError("Run history is incomplete")
    if any(not np.isfinite(row["loss"]) or not np.isfinite(row["seconds"])
           or row["seconds"] < 0 for row in history):
        raise ValueError("Run history contains invalid loss/time values")
    elapsed = receipt.get("training_seconds", 0)
    if not np.isfinite(elapsed) or elapsed <= 0 or not np.isclose(elapsed, sum(r["seconds"] for r in history)):
        raise ValueError("Training time does not match the saved history")
    if receipt.get("checkpoint") != "final.weights.h5":
        raise ValueError("Submit the final checkpoint for each declared training duration")
    model = create_model(data, config, model_class or TranslationModel)
    model.load_weights(receipt_path.parent / "final.weights.h5")
    _validate_model(model, data, config)
    return model, config, receipt


def compare_saved_runs(data, run_receipts, split="development", model_class=None,
                       decoder_class=None, shift_fn=None, fixture_path=None):
    checks = run_implementation_checks(model_class, decoder_class, shift_fn, fixture_path)
    errors, runs = [], {}
    for name, path in run_receipts.items():
        try:
            model, config, receipt = restore_run(data, path, model_class)
            runs[name] = {"config": config.to_dict(), "evaluation": evaluate_model(model, data, split),
                          "training_seconds": receipt["training_seconds"], "history": receipt["history"],
                          "epochs_completed": receipt["epochs_completed"],
                          "final_loss": receipt["history"][-1]["loss"]}
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    baseline_valid = ("baseline" in runs and runs["baseline"]["config"] == BASELINE_CONFIG.to_dict())
    if not baseline_valid:
        errors.append("Complete the baseline with the supplied BASELINE_CONFIG")
    controlled_ratios = []
    for name, run in runs.items():
        if name == "baseline":
            continue
        actual = dict(run["config"])
        ratio = actual.pop("teacher_forcing_ratio")
        expected = BASELINE_CONFIG.to_dict()
        expected.pop("teacher_forcing_ratio")
        if actual != expected or ratio not in (0.0, 0.5):
            errors.append(f"{name}: change only teacher_forcing_ratio to 0.5 or 0.0")
        elif ratio not in controlled_ratios:
            controlled_ratios.append(ratio)
    if set(controlled_ratios) != {0.0, 0.5}:
        errors.append("Complete both additional teacher-forcing runs: 0.5 and 0.0")
    return {"schema_version": 1, "evaluation_split": split, "implementation": checks,
            "runs": runs, "baseline_valid": baseline_valid,
            "controlled_ratios": sorted(controlled_ratios, reverse=True),
            "best_run": max(runs, key=lambda name: runs[name]["evaluation"]["bleu"]) if runs else None,
            "errors": errors}


def print_run_summary(summary):
    print("TASK 3 SUMMARY")
    passed = all(check["passed"] for check in summary["implementation"]["checks"])
    print("Implementation checks: " + ("passed" if passed else "see failures below"))
    for check in summary["implementation"]["checks"]:
        if not check["passed"]:
            print(f"  {check['name']}: {check['detail']}")
    print("Evaluation set: " + summary["evaluation_split"])
    print("Teacher forcing | Training (min) | Final loss | Corpus BLEU")
    for run in sorted(summary["runs"].values(), key=lambda r: -r["config"]["teacher_forcing_ratio"]):
        print(f"{run['config']['teacher_forcing_ratio']:15.1f} | {run['training_seconds']/60:14.2f} | "
              f"{run['final_loss']:10.4f} | {run['evaluation']['bleu']:11.2f}")
    if summary["best_run"]:
        print("Highest " + summary["evaluation_split"] + " BLEU: " + summary["best_run"])
        print("BLEU settings: " + summary["runs"][summary["best_run"]]["evaluation"]["signature"])
    for error in summary["errors"]:
        print("Check: " + error)


def save_submission(summary, run_directories, output_dir="task3_outputs"):
    if summary["evaluation_split"] != "development":
        raise ValueError("Use development results, not test results, to prepare a submission")
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    runs = {name: str((Path(folder).resolve() / "run.json").relative_to(root))
            for name, folder in run_directories.items()}
    manifest = {"schema_version": 2, "runs": runs, "analysis_run": summary["best_run"]}
    (root / "submission.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return root / "submission.json"
