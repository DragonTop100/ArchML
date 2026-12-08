from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error

from .features import check_alignment, image_batch, measure_subset_extraction, timer
from .methods.base import TransferMethod
from .methods.linear_transfer import (
    LWT_METHODS,
    RIDGE_CLASSIFIER,
    RIDGE_SOLVER,
    LinearFit,
    fit_ridge_classifier,
    linear_transfer,
)
from .model_builder import get_classifier, move_image_model, new_classifier, save_model
from .train import train_cached


TRANSFER_LEARNING = "Transfer Learning"
CACHED_TRANSFER_LEARNING = "Cached Transfer Learning"
METHODS = (TRANSFER_LEARNING, CACHED_TRANSFER_LEARNING, RIDGE_CLASSIFIER, *LWT_METHODS)


@dataclass
class Candidate:
    classifier: torch.nn.Linear
    metrics: dict
    fit: LinearFit | None = None


@torch.inference_mode()
def logits(classifier, batch):
    return classifier(batch.values).numpy()


def classification_metrics(labels, output):
    prediction = output.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(labels, prediction)),
        "macro_f1": float(f1_score(
            labels, prediction, labels=np.arange(output.shape[1]), average="macro", zero_division=0
        )),
    }


def _fit_metrics(fit, feature_time):
    return {
        "feature_time": feature_time,
        "preparation_time": fit.preparation_time,
        "alignment_time": fit.alignment_time,
        "weight_transfer_time": fit.weight_transfer_time,
        "ready_time": fit.ready_time,
        "total_time": feature_time + fit.ready_time,
    }


def tune_linear_methods(teacher, reference, teacher_train, student_train, student_val,
                        alphas, seed, transfer: TransferMethod[..., LinearFit] = linear_transfer):
    """Fit on Train, score on Validation, and keep the first best candidate per method."""
    best, rows = {}, []
    for method in (*LWT_METHODS, RIDGE_CLASSIFIER):
        method_alphas = [None] if method == "LWT-OLS" else sorted(alphas)
        for alpha in method_alphas:
            student = new_classifier(reference, reference.out_features, seed)
            feature_time = student_train.seconds
            if method == RIDGE_CLASSIFIER:
                fit = fit_ridge_classifier(student, student_train, alpha)
            else:
                fit = transfer(
                    teacher, student,
                    teacher_features=teacher_train, student_features=student_train,
                    method=method, alpha=alpha,
                )
                feature_time += teacher_train.seconds
            val_start = timer()
            scores = classification_metrics(student_val.labels, logits(student, student_val))
            row = {
                "method": method, "alpha": alpha,
                **scores, **_fit_metrics(fit, feature_time),
                "validation_scoring_time": timer() - val_start,
            }
            rows.append(row)
            if method not in best or scores["accuracy"] > best[method].metrics["accuracy"]:
                best[method] = Candidate(student, row, fit)
    return best, rows


def cached_baseline(reference, train, val, seed, batch_size, training):
    student, experiment = train_cached(reference, train, val, seed, batch_size, **training)
    ready_time = experiment["training_time"]
    feature_time = train.seconds + val.seconds
    return Candidate(student, {
        "method": CACHED_TRANSFER_LEARNING,
        **classification_metrics(val.labels, logits(student, val)),
        "feature_time": feature_time, "ready_time": ready_time,
        "total_time": feature_time + ready_time,
    })


def ordinary_baseline(classifier, experiment, val):
    return Candidate(classifier, {
        "method": TRANSFER_LEARNING,
        **classification_metrics(val.labels, logits(classifier, val)),
        "total_time": experiment["training_time"],
    })


def full_direction(teacher_arch, student_arch, models, teachers, experiments, features,
                   seeds, alphas, batch_size, training):
    reference = get_classifier(models[student_arch], student_arch)
    teacher_train = features[teacher_arch]["train"]
    student_train, student_val = features[student_arch]["train"], features[student_arch]["val"]
    candidates, grid = {}, []
    for seed in seeds:
        best, rows = tune_linear_methods(
            teachers[teacher_arch, seed], reference,
            teacher_train, student_train, student_val, alphas, seed,
        )
        best[CACHED_TRANSFER_LEARNING] = cached_baseline(
            reference, student_train, student_val, seed, batch_size, training
        )
        best[TRANSFER_LEARNING] = ordinary_baseline(
            teachers[student_arch, seed], experiments[student_arch, seed], student_val
        )
        candidates[teacher_arch, student_arch, seed] = best
        grid.extend({"teacher": teacher_arch, "student": student_arch, "seed": seed, **row}
                    for row in rows)
    return candidates, pd.DataFrame(grid)


def measure_learning_curve_extraction(models, train, full_features, nested, device,
                                      batch_size, workers):
    timings = {}
    for architecture, model in models.items():
        move_image_model(model, device)
        measured = {tuple(range(len(train))): full_features[architecture]["train"].seconds}
        try:
            for seed, subsets in nested.items():
                for count, indices in subsets.items():
                    key = tuple(indices)
                    if key not in measured:
                        measured[key] = measure_subset_extraction(
                            model, architecture, train, indices, device, batch_size, workers
                        )
                    timings[architecture, seed, count] = measured[key]
        finally:
            move_image_model(model, "cpu")
    return timings


def learning_curve(models, features, teachers, directions, nested, timings, full,
                   alphas, batch_size, training):
    rows = []
    for teacher_arch, student_arch in directions:
        reference = get_classifier(models[student_arch], student_arch)
        student_val = features[student_arch]["val"]
        for seed, subsets in nested.items():
            for count, indices in subsets.items():
                if len(indices) == len(features[student_arch]["train"].image_ids):
                    best = full[teacher_arch, student_arch, seed]
                else:
                    teacher_train = features[teacher_arch]["train"].select(
                        indices, timings[teacher_arch, seed, count]
                    )
                    student_train = features[student_arch]["train"].select(
                        indices, timings[student_arch, seed, count]
                    )
                    best, _ = tune_linear_methods(
                        teachers[teacher_arch, seed], reference,
                        teacher_train, student_train, student_val, alphas, seed,
                    )
                    best[CACHED_TRANSFER_LEARNING] = cached_baseline(
                        reference, student_train, student_val, seed, batch_size, training
                    )
                rows.extend({
                    "teacher": teacher_arch, "student": student_arch,
                    "seed": seed, "per_class": count, "images": len(indices),
                    **candidate.metrics,
                } for method, candidate in best.items() if method != TRANSFER_LEARNING)
    return pd.DataFrame(rows)


def save_best_transfers(models, full, directions, seeds, checkpoint_dir, data_metadata,
                        teacher_metadata, batch_size):
    rows = []
    for teacher_arch, student_arch in directions:
        model = models[student_arch]
        reference = get_classifier(model, student_arch)
        original = {name: value.clone() for name, value in reference.state_dict().items()}
        try:
            for method in LWT_METHODS:
                seed = min(seeds, key=lambda seed: (
                    -full[teacher_arch, student_arch, seed][method].metrics["accuracy"], seed
                ))
                best = full[teacher_arch, student_arch, seed][method]
                reference.load_state_dict(best.classifier.state_dict())
                filename = f"{teacher_arch}_to_{student_arch}_{method.lower().replace('-', '_')}.pth"
                save_model(checkpoint_dir / filename, model, {
                    "architecture": student_arch, "teacher": teacher_arch, "method": method,
                    "alpha": best.metrics["alpha"], "solver": None if method == "LWT-OLS" else RIDGE_SOLVER,
                    "data": data_metadata, "seed": seed, "batch_size": batch_size,
                    "teacher_experiment": teacher_metadata[teacher_arch, seed],
                }, validation=best.metrics)
                rows.append({
                    "teacher": teacher_arch, "student": student_arch, "method": method,
                    "seed": seed, "alpha": best.metrics["alpha"],
                    "val_accuracy": best.metrics["accuracy"], "checkpoint": filename,
                })
        finally:
            reference.load_state_dict(original)
    return pd.DataFrame(rows)


@torch.inference_mode()
def inference_latency(model, inputs, device, repeats=20, warmup=5):
    model.eval()
    inputs = image_batch(inputs, device)
    for _ in range(warmup):
        model(inputs)
    elapsed = 0.0
    for _ in range(repeats):
        start = timer(device)
        model(inputs)
        elapsed += timer(device) - start
    return 1000 * elapsed / (repeats * len(inputs))


def evaluate_direction(teacher_arch, student_arch, seeds, models, teachers, full,
                       features, inference_input, device):
    teacher_test = features[teacher_arch]["test"]
    student_test = features[student_arch]["test"]
    check_alignment(teacher_test, student_test)
    model = models[student_arch]
    reference = get_classifier(model, student_arch)
    original = {name: value.clone() for name, value in reference.state_dict().items()}
    rows, predictions = [], {}
    move_image_model(model, device)
    try:
        for seed in seeds:
            teacher_output = logits(teachers[teacher_arch, seed], teacher_test)
            teacher_pred = teacher_output.argmax(axis=1)
            teacher_scores = classification_metrics(teacher_test.labels, teacher_output)
            candidates = full[teacher_arch, student_arch, seed]
            for method in METHODS:
                candidate = candidates[method]
                output = logits(candidate.classifier, student_test)
                scores = classification_metrics(student_test.labels, output)
                predictions[teacher_arch, student_arch, seed, method] = output
                reference.load_state_dict(candidate.classifier.state_dict())
                row = {
                    **candidate.metrics, **scores,
                    "teacher": teacher_arch, "student": student_arch, "seed": seed,
                    "val_accuracy": candidate.metrics["accuracy"],
                    "teacher_accuracy": teacher_scores["accuracy"],
                    "teacher_macro_f1": teacher_scores["macro_f1"],
                    "accuracy_retention": 100 * scores["accuracy"] / teacher_scores["accuracy"]
                    if teacher_scores["accuracy"] else np.nan,
                    "accuracy_difference": 100 * (scores["accuracy"] - teacher_scores["accuracy"]),
                    "agreement": np.mean(teacher_pred == output.argmax(axis=1)),
                    "logit_mse": mean_squared_error(teacher_output, output),
                    "inference_ms": inference_latency(model, inference_input, device),
                }
                if candidate.fit is not None and candidate.fit.mapping is not None:
                    aligned = student_test.values.numpy() @ candidate.fit.mapping.T + candidate.fit.offset
                    row["feature_mse"] = mean_squared_error(teacher_test.values.numpy(), aligned)
                if method in LWT_METHODS:
                    row["speedup_ordinary"] = candidates[TRANSFER_LEARNING].metrics["total_time"] / row["total_time"]
                    row["speedup_cached"] = candidates[CACHED_TRANSFER_LEARNING].metrics["ready_time"] / row["ready_time"]
                rows.append(row)
    finally:
        move_image_model(model, "cpu")
        reference.load_state_dict(original)
    return pd.DataFrame(rows), predictions
