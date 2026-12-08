from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, RidgeClassifier

from ..features import check_alignment, timer
from ..model_builder import set_classifier


LWT_METHODS = ("LWT-OLS", "LWT-Ridge", "LWT-Logits")
RIDGE_CLASSIFIER = "Ridge Classifier"
RIDGE_SOLVER = "cholesky"


@dataclass
class LinearFit:
    preparation_time: float
    alignment_time: float
    weight_transfer_time: float
    mapping: np.ndarray | None = None
    offset: np.ndarray | None = None

    @property
    def ready_time(self):
        return self.preparation_time + self.alignment_time + self.weight_transfer_time


def _linear_parameters(classifier):
    return (
        classifier.weight.detach().cpu().numpy().astype(np.float64),
        classifier.bias.detach().cpu().numpy().astype(np.float64),
    )


def _feature_matrix(batch):
    return batch.values.numpy().astype(np.float64)


def linear_transfer(teacher, student, *, teacher_features, student_features,
                    method="LWT-Ridge", alpha=None):
    start = timer()
    check_alignment(teacher_features, student_features)
    if method not in LWT_METHODS:
        raise ValueError(f"Неизвестный метод линейного переноса: {method}.")
    if teacher.in_features != teacher_features.values.shape[1]:
        raise ValueError("Размер признаков не соответствует классификатору Teacher.")
    if student.in_features != student_features.values.shape[1]:
        raise ValueError("Размер признаков не соответствует классификатору Student.")
    if teacher.out_features != student.out_features:
        raise ValueError("Teacher и Student должны предсказывать одни и те же классы.")
    if method != "LWT-OLS" and (alpha is None or not np.isfinite(alpha) or alpha <= 0):
        raise ValueError("Для Ridge требуется конечное положительное значение λ.")

    x_student = _feature_matrix(student_features)
    y_teacher = _feature_matrix(teacher_features)
    teacher_weight, teacher_bias = _linear_parameters(teacher)
    if method == "LWT-Logits":
        y_teacher = y_teacher @ teacher_weight.T + teacher_bias
    if method == "LWT-OLS":
        regressor = LinearRegression(fit_intercept=True)
    else:
        regressor = Ridge(alpha=alpha, fit_intercept=True, solver=RIDGE_SOLVER)
    fit_start = timer()
    regressor.fit(x_student, y_teacher)
    install_start = timer()

    if method == "LWT-Logits":
        mapping, offset = None, None
        weight, bias = regressor.coef_, regressor.intercept_
    else:
        mapping, offset = regressor.coef_, regressor.intercept_
        weight = teacher_weight @ mapping
        bias = teacher_weight @ offset + teacher_bias
    set_classifier(student, weight, bias)
    return LinearFit(
        fit_start - start, install_start - fit_start, timer() - install_start, mapping, offset
    )


def fit_ridge_classifier(student, features, alpha):
    start = timer()
    inputs = _feature_matrix(features)
    regressor = RidgeClassifier(alpha=alpha, fit_intercept=True, solver=RIDGE_SOLVER)
    fit_start = timer()
    regressor.fit(inputs, features.labels.numpy())
    install_start = timer()
    if list(regressor.classes_) != list(range(student.out_features)):
        raise ValueError("Ridge Classifier требует примеры всех классов в Train.")
    set_classifier(student, regressor.coef_, regressor.intercept_)
    return LinearFit(fit_start - start, install_start - fit_start, timer() - install_start)
