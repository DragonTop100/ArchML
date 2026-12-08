import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from .benchmark import METHODS


COLORS = dict(zip(METHODS, (
    "#5f6368", "#168777", "#a05d15", "#365da9", "#99326c", "#643bac",
)))
MARKERS = dict(zip(METHODS, ("s", "s", "^", "o", "D", "x")))


def show_figure(fig, results_dir, filename):
    results_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(results_dir / f"{filename}.png", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_dataset(dataset, class_names, results_dir):
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.2), layout="constrained")
    for label, (ax, name) in enumerate(zip(axes.flat, class_names)):
        sample = dataset.raw(dataset.labels.index(label))
        ax.imshow(sample["image"])
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle("FMD: один пример каждого класса из Train")
    show_figure(fig, results_dir, "fmd_examples")


def plot_training(experiments, names, results_dir):
    for metric, title, scale in (("loss", "Cross-entropy", 1), ("accuracy", "Accuracy, %", 100)):
        fig, axes = plt.subplots(1, len(names), figsize=(12, 4), layout="constrained")
        for ax, (architecture, name) in zip(np.atleast_1d(axes), names.items()):
            history = pd.concat([
                pd.DataFrame(result["history"])
                for (arch, _), result in experiments.items() if arch == architecture
            ])
            for split, color, label in (("train", "#365da9", "Train"), ("val", "#a05d15", "Validation")):
                stats = history.groupby("epoch")[f"{split}_{metric}"].agg(["mean", "std"]).mul(scale)
                ax.plot(stats.index, stats["mean"], color=color, label=label)
                ax.fill_between(stats.index, stats["mean"] - stats["std"],
                                stats["mean"] + stats["std"], color=color, alpha=0.16)
            ax.set(title=name, xlabel="Эпоха", ylabel=title)
            ax.grid(alpha=0.25)
            ax.legend()
        fig.suptitle(f"Обучение исходных моделей: {title} (среднее ± SD)")
        show_figure(fig, results_dir, f"source_{metric}")


def _set_log_errors(values, spread):
    # A log axis has no position for a nonpositive end of an SD interval.
    return np.vstack([np.minimum(spread, values * 0.99), spread])


def plot_comparison(table, specs, results_dir, filename, methods=METHODS):
    directions = table["direction"].unique()
    fig, axes = plt.subplots(len(specs), len(directions), squeeze=False,
                             figsize=(13, 3.2 * len(specs)), layout="constrained")
    for ax_row, (column, label, scale, log) in zip(axes, specs):
        for ax, direction in zip(ax_row, directions):
            scores = (
                table.loc[table["direction"].eq(direction)]
                .groupby("method")[column].agg(["mean", "std"]).reindex(methods).dropna(subset="mean")
            ) * scale
            values, spread = scores["mean"].to_numpy(), scores["std"].fillna(0).to_numpy()
            y = np.arange(len(scores))
            if log:
                ax.set_xscale("log")
            ax.barh(y, values, height=0.58, color=[COLORS[method] for method in scores.index])
            errors = _set_log_errors(values, spread) if log else spread
            ax.errorbar(values, y, xerr=errors, fmt="none", ecolor="#222222", capsize=3)
            for value, error, height in zip(values, spread, y):
                position = value + error
                ax.annotate(f"{value:.3g}", (position, height), xytext=(5, 0),
                            textcoords="offset points", va="center")
            ax.set(yticks=y, yticklabels=scores.index, xlabel=label, title=direction)
            ax.invert_yaxis()
            ax.margins(x=0.21)
            ax.grid(axis="x", alpha=0.23)
            ax.set_axisbelow(True)
    show_figure(fig, results_dir, filename)


def plot_transfer_time(table, methods, results_dir):
    directions = table["direction"].unique()
    fig, axes = plt.subplots(1, len(directions), figsize=(12, 3.5), layout="constrained")
    for ax, direction in zip(np.atleast_1d(axes), directions):
        data = table.loc[table["direction"].eq(direction)]
        for column, label, offset, color in (
            ("total_time", "Полное время", -0.13, "#365da9"),
            ("ready_time", "Готовые признаки", 0.13, "#a05d15"),
        ):
            stats = data.groupby("method")[column].agg(["mean", "std"]).loc[list(methods)]
            values = stats["mean"].to_numpy()
            spread = stats["std"].fillna(0).to_numpy()
            ax.errorbar(values, np.arange(len(methods)) + offset, fmt="o", capsize=3, color=color,
                        xerr=_set_log_errors(values, spread), label=label)
        ax.set(xscale="log", xlabel="Время, с", yticks=np.arange(len(methods)),
               yticklabels=methods, title=direction)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.25)
        ax.legend()
    fig.suptitle("Среднее время переноса ± SD при выбранном λ")
    show_figure(fig, results_dir, "transfer_time_ready_vs_total")


def plot_sweep(table, x, y, methods, labels, results_dir, filename, xlog=False, ylog=False):
    directions = table["direction"].unique()
    fig, axes = plt.subplots(1, len(directions), figsize=(13, 4.5), layout="constrained")
    for ax, direction in zip(np.atleast_1d(axes), directions):
        direction_table = table.loc[table["direction"].eq(direction)]
        for method in methods:
            data = direction_table.loc[direction_table["method"].eq(method)]
            stats = data.groupby(x)[y].agg(["mean", "std"])
            factor = 100 if y == "accuracy" else 1
            values = stats["mean"].to_numpy() * factor
            spread = stats["std"].fillna(0).to_numpy() * factor
            errors = _set_log_errors(values, spread) if ylog else spread
            ax.errorbar(stats.index, values, yerr=errors, capsize=3,
                        marker=MARKERS[method], color=COLORS[method],
                        linestyle="--" if method == "LWT-Logits" else "-", label=method)
        x_values = sorted(direction_table[x].unique())
        ax.set(xlabel=labels[0], ylabel=labels[1], title=direction,
               xscale="log" if xlog else "linear", yscale="log" if ylog else "linear")
        ax.set_xticks(x_values, [f"{value:g}" for value in x_values])
        ax.minorticks_off()
        ax.grid(alpha=0.23)
        ax.legend()
    show_figure(fig, results_dir, filename)


def plot_confusions(labels, predictions, class_names, title, results_dir, filename):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), layout="constrained")
    for ax, (method, output) in zip(axes.flat, predictions.items()):
        matrix = confusion_matrix(labels, output.argmax(axis=1), labels=range(len(class_names)))
        image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.sum(axis=1).max())
        ax.set(title=method, xlabel="Предсказание", ylabel="Истинный класс")
        ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
        ax.set_yticks(range(len(class_names)), class_names)
        for row, col in np.ndindex(matrix.shape):
            ax.text(col, row, matrix[row, col], ha="center", va="center", fontsize=8,
                    color="white" if matrix[row, col] > image.norm.vmax / 2 else "#222222")
    fig.colorbar(image, ax=axes, shrink=0.72, label="Изображений")
    fig.suptitle(title)
    show_figure(fig, results_dir, filename)


def plot_predictions(dataset, output, class_names, title, results_dir, filename, examples=3):
    labels = np.asarray(dataset.labels)
    prediction = output.argmax(axis=1)
    probability = np.exp(output - output.max(axis=1, keepdims=True))
    confidence = probability.max(axis=1) / probability.sum(axis=1)
    fig, axes = plt.subplots(2, examples, squeeze=False, figsize=(12, 8), layout="constrained")
    correct = prediction == labels
    for axs, mask, label in ((axes[0], correct, "Верно"), (axes[1], ~correct, "Ошибка")):
        for ax in axs:
            ax.axis("off")
        for ax, index in zip(axs, np.flatnonzero(mask)[:examples]):
            sample = dataset.raw(int(index))
            ax.imshow(sample["image"])
            ax.set_title(
                f"{label}: {class_names[prediction[index]]} ({confidence[index]:.1%})\n"
                f"Истинный класс: {class_names[labels[index]]}"
            )
        if not mask.any():
            axs[0].text(0.5, 0.5, f"{label}: нет примеров", ha="center", va="center")
    fig.suptitle(title)
    show_figure(fig, results_dir, filename)
