from copy import deepcopy

import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .dataset import seeded_generator
from .features import image_batch, timer
from .model_builder import (
    ARCHITECTURES,
    freeze_extractor,
    get_classifier,
    load_model,
    move_image_model,
    new_classifier,
    save_model,
)


def training_metadata(architecture, data, device, seed, batch_size, workers, training):
    _, weights, classifier_path = ARCHITECTURES[architecture]
    device = torch.device(device)
    return {
        "protocol": 1,
        "architecture": architecture,
        "classifier_path": classifier_path,
        "initial_weights": str(weights),
        "data": data,
        "seed": seed,
        "batch_size": batch_size,
        "workers": workers,
        "training": dict(training),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "cpu_threads": torch.get_num_threads(),
        "float32_matmul": torch.get_float32_matmul_precision(),
    }


def train_classifier(classifier, dataloaders, device, *, model=None, num_epochs=25,
                     learning_rate=0.001, momentum=0.9, step_size=10, gamma=0.5):
    if num_epochs < 1:
        raise ValueError("Нужна хотя бы одна эпоха обучения.")
    start = timer(device)
    if model is not None:
        model.eval()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(classifier.parameters(), lr=learning_rate, momentum=momentum)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    history = []
    best_accuracy = -1.0
    for epoch in range(1, num_epochs + 1):
        row = {"epoch": epoch}
        for phase in ("train", "val"):
            training = phase == "train"
            classifier.train(training)
            forward = model if model is not None else classifier
            loss_sum = torch.zeros((), device=device)
            correct = torch.zeros((), dtype=torch.long, device=device)
            count = 0
            with torch.set_grad_enabled(training):
                for inputs, labels, *_ in dataloaders[phase]:
                    inputs = image_batch(inputs, device) if model is not None else inputs.to(device)
                    labels = labels.to(device, non_blocking=True)
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                    outputs = forward(inputs)
                    loss = criterion(outputs, labels)
                    if training:
                        loss.backward()
                        optimizer.step()
                    loss_sum += loss.detach() * len(labels)
                    correct += (outputs.argmax(dim=1) == labels).sum()
                    count += len(labels)
            row[f"{phase}_loss"] = loss_sum.item() / count
            row[f"{phase}_accuracy"] = correct.item() / count
        scheduler.step()
        history.append(row)
        # A tie keeps the earliest epoch.
        if row["val_accuracy"] > best_accuracy:
            best_accuracy = row["val_accuracy"]
            best_state = deepcopy(classifier.state_dict())
            best_epoch = epoch
    classifier.load_state_dict(best_state)
    classifier.eval()
    return {
        "history": history, "best_epoch": best_epoch,
        "val_accuracy": best_accuracy, "training_time": timer(device) - start,
    }


def train_model(model, architecture, dataloaders, device, **training):
    freeze_extractor(model, architecture)
    return train_classifier(
        get_classifier(model, architecture), dataloaders, device, model=model, **training
    )


def train_or_load_teacher(model, architecture, splits, path, metadata, device, *,
                          seed, batch_size, workers, training, force=False):
    if path.exists() and not force:
        try:
            _, experiment = load_model(path, metadata, model=model)
        except ValueError as error:
            print(error, "Будет обучена новая модель.", flush=True)
        else:
            return deepcopy(get_classifier(model, architecture)).cpu(), experiment, True

    reference = get_classifier(model, architecture)
    model.set_submodule(
        metadata["classifier_path"], new_classifier(reference, reference.out_features, seed)
    )
    loaders = {
        split: DataLoader(
            splits[split], batch_size=batch_size, shuffle=split == "train",
            num_workers=workers, pin_memory=torch.device(device).type == "cuda",
            persistent_workers=workers > 0, generator=seeded_generator(seed),
        )
        for split in ("train", "val")
    }
    move_image_model(model, device)
    try:
        experiment = train_model(model, architecture, loaders, device, **training)
    finally:
        move_image_model(model, "cpu")
    save_model(path, model, metadata, **experiment)
    return deepcopy(get_classifier(model, architecture)).cpu(), experiment, False


def train_cached(reference, train, val, seed, batch_size, **training):
    classifier = new_classifier(reference, reference.out_features, seed)
    loaders = {
        split: DataLoader(
            TensorDataset(batch.values, batch.labels),
            batch_size=batch_size, shuffle=split == "train", generator=seeded_generator(seed),
        )
        for split, batch in (("train", train), ("val", val))
    }
    experiment = train_classifier(classifier, loaders, "cpu", **training)
    return classifier, experiment
