from dataclasses import dataclass
from time import perf_counter

import torch
from torch.utils.data import DataLoader, Subset

from .model_builder import extractor_signature, forward_features, move_image_model


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def timer(device="cpu"):
    synchronize(device)
    return perf_counter()


def image_batch(images, device):
    return images.to(device=device, memory_format=torch.channels_last, non_blocking=True)


@dataclass(frozen=True)
class FeatureBatch:
    values: torch.Tensor
    labels: torch.Tensor
    image_ids: tuple
    seconds: float

    def select(self, indices, seconds):
        rows = list(indices)
        return FeatureBatch(
            self.values[rows], self.labels[rows],
            tuple(self.image_ids[i] for i in rows),
            seconds,
        )


def extract_features(model, architecture, loader, device):
    model.eval()
    values, labels, image_ids = [], [], []
    start = timer(device)
    with torch.inference_mode():
        for images, targets, ids in loader:
            vectors = forward_features(model, architecture, image_batch(images, device))
            values.append(vectors.cpu())
            labels.append(targets)
            image_ids.extend(ids)
    # Concatenate outside inference_mode so these tensors can be used to train a Linear.
    values = torch.cat(values)
    labels = torch.cat(labels)
    return FeatureBatch(values, labels, tuple(image_ids), timer(device) - start)


def extract_splits(model, architecture, splits, cache, source, device, batch_size, workers):
    signature = extractor_signature(model, architecture)
    result = {}
    for split, dataset in splits.items():
        key = (
            architecture, signature, source, repr(dataset.transform),
            dataset.image_ids, dataset.labels, str(device), batch_size, workers,
        )
        if key not in cache:
            loader = DataLoader(
                dataset, batch_size=batch_size, num_workers=workers,
                pin_memory=torch.device(device).type == "cuda",
            )
            cache[key] = extract_features(model, architecture, loader, device)
        result[split] = cache[key]
    return result


def collect_image_features(models, splits, cache, source, device, batch_size, workers):
    features = {}
    for architecture, model in models.items():
        move_image_model(model, device)
        try:
            features[architecture] = extract_splits(
                model, architecture, splits, cache, source, device, batch_size, workers
            )
        finally:
            move_image_model(model, "cpu")
    return features


def measure_subset_extraction(model, architecture, dataset, indices, device, batch_size, workers):
    loader = DataLoader(
        Subset(dataset, indices), batch_size=batch_size, num_workers=workers,
        pin_memory=torch.device(device).type == "cuda",
    )
    return extract_features(model, architecture, loader, device).seconds


def check_alignment(teacher, student):
    if teacher.image_ids != student.image_ids or not torch.equal(teacher.labels, student.labels):
        raise ValueError("Признаки Teacher и Student должны совпадать по порядку, ID и меткам.")
