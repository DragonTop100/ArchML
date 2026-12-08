import random
from pathlib import PurePosixPath

from stable_datasets.images import FMD
from torch import Generator
from torch.utils.data import Dataset
from torchvision import transforms


SPLIT_NAMES = ("train", "val", "test")
IMAGE_SIZE = 224
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


def image_transform():
    return transforms.Compose([
        transforms.Resize(232),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
    ])


class FMDImages(Dataset):
    def __init__(self, dataset, indices, records, transform):
        self.dataset = dataset
        self.indices = tuple(indices)
        self.image_ids = tuple(records[i]["image_id"] for i in self.indices)
        self.labels = tuple(records[i]["label"] for i in self.indices)
        self.transform = transform

    def raw(self, index):
        return self.dataset[self.indices[index]]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        sample = self.raw(index)
        image = self.transform(sample["image"].convert("RGB"))
        return image, self.labels[index], self.image_ids[index]


def load_fmd(data_dir, seed=42):
    data_dir.mkdir(parents=True, exist_ok=True)
    dataset = FMD(
        split="train",
        download_dir=data_dir,
        processed_cache_dir=data_dir / "processed",
    )
    class_names = tuple(dataset.features["label"].names)
    records = list(dataset.remove_columns(["image", "mask"]))
    if len(class_names) != 10 or len(records) != 1000:
        raise ValueError("Ожидается FMD: 1000 изображений и 10 классов.")
    if len({row["image_id"] for row in records}) != len(records):
        raise ValueError("В FMD обнаружены повторяющиеся image_id.")

    ordered = sorted(range(len(records)), key=lambda i: records[i]["image_id"])
    rng = random.Random(seed)
    indices = {split: [] for split in SPLIT_NAMES}
    covered = []
    for label, name in enumerate(class_names):
        groups = [("final", 70, 15, 15)] if name == "foliage" else [
            ("moderate", 35, 8, 7),
            ("object", 35, 7, 8),
        ]
        for group, train_size, val_size, test_size in groups:
            prefix = f"{name}_{group}_"
            images = [
                i for i in ordered
                if records[i]["label"] == label
                and PurePosixPath(records[i]["image_id"]).name.startswith(prefix)
            ]
            if len(images) != train_size + val_size + test_size:
                raise ValueError(f"Неожиданное число файлов {name}/{group}: {len(images)}.")
            rng.shuffle(images)
            val_end = train_size + val_size
            indices["train"].extend(images[:train_size])
            indices["val"].extend(images[train_size:val_end])
            indices["test"].extend(images[val_end:])
            covered.extend(images)
    if sorted(covered) != list(range(len(records))):
        raise ValueError("Разбиение FMD не покрывает датасет ровно один раз.")

    dataset = dataset.remove_columns("mask")
    transform = image_transform()
    splits = {
        split: FMDImages(
            dataset, sorted(items, key=lambda i: records[i]["image_id"]), records, transform
        )
        for split, items in indices.items()
    }
    return splits, class_names


def dataset_metadata(splits, class_names, split_seed):
    return {
        "dataset": "FMD",
        "dataset_version": str(FMD.VERSION),
        "source_checksum": FMD.SOURCE.assets["train"].checksum,
        "split_seed": split_seed,
        "classes": list(class_names),
        "preprocessing": {split: repr(data.transform) for split, data in splits.items()},
        "samples": {
            split: list(zip(data.image_ids, data.labels))
            for split, data in splits.items()
        },
    }


def nested_train_indices(train, counts, seed):
    rng = random.Random(seed)
    by_label = {}
    for index, label in enumerate(train.labels):
        by_label.setdefault(label, []).append(index)
    for members in by_label.values():
        members.sort(key=lambda i: train.image_ids[i])
        rng.shuffle(members)
    if not counts or min(counts) < 1 or max(counts) > min(map(len, by_label.values())):
        raise ValueError("Недопустимый размер подмножества Train.")
    return {
        count: sorted(index for members in by_label.values() for index in members[:count])
        for count in counts
    }


def seeded_generator(seed):
    return Generator().manual_seed(seed)
