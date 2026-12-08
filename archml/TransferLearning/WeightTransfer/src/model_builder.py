import hashlib
import tempfile
from pathlib import Path

import torch
from torch import nn
from torchvision.models import (
    ConvNeXt_Base_Weights,
    ResNet18_Weights,
    convnext_base,
    resnet18,
)


ARCHITECTURES = {
    "resnet18": (resnet18, ResNet18_Weights.IMAGENET1K_V1, "fc"),
    "convnext_base": (convnext_base, ConvNeXt_Base_Weights.IMAGENET1K_V1, "classifier.2"),
}
ARCHITECTURE_NAMES = {"resnet18": "ResNet18", "convnext_base": "ConvNeXt Base"}


def initialize_model(architecture, num_classes, seed=42, pretrained=True):
    build, weights, path = ARCHITECTURES[architecture]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = build(weights=weights if pretrained else None)
    model.set_submodule(path, new_classifier(get_classifier(model, architecture), num_classes, seed))
    return freeze_extractor(model, architecture)


def get_classifier(model, architecture):
    return model.get_submodule(ARCHITECTURES[architecture][2])


def feature_dimension(model, architecture):
    return get_classifier(model, architecture).in_features


def new_classifier(reference, num_classes, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return nn.Linear(reference.in_features, num_classes, dtype=reference.weight.dtype)


def freeze_extractor(model, architecture):
    model.requires_grad_(False)
    get_classifier(model, architecture).requires_grad_(True)
    return model.eval()


def set_classifier(classifier, weight, bias):
    if tuple(weight.shape) != tuple(classifier.weight.shape):
        raise ValueError("Размер обученной матрицы весов не совпадает с классификатором.")
    if classifier.bias is None or tuple(bias.shape) != tuple(classifier.bias.shape):
        raise ValueError("Размер обученного смещения не совпадает с классификатором.")
    with torch.no_grad():
        classifier.weight.copy_(torch.as_tensor(weight))
        classifier.bias.copy_(torch.as_tensor(bias))


def forward_features(model, architecture, images):
    # Leave torchvision in charge of all operations before its final Linear.
    inputs = []
    handle = get_classifier(model, architecture).register_forward_pre_hook(
        lambda _, args: inputs.append(args[0])
    )
    try:
        model(images)
    finally:
        handle.remove()
    return inputs[0]


def move_image_model(model, device):
    return model.to(device=device, memory_format=torch.channels_last)


def extractor_signature(model, architecture):
    classifier_prefix = ARCHITECTURES[architecture][2] + "."
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        if not name.startswith(classifier_prefix):
            digest.update(f"{name}:{value.dtype}:{tuple(value.shape)}\n".encode())
            raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
            digest.update(raw.numpy())
    return digest.hexdigest()


def save_model(path, model, metadata, **experiment):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save({"state_dict": model.state_dict(), "metadata": metadata, **experiment}, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_model(path, expected_metadata=None, model=None):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    metadata = payload.get("metadata")
    if not metadata or "state_dict" not in payload:
        raise ValueError(f"В checkpoint отсутствуют метаданные или веса: {path.name}")
    if expected_metadata is not None and metadata != expected_metadata:
        raise ValueError(f"Checkpoint не соответствует условиям эксперимента: {path.name}")
    architecture = metadata["architecture"]
    if model is None:
        model = initialize_model(architecture, len(metadata["data"]["classes"]), pretrained=False)
    model.load_state_dict(payload.pop("state_dict"))
    return freeze_extractor(model, architecture), payload
