"""IPC=20 audio-visual retrieval with the existing AVDD ConvNet backbones."""
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from nets.audio_net import ConvNet
from nets.vision_net import ConvNet_v, get_default_convnet_setting
from utils.data_utils import number_sign_augment

NUM_CLASSES = {"VGG_subset": 10, "AVE": 28, "VGG": 309, "Music_21": 21}
IMAGE_MEAN = (0.425, 0.396, 0.370)
IMAGE_STD = (0.229, 0.224, 0.221)
IPC = 20


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(device):
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


class AudioEncoder(ConvNet):
    def __init__(self):
        super().__init__(channel=1, im_size=(128, 56))
        self.dense = nn.Linear(128 * 7 * 7, 128)

    def forward(self, x):
        return self.dense(F.relu(self.features(x).flatten(1)))


class VisualEncoder(ConvNet_v):
    def __init__(self):
        # Reuse the feature builder without allocating the classification-only
        # sample_layer: that unused layer also changes the initialization RNG.
        nn.Module.__init__(self)
        width, depth, activation, normalization, pooling = get_default_convnet_setting()
        self.features, _ = self._make_layers(
            3, width, depth, normalization, activation, pooling, (224, 224)
        )
        self.dense = nn.Linear(128 * 7 * 7, 128)

    def forward(self, x):
        return self.dense(F.relu(self.features(x).flatten(1)))


class ArcMarginProduct(nn.Module):
    """Shared class weights; s=3 and m=0.2 follow the paper's Appendix E."""
    def __init__(self, num_classes):
        super().__init__()
        self.register_buffer("scale", torch.tensor(3.0))
        self.register_buffer("margin", torch.tensor(0.2))
        self.weight = nn.Parameter(torch.empty(num_classes, 128))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, features, labels):
        cosine = F.linear(F.normalize(features), F.normalize(self.weight))
        sine = (1.0 - cosine.square()).clamp_min(0.0).sqrt()
        phi = cosine * self.margin.cos() - sine * self.margin.sin()
        one_hot = F.one_hot(labels, self.weight.shape[0]).to(cosine.dtype)
        return (one_hot * phi + (1.0 - one_hot) * cosine) * self.scale


def load_tensor(path):
    return torch.load(Path(path), map_location="cpu", weights_only=True)


def _check_modalities(audio, images, count):
    for value, shape, name in (
        (audio, (count, 1, 128, 56), "audio"),
        (images, (count, 3, 224, 224), "images"),
    ):
        if not torch.is_tensor(value) or tuple(value.shape) != shape:
            raise ValueError("Expected %s tensor with shape %s" % (name, shape))
        if not bool(torch.isfinite(value).all()):
            raise ValueError("Non-finite %s input" % name)


def load_distilled_data(directory, dataset, experiment):
    """Read final released tensor pairs; decode the paper's factor-two packing."""
    directory = Path(directory)
    values = []
    for modality in ("audSyn", "imgSyn"):
        stem = "exp_%d_%s_5000" % (experiment, modality)
        paths = [directory / (stem + suffix) for suffix in (".pt", ".pth")]
        existing = [path for path in paths if path.is_file()]
        if len(existing) != 1:
            raise ValueError("Expected exactly one .pt or .pth input for " + stem)
        value = load_tensor(existing[0])
        if not torch.is_tensor(value):
            raise ValueError("Distilled files must contain tensors")
        values.append(value.detach().float())
    count = NUM_CLASSES[dataset] * IPC
    _check_modalities(*values, count)
    labels = torch.arange(NUM_CLASSES[dataset]).repeat_interleave(IPC)
    audio, images = (number_sign_augment(value) for value in values)
    return audio, images, labels.repeat(4)


def load_test_data(path, dataset):
    data = load_tensor(path)
    count = NUM_CLASSES[dataset] * 5
    audio, images = data["audio_test"], data["images_test"]
    _check_modalities(audio, images, count)
    labels = data["labels_test"]
    if labels.ndim != 1 or labels.numel() != count:
        raise ValueError("Expected one test label per sample")
    if not torch.equal(labels, labels.long().to(labels.dtype)):
        raise ValueError("Test labels must be integers")
    labels = labels.long()
    classes, counts = labels.unique(sorted=True, return_counts=True)
    if not torch.equal(classes, torch.arange(NUM_CLASSES[dataset])) or not bool((counts == 5).all()):
        raise ValueError("Retrieval data must contain exactly five samples per class")
    images = images.detach().float() / 255.0
    mean = images.new_tensor(IMAGE_MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(IMAGE_STD).view(1, 3, 1, 1)
    images = (images - mean) / std
    return TensorDataset(audio.detach().float(), images, labels), data.get("classes")


def load_checkpoint(path, device):
    checkpoint = load_tensor(path)
    config = checkpoint["config"]
    if checkpoint.get("format_version") != 1 or config["ipc"] != IPC:
        raise ValueError("Unsupported retrieval checkpoint")
    if config["dataset"] not in NUM_CLASSES:
        raise ValueError("Unknown checkpoint dataset")
    audio, visual = AudioEncoder(), VisualEncoder()
    audio.load_state_dict(checkpoint["audio"])
    visual.load_state_dict(checkpoint["visual"])
    return audio.to(device), visual.to(device), config


@torch.no_grad()
def retrieval_distances(audio_model, visual_model, data, device):
    audio_model.eval()
    visual_model.eval()
    audio_features, visual_features = [], []
    for audio, images, _ in DataLoader(data, batch_size=32, shuffle=False, num_workers=0):
        audio_features.append(F.normalize(audio_model(audio.to(device)), dim=-1))
        visual_features.append(F.normalize(visual_model(images.to(device)), dim=-1))
    distances = 1.0 - torch.cat(audio_features) @ torch.cat(visual_features).T
    if not bool(torch.isfinite(distances).all()):
        raise ValueError("Non-finite retrieval distances")
    return distances.cpu().numpy()


def ranked_indices(distances, direction):
    if direction not in ("a2v", "v2a"):
        raise ValueError("Direction must be a2v or v2a")
    return np.argsort(distances if direction == "a2v" else distances.T, axis=1)


def retrieval_metrics(distances, labels):
    labels = np.asarray(labels)
    if distances.shape != (len(labels), len(labels)) or not np.isfinite(distances).all():
        raise ValueError("Expected a finite, square cross-modal distance matrix")
    results = {}
    for direction in ("a2v", "v2a"):
        order = ranked_indices(distances, direction)
        matches = labels[order] == labels[:, None]
        ranks = matches.argmax(axis=1) + 1  # first same-class result, one-based
        results[direction] = {
            "R@1": float(np.mean(ranks <= 1) * 100),
            "R@5": float(np.mean(ranks <= 5) * 100),
            "MedR": float(np.median(ranks)),
        }
    return results


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")
