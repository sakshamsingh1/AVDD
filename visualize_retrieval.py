"""Plot a query and its top-5 cross-modal retrieval results."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from utils.retrieval_utils import (
    IMAGE_MEAN, IMAGE_STD, load_checkpoint, load_test_data, ranked_indices,
    resolve_device, retrieval_distances,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--test-data", type=Path, required=True)
    parser.add_argument("--direction", choices=("a2v", "v2a"), required=True)
    parser.add_argument("--query-index", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True, help="output figure (.png)")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    device = resolve_device(args.device)
    audio_model, visual_model, config = load_checkpoint(args.checkpoint, device)
    data, class_names = load_test_data(args.test_data, config["dataset"])
    if not 0 <= args.query_index < len(data) or args.output.suffix.lower() != ".png":
        parser.error("Use an in-range query-index and a .png output")
    distances = retrieval_distances(audio_model, visual_model, data, device)
    order = ranked_indices(distances, args.direction)[args.query_index, :5]
    audio, images, labels = data.tensors
    images = (images * torch.tensor(IMAGE_STD).view(1, 3, 1, 1)
              + torch.tensor(IMAGE_MEAN).view(1, 3, 1, 1)).clamp(0, 1)
    figure, axes = plt.subplots(1, 6, figsize=(18, 3.5))
    for position, index in enumerate([args.query_index] + order.tolist()):
        show_image = (args.direction == "a2v" and position > 0) or (args.direction == "v2a" and position == 0)
        axis = axes[position]
        if show_image:
            axis.imshow(images[index].permute(1, 2, 0).numpy())
        else:
            axis.imshow(audio[index, 0].numpy(), origin="lower", aspect="auto", cmap="magma")
        label = int(labels[index])
        name = class_names[label] if class_names is not None else "class %d" % label
        title = "Query" if position == 0 else "Top %d" % position
        axis.set_title("%s | #%d\n%s" % (title, index, name), fontsize=9,
                       color="black" if position == 0 else ("green" if label == int(labels[args.query_index]) else "red"))
        axis.set_xticks([])
        axis.set_yticks([])
    figure.suptitle("Audio to visual" if args.direction == "a2v" else "Visual to audio (log-mel spectrograms)")
    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=160, bbox_inches="tight")
    plt.close(figure)
    print("Saved", args.output)


if __name__ == "__main__":
    main()
