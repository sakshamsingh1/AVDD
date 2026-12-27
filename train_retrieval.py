"""Train one audio-visual retrieval model using released IPC=20 data."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from utils.data_utils import DiffAugment, ParamDiffAug
from utils.retrieval_utils import (
    IPC, NUM_CLASSES, ArcMarginProduct, AudioEncoder, VisualEncoder,
    load_distilled_data, resolve_device, set_seed, write_json,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=NUM_CLASSES, default="VGG_subset")
    parser.add_argument("--syn-data", type=Path, required=True, help="directory containing final audio/image tensor pairs")
    parser.add_argument("--experiment", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--output", type=Path, required=True, help="output retrieval checkpoint (.pt)")
    parser.add_argument("--seed", type=int, default=178645)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default=None, help="e.g. cuda:1 or cpu; default: CUDA when available")
    args = parser.parse_args()
    if args.output.suffix != ".pt" or args.epochs < 1 or args.batch_size < 1:
        parser.error("Use a .pt output and positive epochs/batch-size")
    device = resolve_device(args.device)
    set_seed(args.seed)
    audio, images, labels = load_distilled_data(args.syn_data, args.dataset, args.experiment)
    audio_model, visual_model = AudioEncoder().to(device), VisualEncoder().to(device)
    classifier = ArcMarginProduct(NUM_CLASSES[args.dataset]).to(device)
    optimizer = torch.optim.Adam([
        {"params": audio_model.parameters(), "lr": 1e-3},
        {"params": visual_model.parameters(), "lr": 1e-4},
        {"params": classifier.parameters(), "lr": 1e-4},
    ], betas=(0.9, 0.999), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    audio_loader = DataLoader(TensorDataset(audio, labels), batch_size=args.batch_size, shuffle=True, num_workers=0)
    visual_loader = DataLoader(TensorDataset(images, labels), batch_size=args.batch_size, shuffle=True, num_workers=0)
    augmentation = ParamDiffAug()
    history = []
    for epoch in range(args.epochs):
        classifier.train()
        losses = []
        for model, loader in ((audio_model, audio_loader), (visual_model, visual_loader)):
            model.train()
            total_loss = 0.0
            for inputs, targets in loader:
                inputs, targets = inputs.to(device), targets.to(device)
                inputs = DiffAugment(inputs, "color_crop_cutout_flip_scale_rotate", param=augmentation)
                loss = F.cross_entropy(classifier(model(inputs), targets), targets)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("Non-finite training loss")
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            losses.append(total_loss / len(loader))
        scheduler.step()
        history.append({"epoch": epoch + 1, "audio_loss": losses[0], "visual_loss": losses[1]})
        print("Epoch %02d/%02d audio_loss=%.6f visual_loss=%.6f" % (
            epoch + 1, args.epochs, losses[0], losses[1]), flush=True)
    config = {"dataset": args.dataset, "ipc": IPC, "experiment": args.experiment,
              "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
              "packing_factor": 2, "arc_scale": 3.0, "arc_margin": 0.2,
              "lr_audio": 1e-3, "lr_visual": 1e-4, "lr_classifier": 1e-4,
              "lr_step_epochs": 10, "lr_gamma": 0.1, "weight_decay": 1e-4,
              "torch_version": str(torch.__version__)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format_version": 1, "config": config,
                "audio": {k: v.detach().cpu() for k, v in audio_model.state_dict().items()},
                "visual": {k: v.detach().cpu() for k, v in visual_model.state_dict().items()}}, args.output)
    write_json(args.output.with_suffix(".train.json"), {"config": config, "history": history})
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    main()
