"""Evaluate class-wise A-to-V and V-to-A retrieval from a trained checkpoint."""
import argparse
import json
from pathlib import Path

from utils.retrieval_utils import (
    load_checkpoint, load_test_data, resolve_device, retrieval_distances,
    retrieval_metrics, write_json,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--test-data", type=Path, required=True, help="five-per-class retrieval test subset (.pt)")
    parser.add_argument("--output", type=Path, default=None, help="optional metrics JSON")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    device = resolve_device(args.device)
    audio, visual, config = load_checkpoint(args.checkpoint, device)
    data, _ = load_test_data(args.test_data, config["dataset"])
    distances = retrieval_distances(audio, visual, data, device)
    result = {"config": config, "queries": len(data),
              "metrics": retrieval_metrics(distances, data.tensors[2].numpy())}
    print(json.dumps(result, indent=2))
    if args.output is not None:
        write_json(args.output, result)


if __name__ == "__main__":
    main()
