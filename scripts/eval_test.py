"""Avalia no conjunto de teste um checkpoint escolhido pela validação.

Não treina e não escolhe estratégia. A CNN usa 32 pixels e a normalização do
CIFAR-10. A MobileNetV2 e a ResNet18 usam 224 pixels e a normalização do
ImageNet.
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch

from scripts.own_cnn_config import own_cnn_config
from src.data import get_test_loader
from src.evaluate import confusion_matrix_from, evaluate
from src.models.cnn import BaselineCNN
from src.train import resolve_device
from src.transfer import STRATEGIES, MobileNetV2CIFAR
from src.transfer_resnet import ResNet18CIFAR
from src.utils import set_seed

CIFAR10_CLASSES = (
    "avião",
    "automóvel",
    "pássaro",
    "gato",
    "cervo",
    "cachorro",
    "sapo",
    "cavalo",
    "navio",
    "caminhão",
)

CNN_ARCHITECTURES = {
    "cnn_baseline": {"base_width": 32, "depth": 3, "dropout": 0.5, "use_batch_norm": True},
    "cnn_deep": {"base_width": 32, "depth": 4, "dropout": 0.5, "use_batch_norm": True},
    "cnn_wide": {"base_width": 64, "depth": 3, "dropout": 0.5, "use_batch_norm": True},
    "cnn_dropout": {"base_width": 32, "depth": 3, "dropout": 0.2, "use_batch_norm": True},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mede um checkpoint no conjunto de teste do CIFAR-10."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model", choices=("mobilenet", "resnet18", "cnn"), default="mobilenet")
    parser.add_argument("--strategy", choices=STRATEGIES, default="finetune")
    parser.add_argument("--experiment", choices=tuple(CNN_ARCHITECTURES), default="cnn_baseline")
    return parser.parse_args()


def build_model(args: argparse.Namespace) -> tuple[torch.nn.Module, object]:
    if args.model == "mobilenet":
        config = replace(
            own_cnn_config(f"p5_mobilenetv2_{args.strategy}"),
            resize=224,
            normalization="imagenet",
            num_workers=0,
        )
        model = MobileNetV2CIFAR(strategy=args.strategy, pretrained=False)
        return model, config

    if args.model == "resnet18":
        config = replace(
            own_cnn_config(f"p4_resnet18_{args.strategy}"),
            resize=224,
            normalization="imagenet",
            num_workers=0,
        )
        model = ResNet18CIFAR(strategy=args.strategy, pretrained=False)
        return model, config

    config = replace(own_cnn_config(args.experiment), num_workers=0)
    model = BaselineCNN(**CNN_ARCHITECTURES[args.experiment])
    return model, config


def main() -> None:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint não encontrado: {args.checkpoint}")

    model, config = build_model(args)
    set_seed(config.seed)
    device = resolve_device(config.device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)

    result = evaluate(model, get_test_loader(config), device)
    matrix = confusion_matrix_from(result["y_true"], result["y_pred"])
    print("Acurácia de teste:", result["accuracy"])
    print("Perda de teste:", result["loss"])
    print("Matriz de confusão:")
    print(matrix)
    print("Acurácia por classe:")
    for name, row in zip(CIFAR10_CLASSES, matrix, strict=True):
        total = row.sum()
        accuracy = row[CIFAR10_CLASSES.index(name)] / total if total else 0.0
        print(f"  {name}: {accuracy:.4f}")


if __name__ == "__main__":
    main()
