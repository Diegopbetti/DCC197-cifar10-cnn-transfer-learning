"""Testa formato da saída e parâmetros treináveis da ResNet18, sem baixar pesos."""

import unittest

import torch
from torch import nn

from src.transfer_resnet import STRATEGIES, ResNet18CIFAR

EXPECTED_TRAINABLE = {
    "frozen": 5_130,
    "partial": 8_398_858,
    "finetune": 11_181_642,
    "scratch": 11_181_642,
}


def trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class TestResNet18CIFAR(unittest.TestCase):
    def test_logits_shape(self):
        model = ResNet18CIFAR("finetune", pretrained=False).eval()
        with torch.no_grad():
            logits = model(torch.zeros(2, 3, 224, 224))
        self.assertEqual(tuple(logits.shape), (2, 10))

    def test_trainable_parameters(self):
        for strategy in STRATEGIES:
            with self.subTest(strategy=strategy):
                model = ResNet18CIFAR(strategy, pretrained=False)
                self.assertEqual(trainable(model), EXPECTED_TRAINABLE[strategy])

    def test_total_parameters(self):
        model = ResNet18CIFAR("finetune", pretrained=False)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 11_181_642)

    def test_frozen_batchnorm_stays_in_eval(self):
        model = ResNet18CIFAR("frozen", pretrained=False)
        model.train()
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                self.assertFalse(module.training)

    def test_partial_trains_only_last_stage_batchnorm(self):
        model = ResNet18CIFAR("partial", pretrained=False)
        model.train()
        self.assertFalse(model.backbone.bn1.training)
        self.assertFalse(model.backbone.layer1[0].bn1.training)
        self.assertTrue(model.backbone.layer4[0].bn1.training)

    def test_unknown_strategy(self):
        with self.assertRaises(ValueError):
            ResNet18CIFAR("inexistente", pretrained=False)


if __name__ == "__main__":
    unittest.main()
