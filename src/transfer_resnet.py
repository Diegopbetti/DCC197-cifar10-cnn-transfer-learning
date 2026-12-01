"""ResNet18 adaptada às 10 classes do CIFAR-10.

Mesmas quatro estratégias da MobileNetV2 (src/transfer.py). As estratégias
descrevem quais camadas recebem gradiente. O loop de treino compartilhado só
otimiza parâmetros com requires_grad=True e chama model.train() a cada época,
então o BatchNorm de camada congelada precisa permanecer em eval.
"""

from typing import Literal

from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


Strategy = Literal["frozen", "partial", "finetune", "scratch"]
STRATEGIES: tuple[Strategy, ...] = ("frozen", "partial", "finetune", "scratch")

NUM_CLASSES = 10
# layer4 é o último estágio (512 canais), cerca de 75% dos parâmetros da rede.
PARTIAL_STAGE = "layer4"


class ResNet18CIFAR(nn.Module):
    """ResNet18 com classificador de 10 classes e uma estratégia de treino."""

    def __init__(self, strategy: Strategy = "frozen", *, pretrained: bool = True):
        super().__init__()
        if strategy not in STRATEGIES:
            raise ValueError(
                f"Estratégia desconhecida: {strategy}. Use uma de {STRATEGIES}."
            )

        weights = None
        if strategy != "scratch" and pretrained:
            weights = ResNet18_Weights.IMAGENET1K_V1

        self.strategy = strategy
        self.backbone = resnet18(weights=weights)
        self._replace_classifier()
        self._apply_strategy(strategy)
        self._frozen_batchnorm_to_eval()

    def _replace_classifier(self) -> None:
        head = self.backbone.fc
        if not isinstance(head, nn.Linear):
            raise TypeError("A cabeça da ResNet18 não tem o formato esperado.")
        self.backbone.fc = nn.Linear(head.in_features, NUM_CLASSES)

    def _apply_strategy(self, strategy: Strategy) -> None:
        if strategy in ("finetune", "scratch"):
            return
        for name, parameter in self.backbone.named_parameters():
            if not name.startswith("fc."):
                parameter.requires_grad = False
        if strategy == "partial":
            for parameter in getattr(self.backbone, PARTIAL_STAGE).parameters():
                parameter.requires_grad = True

    def _frozen_batchnorm_to_eval(self) -> None:
        for module in self.modules():
            if not isinstance(module, nn.BatchNorm2d):
                continue
            params = list(module.parameters())
            if params and not any(parameter.requires_grad for parameter in params):
                module.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self._frozen_batchnorm_to_eval()
        return self

    def forward(self, images):
        return self.backbone(images)
