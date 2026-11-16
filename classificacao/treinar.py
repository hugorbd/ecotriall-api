import json
import time
from pathlib import Path

import torch
from torch import nn
from torchvision import models

from classificacao.dados import criar_loaders

SAIDA = Path(r"D:\projeto\eco-triagem\modelos")
EPOCAS_CABECA = 3
EPOCAS_FINETUNE = 7
LR_CABECA = 1e-3
LR_FINETUNE = 1e-4

dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def montar_modelo(n_classes):
    modelo = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    n_entradas = modelo.classifier[1].in_features
    modelo.classifier[1] = nn.Linear(n_entradas, n_classes)
    return modelo.to(dispositivo)


def congelar_corpo(modelo, congelar=True):
    for parametro in modelo.features.parameters():
        parametro.requires_grad = not congelar


def uma_epoca(modelo, loader, criterio, otimizador, scaler, treinando):
    modelo.train() if treinando else modelo.eval()
    perda_total, acertos, total = 0.0, 0, 0

    with torch.set_grad_enabled(treinando):
        for imagens, rotulos in loader:
            imagens = imagens.to(dispositivo, non_blocking=True)
            rotulos = rotulos.to(dispositivo, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=dispositivo.type == "cuda"):
                saidas = modelo(imagens)
                perda = criterio(saidas, rotulos)

            if treinando:
                otimizador.zero_grad(set_to_none=True)
                scaler.scale(perda).backward()
                scaler.step(otimizador)
                scaler.update()

            perda_total += perda.item() * rotulos.size(0)
            acertos += (saidas.argmax(1) == rotulos).sum().item()
            total += rotulos.size(0)

    return perda_total / total, acertos / total


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    conjuntos, loaders = criar_loaders()
    classes = conjuntos["treino"].classes

    modelo = montar_modelo(len(classes))
    criterio = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=dispositivo.type == "cuda")

    historico = []
    melhor_acuracia = 0.0
    inicio = time.time()

    for fase, epocas, lr, congelar in [
        ("cabeca", EPOCAS_CABECA, LR_CABECA, True),
        ("finetune", EPOCAS_FINETUNE, LR_FINETUNE, False),
    ]:
        congelar_corpo(modelo, congelar)
        otimizador = torch.optim.AdamW(
            [p for p in modelo.parameters() if p.requires_grad], lr=lr
        )

        for epoca in range(1, epocas + 1):
            perda_tr, acc_tr = uma_epoca(
                modelo, loaders["treino"], criterio, otimizador, scaler, True
            )
            perda_val, acc_val = uma_epoca(
                modelo, loaders["validacao"], criterio, otimizador, scaler, False
            )

            historico.append({
                "fase": fase, "epoca": epoca,
                "perda_treino": perda_tr, "acc_treino": acc_tr,
                "perda_val": perda_val, "acc_val": acc_val,
            })

            marca = ""
            if acc_val > melhor_acuracia:
                melhor_acuracia = acc_val
                torch.save(
                    {"pesos": modelo.state_dict(), "classes": classes},
                    SAIDA / "melhor_modelo.pth",
                )
                marca = "  <- salvo"

            print(
                f"[{fase}] epoca {epoca}/{epocas}  "
                f"treino {perda_tr:.4f}/{acc_tr:.4f}  "
                f"val {perda_val:.4f}/{acc_val:.4f}{marca}"
            )

    with open(SAIDA / "historico.json", "w", encoding="utf-8") as f:
        json.dump(historico, f, indent=2)

    print(f"\nmelhor acuracia de validacao: {melhor_acuracia:.4f}")
    print(f"tempo total: {(time.time() - inicio) / 60:.1f} min")


if __name__ == "__main__":
    main()