import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from torch import nn
from torchvision import models

from classificacao.dados import DESVIO, MEDIA, criar_loaders

SAIDA = Path(r"D:\projeto\eco-triagem\modelos")
FIGURAS = Path("figuras")
dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def carregar_modelo():
    checkpoint = torch.load(SAIDA / "melhor_modelo.pth", map_location=dispositivo)
    classes = checkpoint["classes"]
    modelo = models.efficientnet_b0(weights=None)
    modelo.classifier[1] = nn.Linear(modelo.classifier[1].in_features, len(classes))
    modelo.load_state_dict(checkpoint["pesos"])
    return modelo.to(dispositivo).eval(), classes


def prever(modelo, loader):
    reais, previstos, confiancas = [], [], []
    with torch.no_grad():
        for imagens, rotulos in loader:
            saidas = modelo(imagens.to(dispositivo))
            probabilidades = torch.softmax(saidas, dim=1)
            conf, indice = probabilidades.max(1)
            reais += rotulos.tolist()
            previstos += indice.cpu().tolist()
            confiancas += conf.cpu().tolist()
    return np.array(reais), np.array(previstos), np.array(confiancas)


def grafico_curvas():
    with open(SAIDA / "historico.json", encoding="utf-8") as f:
        historico = json.load(f)

    epocas = range(1, len(historico) + 1)
    corte = sum(1 for h in historico if h["fase"] == "cabeca")

    fig, eixos = plt.subplots(1, 2, figsize=(11, 4))
    for eixo, chave, titulo in [
        (eixos[0], "perda", "Perda"),
        (eixos[1], "acc", "Acurácia"),
    ]:
        eixo.plot(epocas, [h[f"{chave}_treino"] for h in historico], label="treino")
        eixo.plot(epocas, [h[f"{chave}_val"] for h in historico], label="validação")
        eixo.axvline(corte + 0.5, color="gray", linestyle="--", linewidth=1)
        eixo.set_title(titulo)
        eixo.set_xlabel("época")
        eixo.legend()
        eixo.grid(alpha=0.3)

    fig.suptitle("Treinamento — linha tracejada marca o início do fine-tune")
    fig.tight_layout()
    fig.savefig(FIGURAS / "curvas_treino.png", dpi=150)


def grafico_matriz(reais, previstos, classes):
    matriz = confusion_matrix(reais, previstos)
    fig, eixo = plt.subplots(figsize=(5.5, 5))
    ConfusionMatrixDisplay(matriz, display_labels=classes).plot(ax=eixo, colorbar=False)
    eixo.set_title("Matriz de confusão — conjunto de teste")
    fig.tight_layout()
    fig.savefig(FIGURAS / "matriz_confusao.png", dpi=150)
    return matriz


def grafico_exemplos(modelo, conjunto, classes, n=8):
    indices = np.random.RandomState(0).choice(len(conjunto), n, replace=False)
    media, desvio = np.array(MEDIA), np.array(DESVIO)

    fig, eixos = plt.subplots(2, 4, figsize=(12, 6.5))
    for eixo, indice in zip(eixos.ravel(), indices):
        imagem, real = conjunto[indice]
        with torch.no_grad():
            probabilidades = torch.softmax(modelo(imagem.unsqueeze(0).to(dispositivo)), 1)[0]
        previsto = probabilidades.argmax().item()

        visual = np.clip(imagem.permute(1, 2, 0).numpy() * desvio + media, 0, 1)
        eixo.imshow(visual)
        eixo.axis("off")
        eixo.set_title(
            f"real: {classes[real]}\nprevisto: {classes[previsto]} ({probabilidades[previsto]:.0%})",
            fontsize=9,
            color="black" if previsto == real else "red",
        )

    fig.suptitle("Predições em imagens do conjunto de teste")
    fig.tight_layout()
    fig.savefig(FIGURAS / "exemplos_predicoes.png", dpi=150)


def main():
    FIGURAS.mkdir(exist_ok=True)
    conjuntos, loaders = criar_loaders()
    modelo, classes = carregar_modelo()

    reais, previstos, confiancas = prever(modelo, loaders["teste"])
    acuracia = (reais == previstos).mean()

    print(f"\nacuracia no teste: {acuracia:.4f}  ({len(reais)} imagens)\n")
    print(classification_report(reais, previstos, target_names=classes, digits=4))

    erros = reais != previstos
    print(f"erros: {erros.sum()}")
    print(f"confianca media quando acerta: {confiancas[~erros].mean():.4f}")
    if erros.any():
        print(f"confianca media quando erra:   {confiancas[erros].mean():.4f}")

    grafico_curvas()
    matriz = grafico_matriz(reais, previstos, classes)
    grafico_exemplos(modelo, conjuntos["teste"], classes)

    print("\nmatriz (linha = real, coluna = previsto):")
    print(matriz)
    print(f"\nfiguras salvas em {FIGURAS.resolve()}")


if __name__ == "__main__":
    main()