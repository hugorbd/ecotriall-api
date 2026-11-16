from pathlib import Path

import torch
from torchvision import datasets, transforms

DATASET = Path(r"D:\projeto\eco-triagem\dataset")
TAMANHO = 224
BATCH = 32

# Média e desvio-padrão do ImageNet — o modelo pré-treinado espera esta escala
MEDIA = [0.485, 0.456, 0.406]
DESVIO = [0.229, 0.224, 0.225]

transform_treino = transforms.Compose([
    transforms.RandomResizedCrop(TAMANHO, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(MEDIA, DESVIO),
])

# Sem augmentation: validação e teste precisam ser medições estáveis
transform_avaliacao = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(TAMANHO),
    transforms.ToTensor(),
    transforms.Normalize(MEDIA, DESVIO),
])


def criar_loaders(batch=BATCH, workers=4):
    conjuntos = {
        "treino": datasets.ImageFolder(DATASET / "treino", transform_treino),
        "validacao": datasets.ImageFolder(DATASET / "validacao", transform_avaliacao),
        "teste": datasets.ImageFolder(DATASET / "teste", transform_avaliacao),
    }

    loaders = {
        nome: torch.utils.data.DataLoader(
            conjunto,
            batch_size=batch,
            shuffle=(nome == "treino"),
            num_workers=workers,
            pin_memory=True,
        )
        for nome, conjunto in conjuntos.items()
    }

    return conjuntos, loaders


if __name__ == "__main__":
    conjuntos, loaders = criar_loaders()

    print("classes:", conjuntos["treino"].classes)
    print("mapeamento:", conjuntos["treino"].class_to_idx)
    for nome, conjunto in conjuntos.items():
        print(f"{nome:<10} {len(conjunto):>5} imagens")

    imagens, rotulos = next(iter(loaders["treino"]))
    print("formato do lote:", imagens.shape)
    print("rotulos do lote:", rotulos[:8].tolist())