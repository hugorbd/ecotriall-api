import random
import shutil
from pathlib import Path

ORIGEM = Path(r"D:\projeto\eco-triagem\archive\standardized_256")
DESTINO = Path(r"D:\projeto\eco-triagem\dataset")
CLASSES = ["cardboard", "metal", "plastic"]
SEED = 42

random.seed(SEED)

for classe in CLASSES:
    arquivos = sorted(p for p in (ORIGEM / classe).iterdir() if p.is_file())
    random.shuffle(arquivos)

    n = len(arquivos)
    n_treino = int(n * 0.70)
    n_val = int(n * 0.15)

    particoes = {
        "treino": arquivos[:n_treino],
        "validacao": arquivos[n_treino:n_treino + n_val],
        "teste": arquivos[n_treino + n_val:],
    }

    for particao, itens in particoes.items():
        pasta = DESTINO / particao / classe
        pasta.mkdir(parents=True, exist_ok=True)
        for arquivo in itens:
            shutil.copy2(arquivo, pasta / arquivo.name)
        print(f"{classe:<10} {particao:<10} {len(itens):>5}")