# EcoTriall — serviço de visão computacional

Modelo de visão computacional do projeto EcoTriall: identifica materiais recicláveis a
partir de uma imagem e expõe o resultado por uma API HTTP, consumida pelo backend da
aplicação.

Este repositório contém o treinamento do modelo e o serviço de inferência. A aplicação
web (front e backend) fica em repositórios separados.

## Estrutura

```
serving_app.py        serviço de inferência (FastAPI)
models/               modelo em uso pelo serviço
yolo/                 pipeline de detecção (YOLO26n)
classificacao/        linha de base de classificação (EfficientNet-B0)
figuras/              gráficos de resultado do classificador
```

Datasets e saídas de treino ficam fora do repositório, em `D:\projeto\eco-triagem` na
máquina de desenvolvimento, por causa do tamanho.

## Como rodar o serviço

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copie `.env.example` para `.env` e preencha a chave do Roboflow (necessária apenas para
baixar datasets; o serviço de inferência funciona sem ela).

```powershell
uvicorn serving_app:app --port 8001
```

A documentação interativa fica em `http://localhost:8001/docs`, onde é possível enviar
uma imagem e ver a resposta sem depender do front.

## A API

### `GET /`

Estado do serviço: classes carregadas, versão do modelo e confiança mínima.

### `POST /predict`

Recebe uma imagem em `multipart/form-data`, campo `file`.

```json
{
  "material": "plastico",
  "title": "Garrafa PET",
  "confidence": 0.93,
  "quality": null,
  "model_version": "yolo26n-garrafa-v2"
}
```

| Campo | Descrição |
|---|---|
| `material` | Categoria agregada: `plastico`, `papel`, `metal`, `vidro`, `organico`, `outros` |
| `title` | Nome legível do item identificado |
| `confidence` | Confiança da detecção, de 0.0 a 1.0 |
| `quality` | Reservado para a avaliação de qualidade e contaminação (2º semestre) |
| `model_version` | Versão do modelo que respondeu |

Quando nenhum objeto é detectado acima da confiança mínima, a resposta vem com
`title: "Não identificado"` e `confidence: 0.0`. A aplicação deve tratar esse caso em vez
de exibir um material.

## Configuração

| Variável | Função |
|---|---|
| `MODELO_PATH` | Caminho do arquivo `.pt` carregado na subida |
| `CONF_MINIMA` | Confiança mínima para considerar uma detecção |
| `MODEL_VERSION` | Identificação da versão, devolvida na resposta |
| `ROBOFLOW_API_KEY` | Apenas para baixar datasets durante o treino |

Trocar de modelo é substituir o arquivo em `models/` (ou apontar `MODELO_PATH` para
outro) e reiniciar o serviço. O formato da resposta não muda, então a aplicação não
precisa de alteração.

## Treinamento

```powershell
python yolo/baixar_garrafa.py     # baixa o dataset anotado do Roboflow
python yolo/treinar_garrafa.py    # treina a partir do modelo de detecção geral
python yolo/testar_camera.py      # inferência ao vivo por webcam
python yolo/coletar_negativas.py  # coleta falsos positivos para novas negativas
```

Após baixar um dataset, os caminhos em `data.yaml` precisam ser convertidos para
absolutos, já que o código e os dados ficam em discos diferentes.

O treino parte sempre de um modelo já treinado, nunca do zero. A rede aprendeu
representações visuais gerais no ImageNet e foi ajustada em imagens de resíduos; cada
treino novo refina a partir daí, o que permite convergir com poucas centenas de imagens.

## Resultados

### Detecção — modelo em uso

Treinado sobre 179 imagens próprias (6 marcas de garrafa PET, ângulos variados, mais
imagens negativas sem objeto), partindo do modelo de detecção geral.

| Métrica | Valor |
|---|---|
| mAP50 | 0,913 |
| mAP50-95 | 0,782 |
| Precisão | 0,885 |
| Revocação | 0,889 |
| Inferência | 2,4 ms por imagem |

### Detecção — modelo de uso geral

Treinado sobre 4.496 imagens de esteira de usina de triagem, com quatro classes de
material. Serve de ponto de partida para os ajustes finos e de referência para cenas com
vários objetos sobrepostos.

| Métrica | Valor |
|---|---|
| mAP50 | 0,649 |
| mAP50-95 | 0,498 |

### Classificação — linha de base

Primeira abordagem do projeto, mantida para comparação. Classifica a imagem inteira em um
de três materiais, sem localizar o objeto.

| Métrica | Valor |
|---|---|
| Acurácia no teste | 95,62% |
| Imagens de teste | 594 |

Os números de classificação e de detecção não são comparáveis entre si: medem tarefas
diferentes, com métricas diferentes, em cenários de dificuldade distinta.

## Limitações conhecidas

- O modelo em uso reconhece apenas garrafa PET transparente. As demais categorias estão
  em anotação.
- Falsos positivos ocorrem em ângulos específicos sobre objetos de formato semelhante.
  A correção em andamento combina imagens negativas difíceis e o treinamento com as
  demais classes.
- As imagens de treino foram capturadas em um único ambiente. O desempenho em outros
  cenários de iluminação e fundo ainda não foi medido.

## Fontes de dados

- Garrafas PET: imagens próprias, capturadas pela equipe.
- Esteira de triagem: *zero waste*, Roboflow Universe, CC BY 4.0.
- Classificação: *Garbage Dataset* (Kunwar, S.), Kaggle.
