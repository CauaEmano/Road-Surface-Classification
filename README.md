# Road Surface Classification — Voxar Labs Challenge 2025

Solução para o desafio de classificação de superfícies de vias do **Voxar Labs**, utilizando Transfer Learning com MobileNetV2 e ResNet50.

---

## Problema

Classificação multiclasse de imagens de vias em 3 categorias:

| Classe | Exemplos (treino) | % |
|---|---|---|
| Asphalt | 655 | 72% |
| Off-road | 151 | 17% |
| Belgian Blocks | 94 | 10% |

O dataset é **altamente desbalanceado** e inclui condições adversas: variações de iluminação, chuva, período noturno e múltiplos dispositivos de captura. A métrica principal adotada foi o **F1-Score Macro**, complementada pelo **Recall de Belgian Blocks** — a classe mais crítica e escassa.

---

## Resultados

| Experimento | F1-Macro | BB Recall | BB Precision |
|---|---|---|---|
| Baseline — MobileNetV2 congelado | 0.689 | 0.31 | 0.71 |
| Exp 1 — MobileNetV2 + FT + CW + Dropout | 0.683 | 0.47 | 0.56 |
| **Exp 2 — ResNet50 + FT + CW + Dropout** | **0.761** | **0.59** | **0.76** |
| Exp 2 + Threshold BB=0.10 | 0.751 | 0.81 | 0.59 |

> O melhor F1-Macro foi atingido pelo ResNet50 sem ajuste de threshold. O threshold de 0.10 maximiza o recall de Belgian Blocks (0.81) ao custo de ~1% no F1-Macro global — trade-off explícito e documentado.

---

## Estrutura do Repositório

```
.
├── IC_voxar_final.ipynb       # Notebook principal (todos os experimentos)
├── requirements.txt           # Dependências do projeto
├── .gitignore
└── README.md
```

> **Modelos treinados (.keras) e logs:** disponíveis no Google Drive abaixo, pois excedem o limite de tamanho do GitHub.

📂 **[Artefatos — Google Drive](https://drive.google.com/drive/folders/1bdfuFpUbFt3qBOvfSt6kvU80gjRh9TUi?usp=sharing)**

---

## Abordagem

### Estratégias adotadas

| Problema | Estratégia |
|---|---|
| Desbalanceamento de frequência | `class_weight` calculado sobre contagens originais + oversampling via cópia |
| Overfitting no fine-tuning | `Dropout(0.4)` + `EarlyStopping(patience=4)` |
| Recall insuficiente em Belgian Blocks | Ajuste de threshold de decisão pós-treino |
| Capacidade limitada do backbone leve | Substituição de MobileNetV2 por ResNet50 |

### Experimentos

**Baseline:** MobileNetV2 congelado, sem class_weight. Referência mínima — evidencia o impacto do desbalanceamento (acurácia de 84% mascara recall de apenas 31% em Belgian Blocks).

**Experimento 1:** Fine-tuning das últimas 30 camadas do MobileNetV2, com `class_weight` calculado sobre as contagens originais (antes do oversampling) e `Dropout(0.4)`. O EarlyStopping interrompeu o fine-tuning precocemente, revelando limitação de capacidade do backbone para este domínio.

**Experimento 2:** Substituição por ResNet50 (~25.6M parâmetros vs. ~3.4M do MobileNetV2), mantendo fine-tuning, class_weight e dropout. Acrescenta **Threshold Tuning** pós-treino: análise da curva Precision × Recall de Belgian Blocks para escolher o limiar de decisão que maximiza recall sem retreinar.

## Como Reproduzir

### 1. Dataset

O dataset não está incluído no repositório. Acesse pelo link do desafio:

```
https://drive.google.com/file/d/1XvnYHqUHNAiWwhIvGZc9lPf1JnzUCnLT/view
```

Estrutura esperada após extração:

```
dataset_processed/
├── train/
│   ├── asphalt/
│   ├── belgian_blocks/
│   └── offroad/
└── test/
    ├── asphalt/
    ├── belgian_blocks/
    └── offroad/
```

### 2. Executar no Google Colab (recomendado)

[![Open In Colab]([https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1uPUAtq759K2zXtw63Wtr205ZeR8FRAek](https://colab.research.google.com/drive/1Yho4YzSzPm0ceHrAg_oncDZMKWHeUUMZ?usp=sharing))

1. Abra o notebook no Colab
2. Monte o Google Drive quando solicitado
3. Execute as células em ordem — o dataset é baixado automaticamente

### 3. Executar localmente

```bash
pip install -r requirements.txt
jupyter notebook IC_voxar_final.ipynb
```

> ⚠️ Recomenda-se GPU. Sem GPU, o treinamento do ResNet50 pode levar várias horas.

---

## Dependências

```
tensorflow>=2.10
scikit-learn
opencv-python
matplotlib
seaborn
numpy
gdown
```

---

## Limitações Conhecidas

- **Escassez de dados em Belgian Blocks** (94 amostras) é a limitação estrutural mais crítica — nenhuma técnica de peso ou oversampling substitui dados reais.
- **Oversampling por cópia** não cria novos padrões visuais; técnicas como CutMix/Mixup seriam superiores.
- **Split treino/teste fixo** sem validação cruzada — estimativas de desempenho dependem do split fornecido.

---

## Próximos Passos

- CutMix / Mixup para augmentation mais sofisticado
- EfficientNetB0 ou ConvNeXt-Tiny como backbone alternativo
- Validação cruzada k-fold estratificada
- Otimização formal do threshold via F1 de Belgian Blocks no conjunto de validação

---

## Ferramentas Utilizadas

**Claude (Anthropic)** foi utilizado como apoio ao desenvolvimento: estruturação dos experimentos, implementação do Threshold Tuning e Grad-CAM, e revisão das análises críticas. Todas as decisões técnicas foram tomadas e compreendidas pelo autor.

---

*Voxar Labs · 2025*
