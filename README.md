# 🎬 Desvendando o Algoritmo MrBeast: Uma Análise Multimodal com Visão Computacional

## 📋 Resumo

Este é um projeto de Ciência de Dados que realiza uma análise profunda das características visuais e semânticas das thumbnails do canal [MrBeast](https://www.youtube.com/mrbeast), correlacionando-as com métricas de viralidade (visualizações, taxa de clique, engajamento). O projeto utiliza **Inteligência Artificial Generativa (Google Gemini 2.5 Pro)** para extrair dados estruturados de imagens e técnicas de análise exploratória e modelagem preditiva para identificar padrões de sucesso.

**Problema Central**: A subjetividade no design de thumbnails impede decisões baseadas em dados. Quais características visuais realmente correlacionam com viralidade?

**Solução Proposta**: Pipeline de análise multimodal que combina:

- ✅ Time-series quantitativa (views, likes, comentários ao longo do tempo)
- ✅ Vision AI qualitativa (análise de 25 features visuais por thumbnail via Gemini)
- ✅ Modelagem preditiva (Random Forest para entender drivers de viralidade)
- ✅ Visualizações interativas no dashboard

---

## 📁 Estrutura do Projeto

```
📂 /
│
├── Makefile                # Automação de tarefas (instalar dependências, rodar dashboard, gerar PDF)
├── README.md               # Este arquivo
├── requirements.txt        # Dependências Python (pip)
├── relatorio.pdf           # PDF gerado do notebook de relatório (gerado via `make pdf`)
│
├── 📂 notebooks/           # Análises principais (Jupyter Notebooks)
│   ├── relatorio.ipynb     # 📊 NOTEBOOK PRINCIPAL: Análise exploratória, modelagem e insights
│   ├── thumbnails.ipynb    # 🖼️ Pipeline de processamento: extrai features visuais via Gemini
│   │
│   └── 📂 output/          # Dados processados (gerados pelo pipeline)
│       ├── thumbnails.csv  # Dataset com 25+ features visuais extraídas por vídeo
│       └── thumbnails.json # Versão JSON do dataset processado
│
└── 📂 dashboard/           # Dashboard interativo (em desenvolvimento)
    └── app.py              # Aplicação para visualização interativa

```

---

## 📂 `notebooks/` - Análises Principais

### 🔹 **`relatorio.ipynb`** - Relatório & Análise Completa

**Responsabilidade**: Análise exploratória, insights visuais e modelagem preditiva.

**Comandos**:

```bash
# Gerar PDF completo
# Necessário possuir Quarto instalado
# https://quarto.org/docs/get-started/
make pdf
```

---

#### 🔹 **`thumbnails.ipynb`** - Pipeline de Processamento Vision AI

**Responsabilidade**: Extração de features visuais das thumbnails usando Gemini AI.

**Fluxo Executado**:

1. **Download do Dataset** - Baixa dados do Kaggle (`robikscube/mrbeast-youtube-stats-daily`)
2. **Extração de Thumbnails** - Faz download de ~500+ miniaturas em alta resolução
3. **Vision AI com Gemini 2.5 Pro**:
   - Processa imagens em batch (4 por vez para otimizar tokens)
   - Extrai 25+ features visuais incluindo:
     - `production_value_score`: Webcam → Studio/CGI
     - `face_expression`: Joy, Shock, Fear, Neutral
     - `cultural_context`: Referências a movies/games/trending topics
     - `clickbait_intensity`: Natural → Aggressive
     - Cores dominantes, brilho, saturação, contraste, ângulo da câmera, clutter visual
4. **Armazenamento** - Salva features em CSV/JSON ([`notebooks/output/thumbnails.csv`](notebooks/output/thumbnails.csv))

**Configurações Importantes**:

> É necessário ter acesso ao Vertex AI no Google Cloud e estar autenticado.\
> **Atenção**: Uso do Gemini via Google Cloud gera custos!

```python
PROJECT_ID = "datascience-479120"       # Google Cloud Project
BUCKET_NAME = "mrbeast-thumbnails"      # GCS Bucket
MODEL_NAME = "gemini-2.5-pro"           # Modelo IA utilizado
BATCH_SIZE = 4                          # Thumbnails por request (evita limite de tokens)
MAX_CONCURRENT_GEMINI = 2               # Limite de chamadas simultâneas
```

**Outputs Gerados**:

- [`notebooks/output/thumbnails.csv`](notebooks/output/thumbnails.csv) - Dataset com features visuais
- [`notebooks/output/thumbnails.json`](notebooks/output/thumbnails.json) - Versão JSON do dataset

---

## 🔧 `Makefile` - Automação de Tarefas

O `Makefile` centraliza todos os comandos de desenvolvimento e produção. **Sempre execute `make` como ponto de entrada principal.**

### **Comandos Disponíveis**:

| Comando                  | Função                                                                                    |
| ------------------------ | ----------------------------------------------------------------------------------------- |
| `make` _(ou `make all`)_ | **[PRINCIPAL]** Instala dependências + inicia dashboard. Equivalente a `make install run` |
| `make env`               | Cria ambiente virtual Python (`.venv/`) se não existir                                    |
| `make install`           | Instala todas as dependências de `requirements.txt` no ambiente virtual                   |
| `make run`               | Inicia o dashboard (atualmente em desenvolvimento)                                        |
| `make pdf`               | Gera PDF completo a partir do notebook `relatorio.ipynb` usando Quarto                    |
| `make freeze`            | Atualiza `requirements.txt` com versões pinadas (snapshot do ambiente atual)              |
| `make clean`             | Remove arquivos gerados (`relatorio.pdf`, `relatorio_files/`)                             |

### **Exemplos de Uso**:

```bash
# 1. Primeira vez: instalar tudo e rodar
make

# 2. Apenas gerar PDF do relatório
make pdf

# 3. Limpar arquivos gerados
make clean

# 4. Atualizar dependências (depois de instalar novos pacotes)
make freeze
```

---

## 🚀 Quick Start

### **Pré-requisitos**:

1. Python 3.9+
2. Git (para clonar o repositório)
3. Google Cloud Project com credenciais para Gemini (opcional, para rodar `thumbnails.ipynb`)

### **Instalação e Execução**:

```bash
# 1. Clone o repositório
git clone https://github.com/profdiegoinacio/ccc303-2025pl2-ds-project-adrian-cerbaro.git
cd ccc303-2025pl2-ds-project-adrian-cerbaro

# 2. Execute make (instala dependências + inicia dashboard)
make

# 3. [Alternativa] Gerar PDF do relatório
make pdf

# 4. [Alternativa] Ver análises em Jupyter
jupyter notebook notebooks/relatorio.ipynb
```

---

## 📊 Dataset e Engenharia de Dados

### **Origem dos Dados**:

Pipeline multimodal em 2 etapas:

1. **Time-Series Quantitativa** (Kaggle):

   - Fonte: [robikscube/mrbeast-youtube-stats-daily](https://www.kaggle.com/datasets/robikscube/mrbeast-youtube-stats-daily)
   - Dados: Snapshots diários de views, likes, comentários para ~500 vídeos do MrBeast
   - Cobertura: 2012-2024

2. **Dados Qualitativos Visuais** (Google Gemini Vision AI):
   - Processamento de thumbnails em alta resolução
   - Extração de 25+ features visuais por vídeo
   - Engenharia de prompt para classificações consistentes

### **Dicionário de Variáveis Principais**:

| Variável                 | Tipo       | Descrição                                                                        |
| ------------------------ | ---------- | -------------------------------------------------------------------------------- |
| `id`                     | String     | Identificador único do vídeo                                                     |
| `view_count`             | Int        | Total de visualizações acumuladas                                                |
| `virality_z_score`       | Float      | **Métrica Calculada**: Desvios padrão acima/abaixo da média do ano de publicação |
| `days_since_publish`     | Int        | Dias desde a publicação até coleta                                               |
| `publish_year`           | Int        | Ano de publicação do vídeo                                                       |
| `face_expression`        | Categórica | Emoção predominante (Joy, Shock, Fear, Neutral)                                  |
| `production_value`       | Ordinal    | Score de qualidade visual (Low, Medium, High, CGI)                               |
| `cultural_context`       | String     | Referências a mídia/games/tendências                                             |
| `trend_alignment_status` | Categórica | Trend Surfing, Late/Retro, Evergreen, Trend Setter                               |
| `clickbait_intensity`    | Ordinal    | Nível de exagero (Natural, Standard, Aggressive)                                 |
| `dominant_colors`        | List       | Top 3 cores na thumbnail                                                         |
| `saturation`             | Categórica | Low, Normal, High, Neon                                                          |
| `brightness`             | Categórica | Dark, Neutral, Bright                                                            |
| `contrast`               | Categórica | Low, High                                                                        |
| `camera_angle`           | Categórica | Eye Level, Low, High, Aerial, Close-up                                           |
| `visual_clutter`         | Categórica | Clean/Minimal, Balanced, Chaotic                                                 |

---

## 🔍 Hipóteses Testadas

Este projeto investiga 4 hipóteses principais:

1. **Consistência = Previsibilidade**: Aumento em production value reduz variância de views?
2. **Psicologia da Face**: Expressões de choque geram desempenho superior ou audiência saturou?
3. **Trend Surfing**: Vídeos alinhados a tendências culturais (ex: Squid Game, GTA 6) têm performance superior?
4. **Velocidade de Viralização**: Clickbait agressivo gera curva de crescimento mais acentuada nos primeiros dias?

---

## 📈 Resultados Esperados

A análise em `relatorio.ipynb` fornece:

- ✅ Correlação quantitativa entre features visuais e viralidade
- ✅ Importância de cada feature (via Random Forest)
- ✅ Insights acionáveis para otimização de thumbnails
- ✅ Recomendações estratégicas baseadas em dados
- ✅ PDF completo com gráficos e conclusões (via `make pdf`)

---

## 🛠️ Stack Tecnológico

- **Linguagem**: Python 3.9+
- **Data Processing**: Pandas, NumPy
- **ML**: Scikit-learn (Random Forest, ColumnTransformer, Pipeline)
- **Vision AI**: Google Gemini 2.5 Pro
- **Visualizações**: Matplotlib, Seaborn, Plotly
- **Notebooks**: Jupyter Lab
- **Relatórios**: Quarto (para PDF)
- **Cloud**: Google Cloud Storage, BigQuery (opcional)
- **Dashboard**: Streamlit/Flask (em desenvolvimento)

---

## 🔐 Configuração Google Cloud (Opcional)

Para executar o notebook `thumbnails.ipynb`, você precisará:

1. Criar um projeto no [Google Cloud Console](https://console.cloud.google.com/)
2. Habilitar as APIs:
   - Gemini API
   - Cloud Storage API
3. Configurar credenciais (Application Default Credentials):
   ```bash
   gcloud auth application-default login
   ```
4. Atualizar variáveis no notebook:
   ```python
   PROJECT_ID = "seu-project-id"
   BUCKET_NAME = "seu-bucket-unico"
   ```

---

## 👨‍💻 Autor

**Adrian Cerbaro**  
**Projeto para**: CCC303 - Data Science Project (UPF 2025/2)  
**Professor**: Prof. Diego Inácio

---

## 📚 Referências

- MrBeast YouTube Channel: https://www.youtube.com/mrbeast
- Kaggle Dataset: https://www.kaggle.com/datasets/robikscube/mrbeast-youtube-stats-daily
- Google Gemini API: https://ai.google.dev/
- Scikit-learn Documentation: https://scikit-learn.org/
- Quarto Publishing System: https://quarto.org/

---

## 📄 Licença

Este projeto é desenvolvido para fins acadêmicos como parte do programa de Data Science da UPF.
