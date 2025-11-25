import kagglehub
import dash
from dash import dcc, html, Input, Output
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import os
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

print("Inicializando Dashboard...")

# Definir caminhos
df_stats_path = kagglehub.dataset_download("robikscube/mrbeast-youtube-stats-daily")
STATS_FILE = os.path.join(df_stats_path, 'MrBeast_youtube_stats.csv')
THUMBNAILS_FILE = 'notebooks/output/thumbnails.csv' # Ou o nome do seu arquivo gerado pela IA
MODEL_FEATURES = [
    'content_semantics.production_value_score',
    'content_semantics.clickbait_intensity',
    'content_semantics.disaster_or_danger_element',
    'emotional_hooks.face_expression',
    'emotional_hooks.financial_hook',
    'cultural_context.trend_alignment_status',
    'cultural_context.title_visual_coherence',
    'entities_and_objects.human_count_category',
    'entities_and_objects.mrbeast_face',
    'entities_and_objects.celebrity_presence',
    'text_overlay.text_positioning',
    'text_overlay.contains_money_amount',
    'text_overlay.contains_arrows_or_graphics',
    'text_overlay.contains_exclamation'
]
CLICKBAIT_PALETTE = {
  'Natural/Minimal': '#08bdba',
  'Standard/Moderate': '#d2a106',
  'Aggressive/Extreme': '#d12771'
}

# Função para carregar dados (com tratamento de erro básico)
def load_data():
    if not os.path.exists(STATS_FILE) or not os.path.exists(THUMBNAILS_FILE):
        print(f"Arquivos {STATS_FILE} ou {THUMBNAILS_FILE} não encontrados.")
        return pd.DataFrame(), pd.DataFrame()

    # 1. Carregar CSVs
    df_stats = pd.read_csv(STATS_FILE)
    df_features = pd.read_csv(THUMBNAILS_FILE)

    df_stats = df_stats.dropna(subset=['id'])
    df_features = df_features.dropna(subset=['id'])

    # 2. Conversão de Datas
    df_stats['pull_date'] = pd.to_datetime(df_stats['pull_date'])
    df_stats['publishTime'] = pd.to_datetime(df_stats['publishTime'])
    
    # 3. Dataset "LATEST" (Último snapshot de cada vídeo para métricas totais)
    df_latest = df_stats.sort_values('pull_date').drop_duplicates('id', keep='last').copy()
    df_latest['year'] = df_latest['publishTime'].dt.year
    
    # 4. Merge (Usando 'id' como chave, conforme seu dataset)
    # Inner join para garantir que só temos vídeos com análise de IA
    df_main = pd.merge(df_latest, df_features, on='id', how='inner')

    # 5. Engenharia de Feature: Z-Score (Normalização Temporal)
    def calculate_z_score(series):
        if len(series) < 2 or series.std() == 0: return 0
        return (series - series.mean()) / series.std()

    df_main['virality_z_score'] = df_main.groupby('year')['viewCount'].transform(calculate_z_score)

    # 6. Dataset "GROWTH" (Histórico diário - Primeiros 60 dias)
    df_stats['days_since_publish'] = (df_stats['pull_date'] - df_stats['publishTime']).dt.days
    df_growth_raw = df_stats[(df_stats['days_since_publish'] >= 0) & (df_stats['days_since_publish'] <= 60)]
    df_growth = pd.merge(df_growth_raw, df_features, on='id', how='inner')

    return df_main, df_growth

df_main, df_growth = load_data()

# ===================================================================
# App e Layout
# ===================================================================
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.CYBORG])
server = app.server

SIDEBAR_STYLE = {
    "position": "fixed", "top": 0, "left": 0, "bottom": 0, "width": "20rem",
    "padding": "2rem 1rem", "background-color": "#111", "overflow-y": "auto"
}
CONTENT_STYLE = {
    "margin-left": "21rem", "margin-right": "1rem", "padding": "2rem 1rem",
}

# Verificação de segurança se o DF estiver vazio
if df_main.empty:
    layout_content = html.H1("Erro: Arquivos de dados não encontrados.", className="text-danger")
    unique_years = [2010, 2025]
    prod_options = []
    clickbait_options = []
    face_options = []
else:
    unique_years = sorted(df_main['year'].dropna().unique())
    
    # Função auxiliar para gerar opções limpas
    def get_options(col) -> list[dcc.Dropdown.Options]:
        if col in df_main.columns:
            return [{'label': str(x), 'value': x} for x in sorted(df_main[col].dropna().unique())]
        return []

    prod_options = get_options('content_semantics.production_value_score')
    clickbait_options = get_options('content_semantics.clickbait_intensity')
    face_options = get_options('emotional_hooks.face_expression')

# ===================================================================
# Sidebar
# ===================================================================
sidebar = html.Div([
    html.H2("MrBeast AI", className="display-6 text-white fw-bold"),
    html.P("Dashboard de Engenharia Reversa", className="text-muted small"),
    html.Hr(),
    
    # Filtro Ano
    html.Label("📅 Ano de Publicação", className="text-white mt-2"),
    dcc.RangeSlider(
        id='year-slider',
        min=min(unique_years) if unique_years else 2010,
        max=max(unique_years) if unique_years else 2025,
        step=1,
        value=[min(unique_years), max(unique_years)] if unique_years else [2010, 2025],
        marks={str(y): {'label': str(y), 'style': {'color': '#FFF'}} for y in unique_years[::2]} if unique_years else {},
        tooltip={"placement": "bottom", "always_visible": True}
    ),
    
    # Filtro Produção
    html.Label("🎬 Valor de Produção", className="text-white mt-4"),
    dcc.Dropdown(
        id='prod-dropdown',
        options=prod_options,
        multi=True,
        placeholder="Todos",
        className="text-dark"
    ),

    # Filtro Clickbait
    html.Label("🎣 Intensidade Clickbait", className="text-white mt-3"),
    dcc.Dropdown(
        id='clickbait-dropdown',
        options=clickbait_options,
        multi=True,
        placeholder="Todos",
        className="text-dark"
    ),

    html.Label("😲 Expressão Facial", className="text-white mt-3"),
    dcc.Dropdown(
        id='face-dropdown',
        options=face_options,
        multi=True,
        placeholder="Todas (Ex: Shock, Joy...)",
        className="text-dark"
    ),

    html.Hr(),
    html.Div([
        html.Small("Autor: Adrian Cerbaro", className="text-muted d-block"),
        html.Small("Criado com Dash (Plotly)", className="text-muted d-block"),
    ], className="mt-auto")
], style=SIDEBAR_STYLE)

# ===================================================================
# Conteúdo
# ===================================================================
content = html.Div([
    # KPI Row
    dbc.Row([
        dbc.Col(dbc.Card([
            dbc.CardBody([html.H6("Total Views", className="text-info"), html.H3(id="kpi-views")])
        ], color="light", inverse=True, className="mb-3"), width=3),
        dbc.Col(dbc.Card([
            dbc.CardBody([html.H6("Z-Score Médio", className="text-warning"), html.H3(id="kpi-zscore")])
        ], color="light", inverse=True, className="mb-3"), width=3),
        dbc.Col(dbc.Card([
            dbc.CardBody([html.H6("Vídeos Analisados", className="text-success"), html.H3(id="kpi-videos")])
        ], color="light", inverse=True, className="mb-3"), width=3),
         dbc.Col(dbc.Card([
            dbc.CardBody([html.H6("Likes/Views Ratio", className="text-primary"), html.H3(id="kpi-ratio")])
        ], color="light", inverse=True, className="mb-3"), width=3),
    ]),

    # Row 1: Scatter + Boxplot
    dbc.Row([
        dbc.Col(dbc.Card([
            dbc.CardHeader("Timeline: Consistência vs Qualidade (Hipótese 1)"),
            dbc.CardBody(dcc.Graph(id='scatter-prod', style={'height': '350px'}))
        ], color="secondary", outline=True, className="mb-4"), width=8),
        dbc.Col(dbc.Card([
            dbc.CardHeader("Expressão Facial (Hipótese 2)"),
            dbc.CardBody(dcc.Graph(id='box-face', style={'height': '350px'}))
        ], color="secondary", outline=True, className="mb-4"), width=4),
    ]),

    # Row 2: Feature Importance (Full Width)
    dbc.Row([
        dbc.Col(dbc.Card([
            dbc.CardHeader("🤖 O Segredo do Algoritmo: Feature Importance (Treinado em Tempo Real)"),
            dbc.CardBody(dcc.Graph(id='bar-importance', style={'height': '400px'}))
        ], color="secondary", outline=True, className="mb-4"), width=12),
    ]),

    # Row 3: Growth + Trend
    dbc.Row([
        dbc.Col(dbc.Card([
            dbc.CardHeader("Velocidade de Viralização: Primeiros 60 Dias (Hipótese 4)"),
            dbc.CardBody(dcc.Graph(id='line-growth', style={'height': '350px'}))
        ], color="secondary", outline=True), width=6),
        dbc.Col(dbc.Card([
            dbc.CardHeader("Contexto Histórico: Trend Surfing (Hipótese 3)"),
            dbc.CardBody(dcc.Graph(id='bar-trend', style={'height': '350px'}))
        ], color="secondary", outline=True), width=6),
    ])
], style=CONTENT_STYLE)

app.layout = html.Div([sidebar, content])

# ===================================================================
# Callbacks
# ===================================================================
@app.callback(
    [Output('kpi-views', 'children'),
     Output('kpi-zscore', 'children'),
     Output('kpi-videos', 'children'),
     Output('kpi-ratio', 'children'),
     Output('scatter-prod', 'figure'),
     Output('box-face', 'figure'),
     Output('line-growth', 'figure'),
     Output('bar-trend', 'figure'),
     Output('bar-importance', 'figure')],
    [Input('year-slider', 'value'),
     Input('prod-dropdown', 'value'),
     Input('clickbait-dropdown', 'value'),
     Input('face-dropdown', 'value')]
)
def update_dashboard(years, prod_vals, clickbait_vals, face_vals):
    if df_main.empty: return "-", "-", "-", "-", {}, {}, {}, {}, {}

    # 1. Filtragem Global
    dff = df_main[
        (df_main['year'] >= years[0]) & 
        (df_main['year'] <= years[1])
    ]
    
    if prod_vals:
        dff = dff[dff['content_semantics.production_value_score'].isin(prod_vals)]
    if clickbait_vals:
        dff = dff[dff['content_semantics.clickbait_intensity'].isin(clickbait_vals)]
    if face_vals:
        dff = dff[dff['emotional_hooks.face_expression'].isin(face_vals)]

    # Filtra dataset de growth baseado nos IDs resultantes
    valid_ids = dff['id'].unique()
    dff_growth = df_growth[df_growth['id'].isin(valid_ids)]

    # 2. KPIs
    views = dff['viewCount'].sum()
    zscore = dff['virality_z_score'].mean()
    count = len(dff)
    ratio = (dff['likeCount'].sum() / views * 100) if views > 0 else 0

    kpi_v = f"{views/1e9:.1f}B" if views > 1e9 else f"{views/1e6:.0f}M"
    kpi_z = f"{zscore:.2f} σ"
    kpi_c = f"{count}"
    kpi_r = f"{ratio:.2f}%"

    # 3. Gráficos

    # A) Scatter Plot (Timeline)
    fig_scatter = px.scatter(
        dff, x='publishTime', y='viewCount',
        color='content_semantics.production_value_score',
        hover_data=['title'],
        log_y=True,
        color_discrete_sequence=px.colors.qualitative.Pastel,
        labels={'viewCount': 'Views (Log)', 'publishTime': 'Data'}
    )
    fig_scatter.update_layout(template='plotly_dark', margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor='rgba(0,0,0,0)')

    # B) Boxplot (Face)
    # Filtra neutros para focar na emoção
    dff_face = dff[dff['emotional_hooks.face_expression'] != 'Neutral']
    if dff_face.empty: dff_face = dff # Fallback
    fig_box = px.box(
        dff_face, x='emotional_hooks.face_expression', y='virality_z_score',
        color='emotional_hooks.face_expression',
        color_discrete_sequence=px.colors.qualitative.Bold
    )
    fig_box.update_layout(template='plotly_dark', showlegend=False, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor='rgba(0,0,0,0)')
    fig_box.add_hline(y=0, line_dash="dash", line_color="white", opacity=0.5)

    # C) Line Chart (Growth)
    if not dff_growth.empty:
        # Agrupa para não plotar milhares de linhas
        growth_agg = dff_growth.groupby(['days_since_publish', 'content_semantics.clickbait_intensity'])['viewCount'].mean().reset_index()
        fig_line = px.line(
            growth_agg, x='days_since_publish', y='viewCount',
            color='content_semantics.clickbait_intensity',
            color_discrete_map=CLICKBAIT_PALETTE
        )
        fig_line.update_layout(template='plotly_dark', margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor='rgba(0,0,0,0)', legend=dict(orientation="h", y=1.1))
    else:
        fig_line = go.Figure().update_layout(template='plotly_dark')

    # D) Bar Chart (Trend Surfing)
    col_trend = 'cultural_context.trend_alignment_status'
    if col_trend in dff.columns and not dff.empty:
        trend_agg = dff.groupby(col_trend)['virality_z_score'].mean().reset_index()
        fig_trend = px.bar(
            trend_agg, x=col_trend, y='virality_z_score',
            color='virality_z_score', color_continuous_scale='RdBu'
        )
        fig_trend.update_layout(template='plotly_dark', margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor='rgba(0,0,0,0)')
        fig_trend.add_hline(y=0, line_color="white")
    else:
        fig_trend = go.Figure().update_layout(template='plotly_dark')

    # E) Feature Importance (Random Forest Regressor + OneHotEncoder)
    valid_features = [f for f in MODEL_FEATURES if f in dff.columns]
    
    if len(dff) > 10 and valid_features:
        try:
            X = dff[valid_features].copy()
            # Preencher nulos para string em categóricas
            cat_cols_in_X = X.select_dtypes(include=['object', 'bool']).columns
            X[cat_cols_in_X] = X[cat_cols_in_X].fillna('Unknown').astype(str)
            X = X.fillna(0) # Numéricas com 0

            y = dff['virality_z_score'].fillna(0)

            # Pipeline igual ao relatório
            categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
            numeric_cols = [c for c in valid_features if c not in categorical_cols]

            preprocess = ColumnTransformer(transformers=[
                ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols),
                ('num', 'passthrough', numeric_cols)
            ])

            model = RandomForestRegressor(
                n_estimators=300,
                random_state=42,
                max_depth=8,
                min_samples_split=10
            )
            
            pipe = Pipeline(steps=[('preprocess', preprocess), ('model', model)])
            pipe.fit(X, y)

            # Extrair importâncias e agregar
            importances = pipe.named_steps['model'].feature_importances_
            feature_names = pipe.named_steps['preprocess'].get_feature_names_out()

            # Agregação das importâncias (somando o One-Hot de volta para a feature original)
            # feature_names ex: 'cat__content_semantics.niche_Gaming' ou 'num__viewCount'
            res = {}
            for name, imp in zip(feature_names, importances):
                if name.startswith('cat__'):
                    # Tenta casar o prefixo com o nome original da coluna
                    # Ex: cat__content_semantics.production_value_score_High -> content_semantics.production_value_score
                    for orig_col in categorical_cols:
                        if name.startswith(f"cat__{orig_col}"):
                            res[orig_col] = res.get(orig_col, 0) + imp
                            break
                elif name.startswith('num__'):
                    orig_name = name.replace('num__', '')
                    res[orig_name] = res.get(orig_name, 0) + imp

            imps = pd.DataFrame({'Feature': list(res.keys()), 'Importance': list(res.values())})
            
            # Limpeza de nomes para plot
            imps['Feature_Clean'] = imps['Feature'].str.split('.').str[-1].str.replace('_', ' ').str.title()
            imps = imps.sort_values('Importance', ascending=True).tail(15)
            
            fig_imp = px.bar(imps, x='Importance', y='Feature_Clean', orientation='h', color='Importance', color_continuous_scale='Viridis')
            fig_imp.update_layout(template='plotly_dark', margin=dict(l=0, r=0, t=10, b=0), yaxis={'categoryorder':'total ascending'}, paper_bgcolor='rgba(0,0,0,0)')
        except Exception as e:
            print(f"Erro no modelo: {e}")
            fig_imp = go.Figure().update_layout(template='plotly_dark', title="Erro no cálculo do modelo")
    else:
        fig_imp = go.Figure().update_layout(template='plotly_dark', title="Dados insuficientes para Feature Importance")

    return kpi_v, kpi_z, kpi_c, kpi_r, fig_scatter, fig_box, fig_line, fig_trend, fig_imp

if __name__ == "__main__":
    app.run(debug=True, port=3000)