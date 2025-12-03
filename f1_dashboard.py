# f1_dashboard_solution.py
"""
F1 Dashboard – Soluzione completa
Mostra l'uso di:
- Filtri complessi in sidebar
- KPI significative
- Plotly, Matplotlib, Seaborn integrati in Streamlit
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st

st.set_page_config(page_title="F1 Dashboard", layout="wide")

DATA_DIR = Path("data/f1")


@st.cache_data
def load_data() -> pd.DataFrame:
    """Carica e unisce i csv F1 in un unico DataFrame."""
    races = pd.read_csv(DATA_DIR / "races.csv")
    results = pd.read_csv(DATA_DIR / "results.csv")
    drivers = pd.read_csv(DATA_DIR / "drivers.csv")
    constructors = pd.read_csv(DATA_DIR / "constructors.csv")

    # nome pilota leggibile
    drivers["driver_name"] = (
        drivers["forename"] + " " + drivers["surname"]
    )

    df = (
        results
        .merge(races[["raceId", "year", "name"]], on="raceId")
        .merge(drivers[["driverId", "driver_name"]], on="driverId")
        .merge(
            constructors[["constructorId", "name"]]
            .rename(columns={"name": "team"}),
            on="constructorId",
        )
    )
    return df


def apply_filters(
    df: pd.DataFrame,
    year_start: int,
    year_end: int,
    selected_drivers: list[str],
    selected_teams: list[str],
) -> pd.DataFrame:
    """
    Applica i filtri scelti in sidebar e restituisce solo
    i risultati di gara classificati (df_race).
    """
    df_filtered = df.copy()

    # intervallo stagioni
    df_filtered = df_filtered[df_filtered["year"].between(year_start, year_end)]

    # piloti
    if selected_drivers:
        df_filtered = df_filtered[
            df_filtered["driver_name"].isin(selected_drivers)
        ]

    # team
    if selected_teams:
        df_filtered = df_filtered[df_filtered["team"].isin(selected_teams)]

    # teniamo solo risultati classificati
    df_race = df_filtered[df_filtered["positionOrder"].notna()]
    return df_race


# ---------------- MAIN APP ---------------- #

df = load_data()

st.title("🏎️ F1 Dashboard – World Championship")

# TODO [Challenge 0 - opzionale]:
# Aggiungi qui uno st.markdown(...) con una "domanda" a cui vorresti rispondere nella tua dashboard,
# per esempio:
# st.markdown("**Domanda guida:** chi è stato il pilota più dominante negli anni selezionati?")


# ---- FILTRI SIDEBAR ---- #
st.sidebar.header("Filtri base")

year_min = int(df["year"].min())
year_max = int(df["year"].max())

year_start, year_end = st.sidebar.slider(
    "Intervallo di stagioni",
    min_value=year_min,
    max_value=year_max,
    value=(year_max - 3, year_max),
    step=1,
)

drivers_list = sorted(df["driver_name"].unique())
teams_list = sorted(df["team"].unique())
gps_list = sorted(df["name"].unique())

selected_drivers = st.sidebar.multiselect(
    "Piloti (opzionale)",
    drivers_list,
    default=[],
)

selected_teams = st.sidebar.multiselect(
    "Team (opzionale)",
    teams_list,
    default=[],
)

# CHALLENGE 1: Filtri avanzati nella sidebar
# Qui sotto c'è una possibile soluzione già pronta:
# nella lezione puoi mostrare prima un placeholder e poi arrivare a questo codice.
with st.sidebar.expander("Filtri avanzati"):
    st.caption(
        "💡 Challenge 1: qui vanno i filtri avanzati "
        "(GP specifici, solo risultati a punti -> usare st.checkbox(), fascia di griglia)."
    )
    # TODO (challenge): aggiungi qui:
    # - un multiselect per scegliere uno o più GP (usando gps_list)
    # - una checkbox 'Solo risultati a punti'
    # - una selectbox per la fascia di griglia di partenza

df_race = apply_filters(
    df=df,
    year_start=year_start,
    year_end=year_end,
    selected_drivers=selected_drivers,
    selected_teams=selected_teams,
)

st.sidebar.markdown("---")
st.sidebar.write(f"**Righe filtrate:** {len(df_race)}")
st.sidebar.write(f"**Gare distinte:** {df_race['raceId'].nunique()}")
st.sidebar.write(f"**Piloti distinti:** {df_race['driverId'].nunique()}")

# ---- KPI ---- #
st.subheader("📊 Panoramica")

wins = df_race[df_race["positionOrder"] == 1]
top3 = df_race[df_race["positionOrder"].between(1, 3)]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Gare selezionate", df_race["raceId"].nunique())
col2.metric("Piloti selezionati", df_race["driverId"].nunique())
col3.metric("Vittorie nel filtro", len(wins))
col4.metric("Podii nel filtro", len(top3))

st.markdown("---")

# ---- GRAFICI PLOTLY ---- #
st.subheader("Top 10 piloti / team (Plotly)")

wins_by_driver = (
    wins.groupby("driver_name")["raceId"]
    .count()
    .reset_index()
    .rename(columns={"raceId": "wins"})
    .sort_values("wins", ascending=False)
    .head(10)
)

fig_drivers = px.bar(
    wins_by_driver,
    x="driver_name",
    y="wins",
    title="Top 10 piloti per numero di vittorie",
)
fig_drivers.update_layout(xaxis_title="Pilota", yaxis_title="Vittorie")

col_a, col_b = st.columns(2)
col_a.plotly_chart(fig_drivers, use_container_width=True)

# CHALLENGE 2: grafico Plotly "Top 10 team per punti"
# Hint:
# - costruisci points_by_team raggruppando df_race per "team" e sommando i punti
# - ordina in modo decrescente e prendi i primi 10
# - crea un bar chart simile a quello dei piloti (x="team", y="points")
# - visualizza il grafico in col_b.plotly_chart(fig_teams, use_container_width=True)
with col_b:
    st.info(
        "💡 Challenge 2: aggiungi qui un grafico Plotly "
        '"Top 10 team per punti" usando i dati filtrati (df_race).'
    )

st.markdown("---")

# ---- MATPLOTLIB + SEABORN ---- #
st.subheader("📈 Altre viste: Matplotlib & Seaborn")

col_c, col_d = st.columns(2)

# ---------------- MATPLOTLIB ---------------- #
with col_c:
    st.markdown("**Quanto è raro andare a podio? (Matplotlib)**")

    df_cat = df_race.copy()

    # creiamo una categoria di risultato più leggibile
    df_cat["result_band"] = pd.cut(
        df_cat["positionOrder"],
        bins=[0, 1, 3, 10, 100],
        labels=[
            "Vittoria (P1)",
            "Podio (P2–P3)",
            "Zona punti (P4–P10)",
            "Fuori punti (>P10)",
        ],
        include_lowest=True,
    )

    counts = (
        df_cat["result_band"]
        .value_counts()
        .reindex(
            [
                "Vittoria (P1)",
                "Podio (P2–P3)",
                "Zona punti (P4–P10)",
                "Fuori punti (>P10)",
            ]
        )
    )

    fig_mat, ax = plt.subplots(figsize=(5, 3))
    ax.bar(counts.index.astype(str), counts.values)
    ax.set_xlabel("Categoria di risultato")
    ax.set_ylabel("Numero di volte")
    ax.set_title("Distribuzione delle categorie di risultato")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")

    # piccole etichette sopra le barre
    max_val = counts.values.max() if len(counts) else 0
    for i, v in enumerate(counts.values):
        ax.text(
            i,
            v + max_val * 0.01,
            str(v),
            ha="center",
            va="bottom",
            fontsize=8,
        )

    st.pyplot(fig_mat)
    st.caption(
        "Vediamo quante volte i piloti, con i filtri attuali, "
        "vincono, vanno a podio, restano in zona punti o finiscono fuori dai punti."
    )

# ---------------- SEABORN ---------------- #
with col_d:
    st.markdown("**Partire davanti aiuta davvero? (Seaborn)**")

    # CHALLENGE 3: grafico Seaborn "probabilità di andare a punti" in base alla griglia
    # Hint:
    # - filtra df_race sulle griglie tra 1 e 20
    #   df_prob = df_race[df_race["grid"].between(1, 20)].copy()
    # - crea una colonna booleana "scored_points" = points > 0
    # - raggruppa per "grid" e calcola la media di scored_points
    #   prob_by_grid = df_prob.groupby("grid")["scored_points"].mean().reset_index()
    # - usa sns.lineplot(data=prob_by_grid, x="grid", y="scored_points", marker="o")
    # - imposta l'asse y tra 0 e 1 e inverti l'asse x (P1 a sinistra)
    st.info(
        "💡 Challenge 3: qui va il grafico Seaborn che mostra la probabilità "
        "di andare a punti in base alla posizione di partenza (griglia 1–20)."
    )

st.markdown("---")

# ---- DATI GREZZI ---- #
st.subheader("📄 Risultati gara (dati grezzi)")

st.dataframe(
    df_race[
        ["year", "name", "driver_name", "team", "grid",
         "positionOrder", "points"]
    ].sort_values(["year", "name", "positionOrder"])
)


# --- CHALLENGE 4 (opzionale): Δ punti per team OPPURE boxplot ---

st.subheader("Analisi avanzate sulla performance dei team / griglia")

st.caption(
    "💡 Challenge 4 (opzionale): scegli una delle due strade (o entrambe):\n"
    "- A) grafico Plotly del Δ punti per team tra primo e ultimo anno selezionati\n"
    "- B) boxplot Seaborn + Matplotlib sulle posizioni finali Top 1–5 vs 11–20"
)

# Variante A) Δ punti per team (Plotly)
st.markdown("**Variante A – Δ punti per team (Plotly)**")

# Hint:
# - prendi gli anni presenti dopo i filtri: years_in_data = sorted(df_race['year'].unique())
# - se ci sono almeno 2 anni, definisci first_year e last_year
# - filtra df_race su questi due anni e calcola i punti totali per team e anno
# - fai un pivot con righe=team, colonne=anno, valori=punti
# - crea una colonna 'delta' = punti_last_year - punti_first_year
# - costruisci un bar chart Plotly con x=team, y=delta, color=delta
st.info(
    "👉 TODO Challenge 4A: implementa qui il grafico Plotly che mostra la "
    "variazione di punti per team tra il primo e l'ultimo anno selezionati."
)

# Variante B) Boxplot Top 1–5 vs 11–20
st.markdown("**Variante B – Boxplot Top 1–5 vs 11–20 (Seaborn + Matplotlib)**")

# Hint:
# - filtra df_race sulle griglie tra 1 e 20
# - crea una colonna 'group' con due categorie: 'Top 1–5' e '11–20' usando pd.cut
# - disegna un boxplot con sns.boxplot(data=..., x='group', y='positionOrder')
# - inverti l'asse y (posizione 1 è migliore di 20)
st.info(
    "👉 TODO Challenge 4B: implementa qui un boxplot che confronta le posizioni "
    "finali dei piloti partiti in Top 1–5 vs quelli partiti 11–20."
)
