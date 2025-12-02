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
    selected_gps: list[str],
    only_points: bool,
    grid_choice: str,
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

    # GP / circuiti
    if selected_gps:
        df_filtered = df_filtered[df_filtered["name"].isin(selected_gps)]

    # solo risultati a punti
    if only_points:
        df_filtered = df_filtered[df_filtered["points"] > 0]

    # fascia di griglia
    if grid_choice == "Top 5 (1–5)":
        df_filtered = df_filtered[df_filtered["grid"].between(1, 5)]
    elif grid_choice == "6–10":
        df_filtered = df_filtered[df_filtered["grid"].between(6, 10)]
    elif grid_choice == "11–20":
        df_filtered = df_filtered[df_filtered["grid"].between(11, 20)]
    elif grid_choice == "Oltre 20":
        df_filtered = df_filtered[df_filtered["grid"] > 20]

    # teniamo solo risultati classificati
    df_race = df_filtered[df_filtered["positionOrder"].notna()]
    return df_race


# ---------------- MAIN APP ---------------- #

df = load_data()

st.title("🏎️ F1 Dashboard – World Championship")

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

with st.sidebar.expander("Filtri avanzati"):
    selected_gps = st.multiselect(
        "Gran Premi (opzionale)",
        gps_list,
        default=[],
    )

    only_points = st.checkbox(
        "Solo risultati a punti",
        value=False,
    )

    grid_choice = st.selectbox(
        "Fascia di griglia di partenza",
        ["Tutte", "Top 5 (1–5)", "6–10", "11–20", "Oltre 20"],
    )

df_race = apply_filters(
    df=df,
    year_start=year_start,
    year_end=year_end,
    selected_drivers=selected_drivers,
    selected_teams=selected_teams,
    selected_gps=selected_gps,
    only_points=only_points,
    grid_choice=grid_choice,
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

points_by_team = (
    df_race.groupby("team")["points"]
    .sum()
    .reset_index()
    .sort_values("points", ascending=False)
    .head(10)
)

fig_drivers = px.bar(
    wins_by_driver,
    x="driver_name",
    y="wins",
    title="Top 10 piloti per numero di vittorie",
)
fig_drivers.update_layout(xaxis_title="Pilota", yaxis_title="Vittorie")

fig_teams = px.bar(
    points_by_team,
    x="team",
    y="points",
    title="Top 10 team per punti",
)
fig_teams.update_layout(xaxis_title="Team", yaxis_title="Punti")

col_a, col_b = st.columns(2)
col_a.plotly_chart(fig_drivers, use_container_width=True)
col_b.plotly_chart(fig_teams, use_container_width=True)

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

    # ci concentriamo sulle prime 20 posizioni in griglia
    df_prob = df_race[df_race["grid"].between(1, 20)].copy()
    df_prob["scored_points"] = df_prob["points"] > 0

    prob_by_grid = (
        df_prob.groupby("grid")["scored_points"]
        .mean()
        .reset_index()
    )

    fig_sns, ax2 = plt.subplots(figsize=(5, 3))
    sns.lineplot(
        data=prob_by_grid,
        x="grid",
        y="scored_points",
        marker="o",
        ax=ax2,
    )

    ax2.set_xlabel("Posizione di partenza (grid)")
    ax2.set_ylabel("Probabilità di andare a punti")
    ax2.set_ylim(0, 1)
    ax2.invert_xaxis()  # così la P1 è a sinistra
    ax2.set_title(
        "Probabilità di finire a punti\nin base alla griglia (1–20)"
    )

    st.pyplot(fig_sns)
    st.caption(
        "Ogni punto rappresenta la percentuale di volte in cui chi partiva "
        "in quella posizione è arrivato in zona punti. "
        "Linea decrescente = partire davanti aiuta."
    )

# ---- DATI GREZZI ---- #
st.subheader("📄 Risultati gara (dati grezzi)")

st.dataframe(
    df_race[
        ["year", "name", "driver_name", "team", "grid",
         "positionOrder", "points"]
    ].sort_values(["year", "name", "positionOrder"])
)


# --- SOLUZIONE CHALLENGE PLOTLY ---

st.subheader("Δ Punti per team tra la prima e l'ultima stagione selezionata")

years_in_data = sorted(df_race["year"].unique())

if len(years_in_data) >= 2:
    first_year = years_in_data[0]
    last_year = years_in_data[-1]

    # punti totali per team nei due anni estremi
    points_by_team_year = (
        df_race[df_race["year"].isin([first_year, last_year])]
        .groupby(["team", "year"])["points"]
        .sum()
        .reset_index()
    )

    # trasformiamo in tabella wide: colonne = anni, righe = team
    pivot = (
        points_by_team_year
        .pivot(index="team", columns="year", values="points")
        .fillna(0)
    )

    # calcoliamo la variazione
    pivot["delta"] = pivot[last_year] - pivot[first_year]
    pivot_sorted = pivot.sort_values("delta", ascending=False).reset_index()

    fig_delta = px.bar(
        pivot_sorted,
        x="team",
        y="delta",
        title=f"Variazione punti per team tra {first_year} e {last_year}",
        color="delta",
        color_continuous_scale="RdYlGn",
    )

    fig_delta.update_layout(
        xaxis_title="Team",
        yaxis_title="Δ Punti (ultimo anno - primo anno)",
        xaxis_tickangle=-45,
    )

    st.plotly_chart(fig_delta, use_container_width=True)
else:
    st.info(
        "Per vedere la variazione nel tempo seleziona almeno due stagioni "
        "nell'intervallo anni."
    )


# --- SOLUZIONE CHALLENGE MATPLOTLIB + SEABORN ---

st.subheader("Distribuzione posizioni finali: Top 1–5 vs 11–20 (Seaborn + Matplotlib)")

# consideriamo solo griglie tra 1 e 20
df_box = df_race[df_race["grid"].between(1, 20)].copy()

# creiamo i due gruppi
df_box["group"] = pd.cut(
    df_box["grid"],
    bins=[0, 5, 20],
    labels=["Top 1–5", "11–20"],
    include_lowest=True,
)

df_box = df_box[df_box["group"].notna()]

if not df_box.empty:
    fig_box, ax = plt.subplots(figsize=(5, 3))

    sns.boxplot(
        data=df_box,
        x="group",
        y="positionOrder",
        ax=ax,
    )

    ax.invert_yaxis()  # 1 è meglio di 20
    ax.set_xlabel("Gruppo di partenza")
    ax.set_ylabel("Posizione finale")
    ax.set_title("Distribuzione delle posizioni finali\nTop 1–5 vs 11–20")

    st.pyplot(fig_box)
else:
    st.info("Nessun dato disponibile per le fasce di griglia selezionate.")
