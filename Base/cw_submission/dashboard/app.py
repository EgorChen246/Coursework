"""Интерактивный дашборд курсовой работы без пересчёта моделей."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
HISTORICAL_DIR = APP_DIR.parent / "data" / "historical"
QUOTES_PATH = HISTORICAL_DIR / "moex_stocks_bollinger_target_5d.csv"
VALIDATION_PATH = HISTORICAL_DIR / "validation_model_comparison.csv"
TEST_PATH = HISTORICAL_DIR / "test_model_comparison.csv"

SECTORS = {
    "SBER": "Финансовый сектор",
    "TRNFP": "Нефтегазовый сектор",
    "GAZP": "Нефтегазовый сектор",
    "IRAO": "Электроэнергетика",
    "MGNT": "Ритейл",
    "NMTP": "Транспорт",
}

PATTERNS = {
    "Все события": None,
    "Сжатие": "BB_SQUEEZE",
    "Расширение": "BB_EXPANSION",
    "Пробой вверх": "BB_ABOVE_UPPER",
    "Пробой вниз": "BB_BELOW_LOWER",
}

MODEL_LABELS = {
    "BASE": "Logistic BASE",
    "BASE+BB": "Logistic BASE+BB",
}

EVENT_COLUMNS = [
    "BB_SQUEEZE",
    "BB_EXPANSION",
    "BB_ABOVE_UPPER",
    "BB_BELOW_LOWER",
]


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Загрузить только ранее рассчитанные локальные результаты."""
    missing = [
        str(path)
        for path in (QUOTES_PATH, VALIDATION_PATH, TEST_PATH)
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError("Не найдены файлы: " + ", ".join(missing))

    quotes = pd.read_csv(QUOTES_PATH, parse_dates=["TRADEDATE"])
    validation = pd.read_csv(VALIDATION_PATH)
    test = pd.read_csv(TEST_PATH)

    quotes = quotes.loc[quotes["SECID"].isin(SECTORS)].copy()
    quotes["SECTOR"] = quotes["SECID"].map(SECTORS)
    for column in EVENT_COLUMNS:
        quotes[column] = quotes[column].astype("boolean").fillna(False)

    validation_metrics = validation.loc[
        validation["model"].isin(MODEL_LABELS.values()),
        ["model", "average_precision"],
    ].assign(PERIOD="Validation")
    test_metrics = test.loc[
        test["model"].isin(MODEL_LABELS.values()),
        ["model", "average_precision"],
    ].assign(PERIOD="Test")
    metrics = pd.concat([validation_metrics, test_metrics], ignore_index=True)
    metrics["MODEL_GROUP"] = metrics["model"].map(
        {value: key for key, value in MODEL_LABELS.items()}
    )

    if quotes.duplicated(["SECID", "TRADEDATE"]).any():
        raise ValueError("В котировках найдены повторяющиеся SECID + TRADEDATE")
    return quotes, metrics


def pattern_mask(frame: pd.DataFrame, pattern: str) -> pd.Series:
    """Вернуть маску выбранного паттерна без изменения исходных признаков."""
    column = PATTERNS[pattern]
    if column is None:
        return frame[EVENT_COLUMNS].any(axis=1)
    return frame[column].fillna(False).astype(bool)


def price_figure(frame: pd.DataFrame, events: pd.DataFrame, pattern: str) -> go.Figure:
    """Показать сопоставимую цену, полосы и выбранные события."""
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=frame["TRADEDATE"],
            y=frame["CLOSE_ADJ"],
            name="CLOSE_ADJ",
            line={"color": "#1f4e79", "width": 2},
        )
    )
    figure.add_trace(
        go.Scatter(
            x=frame["TRADEDATE"],
            y=frame["BB_UPPER"],
            name="Верхняя полоса",
            line={"color": "#8da0cb", "width": 1},
        )
    )
    figure.add_trace(
        go.Scatter(
            x=frame["TRADEDATE"],
            y=frame["BB_MID"],
            name="Средняя линия",
            line={"color": "#66a61e", "width": 1, "dash": "dot"},
        )
    )
    figure.add_trace(
        go.Scatter(
            x=frame["TRADEDATE"],
            y=frame["BB_LOWER"],
            name="Нижняя полоса",
            line={"color": "#8da0cb", "width": 1},
            fill="tonexty",
            fillcolor="rgba(141,160,203,0.10)",
        )
    )
    if not events.empty:
        figure.add_trace(
            go.Scatter(
                x=events["TRADEDATE"],
                y=events["CLOSE_ADJ"],
                name=pattern,
                mode="markers",
                marker={"color": "#d95f02", "size": 8, "symbol": "diamond"},
            )
        )
    figure.update_layout(
        title="Скорректированная цена и полосы Боллинджера",
        xaxis_title="Торговая дата",
        yaxis_title="Цена, руб.",
        hovermode="x unified",
        legend_title="Ряд",
        margin={"l": 20, "r": 20, "t": 55, "b": 20},
    )
    return figure


def metrics_figure(metrics: pd.DataFrame):
    """Сравнить глобальные AP без ложной детализации по акциям и датам."""
    plot_data = metrics.copy()
    figure = px.bar(
        plot_data,
        x="MODEL_GROUP",
        y="average_precision",
        color="PERIOD",
        barmode="group",
        text_auto=".3f",
        labels={
            "MODEL_GROUP": "Модель и группа признаков",
            "average_precision": "Average Precision",
            "PERIOD": "Период",
        },
        title="Average Precision на Validation и Test",
    )
    figure.update_yaxes(
        range=[0, max(0.6, plot_data["average_precision"].max() * 1.15)]
    )
    figure.update_layout(margin={"l": 20, "r": 20, "t": 55, "b": 20})
    return figure


st.set_page_config(page_title="Исследование котировок акций", layout="wide")
st.title(
    "Исследование котировок акций для обнаружения волатильных паттернов и рыночных трендов"
)
st.caption("Раздел 2.6. Интерактивное представление ранее рассчитанных результатов")

try:
    quotes_data, model_metrics = load_data()
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.stop()

with st.sidebar:
    st.header("Фильтры")
    sector_options = ["Все секторы"] + sorted(set(SECTORS.values()))
    selected_sector = st.selectbox("Сектор", sector_options)
    available_stocks = [
        stock
        for stock, sector in SECTORS.items()
        if selected_sector == "Все секторы" or sector == selected_sector
    ]
    selected_stock = st.selectbox("Акция", available_stocks)

    stock_data = quotes_data.loc[quotes_data["SECID"].eq(selected_stock)].copy()
    min_date = stock_data["TRADEDATE"].min().date()
    max_date = stock_data["TRADEDATE"].max().date()
    selected_dates = st.date_input(
        "Период дат",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    selected_pattern = st.selectbox("Паттерн", list(PATTERNS))
    selected_model_group = st.radio(
        "Модель / группа признаков",
        list(MODEL_LABELS),
        horizontal=True,
    )
    st.caption(
        "В имеющихся результатах BASE и BASE+BB одновременно обозначают модель "
        "и использованную группу признаков, поэтому это один общий переключатель."
    )

if len(selected_dates) == 2:
    start_date, end_date = pd.Timestamp(selected_dates[0]), pd.Timestamp(
        selected_dates[1]
    )
else:
    start_date = end_date = pd.Timestamp(selected_dates[0])

filtered = stock_data.loc[
    stock_data["TRADEDATE"].between(start_date, end_date)
].sort_values("TRADEDATE")
events = filtered.loc[pattern_mask(filtered, selected_pattern)].copy()

left, middle, right = st.columns(3)
left.metric("Торговых дней", f"{len(filtered):,}".replace(",", " "))
middle.metric("Выбранных событий", f"{len(events):,}".replace(",", " "))
right.metric("Сектор", SECTORS[selected_stock])

st.plotly_chart(
    price_figure(filtered, events, selected_pattern), use_container_width=True
)

if events.empty:
    st.info("В выбранном периоде события данного типа не найдены.")
else:
    st.subheader("Выбранные торговые дни")
    table_columns = [
        "TRADEDATE",
        "CLOSE_ADJ",
        "BB_WIDTH",
        "BB_PCT_B",
        "BB_SQUEEZE",
        "BB_EXPANSION",
        "BB_ABOVE_UPPER",
        "BB_BELOW_LOWER",
    ]
    event_table = events[table_columns].rename(
        columns={
            "TRADEDATE": "Дата",
            "CLOSE_ADJ": "CLOSE_ADJ",
            "BB_WIDTH": "Ширина полос",
            "BB_PCT_B": "%B",
            "BB_SQUEEZE": "Сжатие",
            "BB_EXPANSION": "Расширение",
            "BB_ABOVE_UPPER": "Пробой вверх",
            "BB_BELOW_LOWER": "Пробой вниз",
        }
    )
    st.dataframe(event_table, hide_index=True, use_container_width=True, height=280)

selected_metrics = model_metrics.loc[
    model_metrics["MODEL_GROUP"].eq(selected_model_group)
].set_index("PERIOD")["average_precision"]
st.subheader(f"Выбранная модель и группа признаков: {selected_model_group}")
validation_column, test_column = st.columns(2)
validation_column.metric("Validation AP", f"{selected_metrics.loc['Validation']:.6f}")
test_column.metric("Test AP", f"{selected_metrics.loc['Test']:.6f}")

st.plotly_chart(
    metrics_figure(model_metrics),
    use_container_width=True,
)
st.caption(
    "Метрики моделей рассчитаны глобально на общих выборках Validation и Test. "
    "Они не пересчитываются и не меняются при выборе акции, сектора, периода или паттерна."
)

st.subheader("Интерпретация и ограничения")
st.markdown("""
- BASE использует 31 базовый признак, BASE+BB — те же признаки и семь признаков полос Боллинджера.
- В сохранённых результатах BASE+BB имеет более высокий Average Precision на Validation и Test, но это не доказывает причинное влияние паттернов на цену.
- Построчные вероятности и ошибки классификации не сохранены, поэтому дашборд не приписывает отдельным датам прогнозы модели.
- Отраслевые названия используются как описательный разрез: одна выбранная акция не представляет весь сектор.
- График показывает ранее рассчитанные показатели; приложение не обучает модели и не изменяет исходные файлы.
""")

with st.expander("Как запустить приложение"):
    st.code(
        r"C:\Users\Home\anaconda3\python.exe -m streamlit run Base/dashboard/app.py",
        language="powershell",
    )
    st.caption(
        "Команда через `python -m streamlit` работает, даже если `streamlit.exe` "
        "не добавлен в PATH."
    )
