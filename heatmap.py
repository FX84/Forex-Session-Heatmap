#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
heatmap.py — Анализ волатильности и доходности Forex по торговым сессиям и дням недели.
Функционал:
- Загрузка котировок Forex через yfinance.
- Ресемплинг до нужного таймфрейма.
- Определение торговых сессий (Asia / London / NY или пользовательские).
- Расчёт метрик (volatility, return).
- Агрегация по символам, сессиям и дням недели.
- Сохранение CSV + построение тепловых карт.
"""

import argparse
import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
import pytz
from datetime import datetime, time


# ---------------------------------------------------------
# ---------------------- ARGUMENTS -------------------------
# ---------------------------------------------------------

def parse_args():
    """Парсинг аргументов командной строки."""
    parser = argparse.ArgumentParser(description="Forex Session Heatmap Generator")

    parser.add_argument("--symbols", "-s", nargs="+", required=True,
                        help="Список тикеров Forex, например: EURUSD=X GBPUSD=X")
    parser.add_argument("--start", required=True, help="Дата начала периода YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="Дата конца периода YYYY-MM-DD")

    parser.add_argument("--timeframe", "-tf", type=int, default=60,
                        help="Таймфрейм в минутах (по умолчанию 60)")
    parser.add_argument("--tz", type=str, default="Europe/London",
                        help="Часовой пояс для определения торговых сессий")

    parser.add_argument("--metrics", nargs="+", default=["volatility", "return"],
                        choices=["volatility", "return", "count"],
                        help="Метрики для расчёта (по умолчанию: volatility return)")

    parser.add_argument("--sessions", type=str, default=None,
                        help="Пользовательские сессии. Пример: \"Asia=00:00-07:00;London=07:00-16:00;NY=16:00-23:00\"")

    parser.add_argument("--output-dir", type=str, default="./output",
                        help="Директория для сохранения результатов")

    parser.add_argument("--no-plots", action="store_true",
                        help="Не строить графики (только CSV)")

    parser.add_argument("--verbose", action="store_true",
                        help="Подробный вывод в консоль")

    return parser.parse_args()


# ---------------------------------------------------------
# --------------------- SESSION PARSER ---------------------
# ---------------------------------------------------------

def parse_sessions(session_str, default_tz):
    """
    Парсинг пользовательских сессий.
    Формат: "Asia=00:00-08:00;London=08:00-16:00;NY=16:00-23:59"
    Возвращает dict: { name: (start_time, end_time) }
    """

    # Если пользователь не задал сессии — используем стандарт
    if session_str is None:
        return {
            "Asia": (time(0, 0), time(8, 0)),
            "London": (time(8, 0), time(16, 0)),
            "NewYork": (time(16, 0), time(23, 59))
        }

    sessions = {}
    for part in session_str.split(";"):
        if "=" not in part:
            continue
        name, interval = part.split("=")
        start_s, end_s = interval.split("-")
        st_h, st_m = map(int, start_s.split(":"))
        en_h, en_m = map(int, end_s.split(":"))
        sessions[name] = (time(st_h, st_m), time(en_h, en_m))

    return sessions


# ---------------------------------------------------------
# ---------------------- DATA LOADING ----------------------
# ---------------------------------------------------------

def download_data(symbols, start, end, timeframe, verbose=False):
    """
    Загрузка данных через yfinance.
    Возвращает dict[symbol] = DataFrame.
    """

    # Соответствие таймфрейма минут к строке интервала yfinance
    interval_map = {1: "1m", 5: "5m", 15: "15m", 30: "30m", 60: "60m", 240: "4h", 1440: "1d"}
    interval = interval_map.get(timeframe, None)

    data = {}

    for symbol in symbols:
        if verbose:
            print(f"[INFO] Загружаю {symbol} ...")

        try:
            if interval:
                df = yf.download(symbol, start=start, end=end, interval=interval, progress=False)
            else:
                # Если нет прямого интервала — берём 1h и сами ресемплим далее
                df = yf.download(symbol, start=start, end=end, interval="60m", progress=False)

            if df.empty:
                print(f"[WARNING] Нет данных по {symbol}. Пропускаю.")
                continue

            df.dropna(inplace=True)
            df["symbol"] = symbol
            data[symbol] = df

        except Exception as e:
            print(f"[ERROR] Не удалось загрузить {symbol}: {e}")

    return data


# ---------------------------------------------------------
# ---------------------- RESAMPLING ------------------------
# ---------------------------------------------------------

def resample_data(df, timeframe):
    """
    Ресемплинг в нужный таймфрейм.
    Вход: DataFrame с OHLC
    """

    rule = f"{timeframe}min"

    df_res = pd.DataFrame()
    df_res["Open"] = df["Open"].resample(rule).first()
    df_res["High"] = df["High"].resample(rule).max()
    df_res["Low"] = df["Low"].resample(rule).min()
    df_res["Close"] = df["Close"].resample(rule).last()
    df_res["Volume"] = df["Volume"].resample(rule).sum()

    df_res.dropna(inplace=True)
    df_res["symbol"] = df["symbol"].iloc[0]

    return df_res


# ---------------------------------------------------------
# ------------------ TIME FEATURES ADDING -----------------
# ---------------------------------------------------------

def add_time_features(df, tz, sessions_def):
    """
    Конвертация в tz, добавление дня недели и торговой сессии.
    """

    # Приводим индекс к таймзоне
    if df.index.tz is None:
        df = df.tz_localize("UTC")

    df = df.tz_convert(tz)

    df["weekday"] = df.index.dayofweek  # 0=Mon … 6=Sun

    # Функция определения сессии по времени бара
    def detect_session(t):
        t_local = t.time()
        for name, (start_t, end_t) in sessions_def.items():
            if start_t <= t_local < end_t:
                return name
        return None  # бара нет ни в одной сессии

    df["session"] = [detect_session(ts) for ts in df.index]

    # Удаляем бары вне торговых сессий
    df = df[df["session"].notna()]

    return df


# ---------------------------------------------------------
# --------------------- METRIC COMPUTING ------------------
# ---------------------------------------------------------

def compute_bar_metrics(df):
    """Добавление volatility и return."""
    df["volatility"] = df["High"] - df["Low"]
    df["return"] = (df["Close"] - df["Open"]) / df["Open"]
    return df


# ---------------------------------------------------------
# --------------------- AGGREGATION ------------------------
# ---------------------------------------------------------

def aggregate_metrics(df_all, metrics):
    """
    Агрегация метрик по symbol, session, weekday.
    """

    group = df_all.groupby(["symbol", "session", "weekday"])

    agg_dict = {}
    if "volatility" in metrics:
        agg_dict["mean_volatility"] = ("volatility", "mean")
    if "return" in metrics:
        agg_dict["mean_return"] = ("return", "mean")

    # Всегда считаем count
    agg_dict["count"] = ("Close", "size")

    agg = group.agg(**agg_dict).reset_index()

    return agg


# ---------------------------------------------------------
# ----------------------- PIVOT BUILDING ------------------
# ---------------------------------------------------------

def build_pivot_tables(agg_df, metrics):
    """
    Построение pivot-таблиц для heatmap.
    Возвращает dict[(symbol, metric)] = DataFrame.
    """

    result = {}

    weekday_map = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
    agg_df["weekday_label"] = agg_df["weekday"].map(weekday_map)

    for symbol in agg_df["symbol"].unique():
        df_s = agg_df[agg_df["symbol"] == symbol]

        for metric in metrics:
            col = "mean_volatility" if metric == "volatility" else \
                ("mean_return" if metric == "return" else "count")

            pivot = df_s.pivot_table(
                index="weekday_label",
                columns="session",
                values=col
            )

            # Упорядочиваем дни недели
            pivot = pivot.reindex(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])

            result[(symbol, metric)] = pivot

    return result


# ---------------------------------------------------------
# ------------------------ PLOTTING ------------------------
# ---------------------------------------------------------

def plot_heatmap(pivot_df, symbol, metric, output_dir, title_params):
    """Рисуем и сохраняем heatmap."""

    plt.figure(figsize=(7, 5))
    plt.imshow(pivot_df, aspect="auto", interpolation="nearest")
    plt.colorbar(label=metric)

    plt.xticks(range(len(pivot_df.columns)), pivot_df.columns)
    plt.yticks(range(len(pivot_df.index)), pivot_df.index)

    plt.title(f"{symbol} — {metric} Heatmap\n"
              f"{title_params.get('start')} → {title_params.get('end')} | TF={title_params.get('tf')}m")

    out_path = os.path.join(output_dir, f"{symbol}_{metric}_heatmap.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# ---------------------------------------------------------
# ---------------------------- MAIN ------------------------
# ---------------------------------------------------------

def main():
    args = parse_args()

    # Создаём директорию вывода
    os.makedirs(args.output_dir, exist_ok=True)

    # Парсим даты
    try:
        pd.to_datetime(args.start)
        pd.to_datetime(args.end)
    except Exception:
        print("[ERROR] Неверный формат дат. Используйте YYYY-MM-DD")
        sys.exit(1)

    # Парсим торговые сессии
    sessions_def = parse_sessions(args.sessions, args.tz)

    # Загрузка данных
    data = download_data(args.symbols, args.start, args.end, args.timeframe, verbose=args.verbose)

    if not data:
        print("[ERROR] Не удалось загрузить данные ни по одному символу.")
        sys.exit(1)

    # Обработка всех символов
    frames = []

    for symbol, df in data.items():

        # Ресемплинг
        df_res = resample_data(df, args.timeframe)

        # Добавление признаков времени
        df_res = add_time_features(df_res, args.tz, sessions_def)

        if df_res.empty:
            print(f"[WARNING] Нет данных в торговых сессиях по {symbol}. Пропускаю.")
            continue

        # Расчёт метрик
        df_res = compute_bar_metrics(df_res)

        frames.append(df_res)

    if not frames:
        print("[ERROR] После фильтрации данные отсутствуют.")
        sys.exit(1)

    # Объединяем всё
    full_df = pd.concat(frames)

    # Агрегация
    agg_df = aggregate_metrics(full_df, args.metrics)

    # Сохраняем общий CSV
    agg_df.to_csv(os.path.join(args.output_dir, "heatmap_aggregated.csv"), index=False)

    # Построение pivot-таблиц
    pivots = build_pivot_tables(agg_df, args.metrics)

    # Сохранение pivot CSV + построение heatmap
    for (symbol, metric), pivot_df in pivots.items():

        # CSV
        pivot_df.to_csv(os.path.join(args.output_dir, f"{symbol}_{metric}_pivot.csv"))

        # Heatmap
        if not args.no_plots:
            plot_heatmap(
                pivot_df,
                symbol,
                metric,
                args.output_dir,
                {"start": args.start, "end": args.end, "tf": args.timeframe}
            )

    print("\n[OK] Готово! Файлы сохранены в:", args.output_dir)


# ---------------------------------------------------------
# ---------------------- SCRIPT ENTRY ----------------------
# ---------------------------------------------------------

if __name__ == "__main__":
    main()