"""Descarga y carga de datos de football-data.co.uk (La Liga = SP1)."""
import datetime as dt
import io
import os

import numpy as np
import pandas as pd
import requests

BASE = "https://www.football-data.co.uk/mmz4281/{temp}/SP1.csv"
FIXTURES = "https://www.football-data.co.uk/fixtures.csv"
PRIMERA_TEMPORADA = 2017  # 2017-18
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARPETA_RAW = os.path.join(RAIZ, "data", "raw")


def codigo_temporada(anio_inicio):
    return f"{anio_inicio % 100:02d}{(anio_inicio + 1) % 100:02d}"


def anio_temporada_actual(hoy=None):
    hoy = hoy or dt.date.today()
    return hoy.year if hoy.month >= 7 else hoy.year - 1


def temporadas(hoy=None):
    return [codigo_temporada(a) for a in range(PRIMERA_TEMPORADA, anio_temporada_actual(hoy) + 1)]


def descargar(forzar_todo=False):
    """Descarga los CSV. Las temporadas pasadas solo si no existen; la actual y los fixtures siempre."""
    os.makedirs(CARPETA_RAW, exist_ok=True)
    temps = temporadas()
    for t in temps:
        ruta = os.path.join(CARPETA_RAW, f"SP1_{t}.csv")
        if os.path.exists(ruta) and t != temps[-1] and not forzar_todo:
            continue
        r = requests.get(BASE.format(temp=t), timeout=60, headers={"User-Agent": "corners-model/1.0"})
        if r.status_code == 200 and len(r.content) > 500:
            with open(ruta, "wb") as f:
                f.write(r.content)
            print("descargado", t)
        else:
            print("AVISO: no se pudo descargar", t, r.status_code)
    r = requests.get(FIXTURES, timeout=60, headers={"User-Agent": "corners-model/1.0"})
    if r.status_code == 200:
        with open(os.path.join(CARPETA_RAW, "fixtures.csv"), "wb") as f:
            f.write(r.content)
        print("descargado fixtures")


def _leer(ruta):
    with open(ruta, "rb") as f:
        crudo = f.read()
    try:
        texto = crudo.decode("utf-8-sig")
    except UnicodeDecodeError:
        texto = crudo.decode("latin-1")
    df = pd.read_csv(io.StringIO(texto))
    df.columns = [c.strip().lstrip("﻿") for c in df.columns]
    df = df.dropna(subset=["HomeTeam", "AwayTeam"]).copy()
    df["fecha"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
    return df


def _primera_col(df, opciones):
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for c in opciones:
        if c in df.columns:
            out = out.fillna(pd.to_numeric(df[c], errors="coerce"))
    return out


def _cuotas(df, cierre=True):
    """Probabilidades sin margen de 1X2 y de over 2.5 goles (cierre si existe, si no apertura)."""
    if cierre:
        h = _primera_col(df, ["AvgCH", "PSCH", "B365CH", "BbAvH", "AvgH", "B365H"])
        d = _primera_col(df, ["AvgCD", "PSCD", "B365CD", "BbAvD", "AvgD", "B365D"])
        a = _primera_col(df, ["AvgCA", "PSCA", "B365CA", "BbAvA", "AvgA", "B365A"])
        o = _primera_col(df, ["AvgC>2.5", "PC>2.5", "B365C>2.5", "BbAv>2.5", "Avg>2.5", "B365>2.5"])
        u = _primera_col(df, ["AvgC<2.5", "PC<2.5", "B365C<2.5", "BbAv<2.5", "Avg<2.5", "B365<2.5"])
    else:
        h = _primera_col(df, ["AvgH", "B365H", "PSH"])
        d = _primera_col(df, ["AvgD", "B365D", "PSD"])
        a = _primera_col(df, ["AvgA", "B365A", "PSA"])
        o = _primera_col(df, ["Avg>2.5", "B365>2.5", "P>2.5"])
        u = _primera_col(df, ["Avg<2.5", "B365<2.5", "P<2.5"])
    s = 1 / h + 1 / d + 1 / a
    so = 1 / o + 1 / u
    return pd.DataFrame({"p_local": (1 / h) / s, "p_visit": (1 / a) / s, "p_over25": (1 / o) / so}, index=df.index)


def cargar_historico():
    filas = []
    for t in temporadas():
        ruta = os.path.join(CARPETA_RAW, f"SP1_{t}.csv")
        if not os.path.exists(ruta):
            continue
        df = _leer(ruta)
        df = df.dropna(subset=["HC", "AC"])
        m = pd.DataFrame({
            "temporada": t,
            "fecha": df["fecha"],
            "local": df["HomeTeam"].str.strip(),
            "visitante": df["AwayTeam"].str.strip(),
            "cl": df["HC"].astype(int),
            "cv": df["AC"].astype(int),
            "gl": df["FTHG"], "gv": df["FTAG"],
            "tl": df["HS"], "tv": df["AS"],
        })
        m = m.join(_cuotas(df, cierre=True))
        filas.append(m)
    h = pd.concat(filas, ignore_index=True).sort_values("fecha").reset_index(drop=True)
    return h


def cargar_proximos(historico):
    """Partidos de La Liga pendientes según fixtures.csv (con cuotas previas si las hay)."""
    ruta = os.path.join(CARPETA_RAW, "fixtures.csv")
    if not os.path.exists(ruta):
        return pd.DataFrame()
    fx = _leer(ruta)
    fx = fx[fx["Div"] == "SP1"].copy()
    if fx.empty:
        return pd.DataFrame()
    fx["local"] = fx["HomeTeam"].str.strip()
    fx["visitante"] = fx["AwayTeam"].str.strip()
    jugados = set(zip(historico["fecha"].dt.date, historico["local"], historico["visitante"]))
    fx = fx[[ (f.date(), l, v) not in jugados for f, l, v in zip(fx["fecha"], fx["local"], fx["visitante"]) ]]
    fx = fx[fx["fecha"].dt.date >= dt.date.today()]  # los ya jugados que aún no están en el histórico, fuera
    out = pd.DataFrame({"fecha": fx["fecha"], "hora": fx.get("Time", ""), "local": fx["local"], "visitante": fx["visitante"]})
    out = out.join(_cuotas(fx, cierre=False))
    return out.sort_values("fecha").reset_index(drop=True)
