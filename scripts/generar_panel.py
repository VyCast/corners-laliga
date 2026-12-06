"""Entrena el modelo con todos los datos y genera docs/index.html (el panel).

Uso:  python scripts/generar_panel.py            (descarga datos nuevos y genera)
      python scripts/generar_panel.py --sin-descarga
"""
import datetime as dt
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datos  # noqa: E402
from modelo import Modelo, preparar, filas_equipo  # noqa: E402

NOMBRES = {
    "Alaves": "Alavés", "Almeria": "Almería", "Ath Bilbao": "Athletic Club", "Ath Madrid": "Atlético de Madrid",
    "Barcelona": "Barcelona", "Betis": "Real Betis", "Cadiz": "Cádiz", "Celta": "Celta de Vigo", "Eibar": "Eibar",
    "Elche": "Elche", "Espanol": "Espanyol", "Getafe": "Getafe", "Girona": "Girona", "Granada": "Granada",
    "Huesca": "Huesca", "La Coruna": "Deportivo de La Coruña", "Las Palmas": "Las Palmas", "Leganes": "Leganés",
    "Levante": "Levante", "Malaga": "Málaga", "Mallorca": "Mallorca", "Osasuna": "Osasuna", "Oviedo": "Real Oviedo",
    "Real Madrid": "Real Madrid", "Santander": "Racing de Santander", "Sevilla": "Sevilla", "Sociedad": "Real Sociedad",
    "Valencia": "Valencia", "Valladolid": "Real Valladolid", "Vallecano": "Rayo Vallecano", "Villarreal": "Villarreal",
}

# sin cuotas 1X2 el mejor ajuste del backtest fue lam_equipo=64
CFG_CON_CUOTAS = dict()
CFG_SIN_CUOTAS = dict(mercado=False, lam_equipo=64.0)


def ultimos(h, equipo, en_casa, n=10):
    if en_casa:
        g = h[h["local"] == equipo].tail(n)
        return dict(n=len(g), saca=round(float(g["cl"].mean()), 1) if len(g) else None, concede=round(float(g["cv"].mean()), 1) if len(g) else None)
    g = h[h["visitante"] == equipo].tail(n)
    return dict(n=len(g), saca=round(float(g["cv"].mean()), 1) if len(g) else None, concede=round(float(g["cl"].mean()), 1) if len(g) else None)


def main():
    if "--sin-descarga" not in sys.argv:
        datos.descargar()
    h = datos.cargar_historico()
    prox = datos.cargar_proximos(h)
    p = preparar(h)
    filas = filas_equipo(p)
    corte = pd.Timestamp(dt.date.today()) + pd.Timedelta(days=1)
    temp_actual = h["temporada"].max()
    equipos_actuales = sorted(set(h.loc[h["temporada"] == temp_actual, "local"]) | set(h.loc[h["temporada"] == temp_actual, "visitante"])
                              | set(prox.get("local", [])) | set(prox.get("visitante", [])))
    m1 = Modelo(CFG_CON_CUOTAS).ajustar(filas, corte, equipos_actuales)
    m2 = Modelo(CFG_SIN_CUOTAS).ajustar(filas, corte, equipos_actuales)
    with open(os.path.join(datos.RAIZ, "resultados", "calibracion.json"), encoding="utf-8") as f:
        cal = json.load(f)

    hs = h.sort_values("fecha")
    equipos = {}
    for e in equipos_actuales:
        equipos[e] = dict(nombre=NOMBRES.get(e, e), casa=ultimos(hs, e, True), fuera=ultimos(hs, e, False))

    partidos = []
    for _, r in prox.iterrows():
        partidos.append(dict(fecha=r["fecha"].strftime("%Y-%m-%d"), hora=str(r["hora"]) if isinstance(r["hora"], str) else "",
                             local=r["local"], visitante=r["visitante"],
                             p_local=None if pd.isna(r["p_local"]) else round(float(r["p_local"]), 4),
                             p_visit=None if pd.isna(r["p_visit"]) else round(float(r["p_visit"]), 4),
                             p_over25=None if pd.isna(r["p_over25"]) else round(float(r["p_over25"]), 4)))
    # predicción de control (Python) para verificar que el panel calcula lo mismo
    if len(prox):
        pp = prox.copy()
        pp["temporada"] = temp_actual
        pp["asc_l"] = pp["asc_v"] = 0.0
        pp["desc_l"] = pp["desc_v"] = 7
        fp = filas_equipo(pp)
        mu = m1.predecir(fp)
        n = len(pp)
        for i, pa in enumerate(partidos):
            pa["control_mu"] = [round(float(mu[i]), 3), round(float(mu[n + i]), 3)]

    media_liga = hs[hs["temporada"] == temp_actual]
    salida = dict(
        generado=dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        ultimo_partido=hs["fecha"].max().strftime("%Y-%m-%d"),
        temporada=f"20{temp_actual[:2]}-{temp_actual[2:]}",
        partidos_historico=int(len(hs)),
        media_liga=dict(total=round(float((media_liga["cl"] + media_liga["cv"]).mean()), 2),
                        local=round(float(media_liga["cl"].mean()), 2), visitante=round(float(media_liga["cv"].mean()), 2)),
        modelo_cuotas=m1.parametros(),
        modelo_sin_cuotas=m2.parametros(),
        k_equipo=cal["k_equipo"], k_total=cal["k_total"],
        calibracion=dict(partidos=cal["partidos"], desde=cal["desde"], hasta=cal["hasta"],
                         total=cal["calibracion_total"], equipo=cal["calibracion_equipo"]),
        equipos=equipos,
        partidos=partidos,
    )
    plantilla = open(os.path.join(datos.RAIZ, "scripts", "plantilla.html"), encoding="utf-8").read()
    html = plantilla.replace("/*__DATOS__*/null", json.dumps(salida, ensure_ascii=False))
    os.makedirs(os.path.join(datos.RAIZ, "docs"), exist_ok=True)
    with open(os.path.join(datos.RAIZ, "docs", "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Panel generado: {len(partidos)} partidos próximos, {len(equipos)} equipos, último partido {salida['ultimo_partido']}")


if __name__ == "__main__":
    main()
