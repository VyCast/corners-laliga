"""Comprueba la calibración del backtest y guarda el resumen para el panel."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datos  # noqa: E402
from modelo import ajustar_k, nb_pmf, pmf_total  # noqa: E402

r = pd.read_csv(os.path.join(datos.RAIZ, "data", "backtest_predicciones.csv"), parse_dates=["fecha"])
y = np.concatenate([r["cl"], r["cv"]])
mu = np.concatenate([r["mu_l"], r["mu_v"]])
k = ajustar_k(y, mu)
tot = (r["cl"] + r["cv"]).values
mut = (r["mu_l"] + r["mu_v"]).values
print("partidos", len(r), "k_equipo", round(k, 2))
print("correlación residuos local/visitante:", round(np.corrcoef(r["cl"] - r["mu_l"], r["cv"] - r["mu_v"])[0, 1], 3))
print("media real total %.2f  media predicha %.2f" % (tot.mean(), mut.mean()))

# total: convolución de dos NB vs NB directa sobre el total
pt_conv = pmf_total(r["mu_l"].values, r["mu_v"].values, k)
k_tot = ajustar_k(tot, mut)
pt_nb = nb_pmf(mut, k_tot)
ll = lambda pm: np.log(np.clip(pm[np.arange(len(tot)), np.minimum(tot, 40)], 1e-12, 1)).mean()
print("ll total convolución %.4f | NB directa (k=%.1f) %.4f" % (ll(pt_conv), k_tot, ll(pt_nb)))
usar_conv = ll(pt_conv) >= ll(pt_nb)
pt = pt_conv if usar_conv else pt_nb


def tabla(pm, real, lineas, nombre):
    filas = []
    ps, hs = [], []
    for L in lineas:
        p_over = pm[:, int(np.floor(L)) + 1:].sum(axis=1)
        ps.append(p_over)
        hs.append((real > L).astype(float))
        ps.append(1 - p_over)
        hs.append((real < L).astype(float))
    p = np.concatenate(ps)
    h = np.concatenate(hs)
    cortes = [0, .2, .3, .4, .5, .6, .7, .8, 1.01]
    for a, b in zip(cortes[:-1], cortes[1:]):
        m = (p >= a) & (p < b)
        if m.sum() >= 30:
            filas.append(dict(rango=f"{int(a*100)}-{min(int(b*100),100)}%", n=int(m.sum()), dijimos=round(float(p[m].mean()) * 100, 1), paso=round(float(h[m].mean()) * 100, 1)))
    print(nombre)
    for f in filas:
        print("  ", f)
    return filas


cal_total = tabla(pt, tot, [7.5, 8.5, 9.5, 10.5, 11.5, 12.5], "TOTAL")
pm_eq = nb_pmf(mu, k)
cal_eq = tabla(pm_eq, y, [2.5, 3.5, 4.5, 5.5, 6.5], "POR EQUIPO")

# por temporada (¿se mantiene en el tiempo?)
for t, g in r.groupby("temporada"):
    tt = (g["cl"] + g["cv"]).values
    print("temporada", t, "media real %.2f pred %.2f" % (tt.mean(), (g["mu_l"] + g["mu_v"]).mean()))

res = dict(k_equipo=round(float(k), 3), k_total=round(float(k_tot), 3), total_convolucion=bool(usar_conv),
           partidos=int(len(r)), desde=str(r["fecha"].min().date()), hasta=str(r["fecha"].max().date()),
           calibracion_total=cal_total, calibracion_equipo=cal_eq)
with open(os.path.join(datos.RAIZ, "resultados", "calibracion.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("guardado resultados/calibracion.json")
