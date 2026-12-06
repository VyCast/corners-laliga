"""Backtest semana a semana: para cada jornada se entrena SOLO con partidos anteriores
y se predice esa jornada. Compara variantes del modelo."""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datos  # noqa: E402
from modelo import Modelo, preparar, filas_equipo, ajustar_k, nb_loglik, nb_pmf, pmf_total  # noqa: E402

TEMPORADAS_TEST = ["2122", "2223", "2324", "2425", "2526", "2627"]


def correr(p, filas, cfg, desde_temp):
    test = p[p["temporada"] >= desde_temp]
    semanas = (test["fecha"] - pd.to_timedelta(test["fecha"].dt.day_of_week, unit="D")).dt.normalize()
    preds = []
    for s in sorted(semanas.unique()):
        idx = test.index[semanas == s]
        corte = pd.Timestamp(s)
        entreno = filas[filas["fecha"] < corte]
        m = Modelo(cfg).ajustar(entreno, corte, equipos_extra=set(p.loc[idx, "local"]) | set(p.loc[idx, "visitante"]))
        fp = filas_equipo(p.loc[idx].reset_index(drop=True))
        mu = m.predecir(fp)
        n = len(idx)
        preds.append(pd.DataFrame({"i": idx, "mu_l": mu[:n], "mu_v": mu[n:]}))
    out = pd.concat(preds).set_index("i")
    return p.loc[out.index].join(out)


def evaluar(r, nombre):
    y = np.concatenate([r["cl"], r["cv"]])
    mu = np.concatenate([r["mu_l"], r["mu_v"]])
    k = ajustar_k(y, mu)
    ll_eq = nb_loglik(y, mu, k).mean()
    tot = (r["cl"] + r["cv"]).values
    pt = pmf_total(r["mu_l"].values, r["mu_v"].values, k)
    ll_tot = np.log(np.clip(pt[np.arange(len(tot)), np.minimum(tot, 40)], 1e-12, 1)).mean()
    rmse = np.sqrt(np.mean((tot - (r["mu_l"] + r["mu_v"])) ** 2))
    return dict(variante=nombre, k_equipo=round(k, 1), ll_equipo=round(ll_eq, 4), ll_total=round(ll_tot, 4), rmse_total=round(rmse, 3))


VARIANTES = {
    "base (equipos + local)": dict(mercado=False, estadio=False, ascendido=False, descanso=False),
    "+ cuotas (favorito/goles)": dict(mercado=True, estadio=False, ascendido=False, descanso=False),
    "+ cuotas + estadio": dict(mercado=True, estadio=True, ascendido=False, descanso=False),
    "+ cuotas + ascendido + descanso": dict(mercado=True, estadio=False, ascendido=True, descanso=True),
    "completo (cuotas+estadio+asc+desc)": dict(mercado=True, estadio=True, ascendido=True, descanso=True),
    "completo + local propio": dict(mercado=True, estadio=True, ascendido=True, descanso=True, local_propio=True),
    "sin cuotas (estadio+asc+desc)": dict(mercado=False, estadio=True, ascendido=True, descanso=True),
}


if __name__ == "__main__":
    h = datos.cargar_historico()
    p = preparar(h)
    filas = filas_equipo(p)
    # referencia: la media de la liga (lo que haría alguien sin modelo)
    res = []
    modo = sys.argv[1] if len(sys.argv) > 1 else "variantes"
    if modo == "variantes":
        variantes = VARIANTES
    elif modo == "tiros":
        sin = dict(estadio=False, ascendido=False, descanso=False)
        variantes = {
            "cuotas": dict(sin, mercado=True),
            "cuotas + tiros": dict(sin, mercado=True, tiros=True),
            "tiros (sin cuotas)": dict(sin, mercado=False, tiros=True),
        }
    elif modo == "vida":
        extra = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
        sin = dict(estadio=False, ascendido=False, descanso=False, mercado=True, **extra)
        variantes = {f"vida_media={v} lam={l}": dict(sin, vida_media=v, lam_equipo=l) for v in (150, 240, 365) for l in (4.0, 8.0, 16.0)}
    else:
        variantes = {"final": {}}
    for nombre, cfg in variantes.items():
        t0 = time.time()
        r = correr(p, filas, cfg, TEMPORADAS_TEST[0])
        e = evaluar(r, nombre)
        e["seg"] = round(time.time() - t0, 1)
        print(e, flush=True)
        res.append(e)
        if modo == "final":
            r.to_csv(os.path.join(datos.RAIZ, "data", "backtest_predicciones.csv"), index=False)
    # baseline media de liga
    r = correr(p, filas, dict(mercado=False, estadio=False, ascendido=False, descanso=False, lam_equipo=1e6), TEMPORADAS_TEST[0])
    print(evaluar(r, "solo media de la liga"))
