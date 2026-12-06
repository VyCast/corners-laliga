"""Modelo de corners por equipo: regresión de Poisson ponderada (con penalización ridge)
y distribución binomial negativa para la incertidumbre. Solo numpy/pandas."""
import math

import numpy as np
import pandas as pd

CONFIG_DEFECTO = dict(
    vida_media=365,      # días: un partido de hace un año pesa la mitad que uno de hoy
    mercado=True,        # usar cuotas 1X2 y de goles (quién es favorito, partido abierto o cerrado)
    estadio=False,       # (probado: NO mejora) efecto propio de cada estadio (terreno de juego) sobre los corners de ambos
    local_propio=False,  # ventaja de local distinta para cada equipo
    ascendido=False,     # (probado: NO mejora)
    descanso=False,      # (probado: NO mejora)
    lam_equipo=128.0,    # prudencia con los ratings de cada equipo (elegido por backtest)
    lam_estadio=25.0,
    lam_local=25.0,
    tiros=False,         # (probado: NO mejora) usar un submodelo de tiros esperados como señal extra
)


def preparar(partidos):
    """Añade a la tabla de partidos (histórico + próximos, ordenados) ascendido y descanso."""
    p = partidos.sort_values("fecha").reset_index(drop=True).copy()
    equipos_temp = p.groupby("temporada")[["local", "visitante"]].agg(lambda s: set(s)).apply(lambda r: r["local"] | r["visitante"], axis=1).to_dict()
    temps = sorted(equipos_temp)
    previo = {t: (equipos_temp[temps[i - 1]] if i > 0 else None) for i, t in enumerate(temps)}

    def asc(eq, t):
        prev = previo.get(t)
        return 0.0 if prev is None else float(eq not in prev)

    p["asc_l"] = [asc(e, t) for e, t in zip(p["local"], p["temporada"])]
    p["asc_v"] = [asc(e, t) for e, t in zip(p["visitante"], p["temporada"])]
    ultimo = {}
    dl, dv = [], []
    for f, l, v in zip(p["fecha"], p["local"], p["visitante"]):
        for eq, lista in ((l, dl), (v, dv)):
            d = (f - ultimo[eq]).days if eq in ultimo else 14
            lista.append(min(d, 14))
        ultimo[l] = f
        ultimo[v] = f
    p["desc_l"] = dl
    p["desc_v"] = dv
    return p


def filas_equipo(p):
    """Una fila por equipo y partido."""
    def logit(x):
        x = np.clip(x, 0.02, 0.98)
        return np.log(x / (1 - x))
    fuerza = np.log(np.clip(p["p_local"], 0.01, 1) / np.clip(p["p_visit"], 0.01, 1))
    goles = logit(p["p_over25"])
    base = dict(fecha=p["fecha"].values, partido=np.arange(len(p)), estadio=p["local"].values)
    loc = pd.DataFrame(dict(base, equipo=p["local"].values, rival=p["visitante"].values, casa=1.0,
                            fuerza=fuerza.values, goles=goles.values,
                            asc_p=p["asc_l"].values, asc_r=p["asc_v"].values,
                            corto_p=(p["desc_l"] <= 4).astype(float).values, corto_r=(p["desc_v"] <= 4).astype(float).values,
                            tiros=p["tl"].values if "tl" in p else np.nan,
                            y=p["cl"].values if "cl" in p else np.nan))
    vis = pd.DataFrame(dict(base, equipo=p["visitante"].values, rival=p["local"].values, casa=0.0,
                            fuerza=-fuerza.values, goles=goles.values,
                            asc_p=p["asc_v"].values, asc_r=p["asc_l"].values,
                            corto_p=(p["desc_v"] <= 4).astype(float).values, corto_r=(p["desc_l"] <= 4).astype(float).values,
                            tiros=p["tv"].values if "tv" in p else np.nan,
                            y=p["cv"].values if "cv" in p else np.nan))
    return pd.concat([loc, vis], ignore_index=True)


class Modelo:
    def __init__(self, cfg=None):
        self.cfg = dict(CONFIG_DEFECTO, **(cfg or {}))

    def _columnas_fijas(self):
        c = ["intercepto", "casa"]
        if self.cfg["mercado"]:
            c += ["fuerza", "goles"]
        if self.cfg["ascendido"]:
            c += ["asc_p", "asc_r"]
        if self.cfg["descanso"]:
            c += ["corto_p", "corto_r"]
        if self.cfg["tiros"]:
            c += ["tiros_esp"]
        return c

    def _matriz(self, f):
        cfg = self.cfg
        n = len(f)
        fijas = self._columnas_fijas()
        bloques = [np.ones(n), f["casa"].values]
        if cfg["mercado"]:
            bloques += [np.nan_to_num(f["fuerza"].values), np.nan_to_num(f["goles"].values - self.goles_media)]
        if cfg["ascendido"]:
            bloques += [f["asc_p"].values, f["asc_r"].values]
        if cfg["descanso"]:
            bloques += [f["corto_p"].values, f["corto_r"].values]
        if cfg["tiros"]:
            bloques += [np.log(self.sub.predecir(f)) - self.tiros_media]
        X = [np.column_stack(bloques)]
        ne = len(self.equipos)
        ie = np.array([self.idx.get(e, -1) for e in f["equipo"]])
        ir = np.array([self.idx.get(e, -1) for e in f["rival"]])
        ies = np.array([self.idx.get(e, -1) for e in f["estadio"]])

        def onehot(ix, mascara=None):
            m = np.zeros((n, ne))
            ok = ix >= 0
            if mascara is not None:
                ok &= mascara
            m[np.where(ok)[0], ix[ok]] = 1.0
            return m
        X.append(onehot(ie))            # ataque
        X.append(onehot(ir))            # defensa del rival (corners que concede)
        pen = [0.0] * len(fijas) + [cfg["lam_equipo"]] * (2 * ne)
        if cfg["estadio"]:
            X.append(onehot(ies))
            pen += [cfg["lam_estadio"]] * ne
        if cfg["local_propio"]:
            X.append(onehot(ie, f["casa"].values == 1))
            pen += [cfg["lam_local"]] * ne
        return np.hstack(X), np.array(pen)

    def ajustar(self, filas, fecha_corte, equipos_extra=()):
        cfg = self.cfg
        edad = (fecha_corte - filas["fecha"]).dt.days.values
        w = 0.5 ** (edad / cfg["vida_media"])
        ok = w > 0.02
        f = filas[ok]
        w = w[ok]
        self.equipos = sorted(set(f["equipo"]) | set(equipos_extra))
        self.idx = {e: i for i, e in enumerate(self.equipos)}
        g = f["goles"].values
        self.goles_media = float(np.nanmean(g)) if np.isfinite(g).any() else 0.0
        if cfg["tiros"]:
            ft = filas[filas["tiros"].notna()].copy()
            ft["y"] = ft["tiros"]
            sub_cfg = dict(cfg, tiros=False, estadio=False, local_propio=False)
            self.sub = Modelo(sub_cfg).ajustar(ft, fecha_corte, equipos_extra)
            self.tiros_media = float(np.average(np.log(self.sub.predecir(f)), weights=w))
        X, pen = self._matriz(f)
        y = f["y"].values.astype(float)
        b = np.zeros(X.shape[1])
        b[0] = math.log(np.average(y, weights=w))
        P = np.diag(pen + 1e-6)
        for _ in range(30):
            mu = np.exp(X @ b)
            grad = X.T @ (w * (y - mu)) - P @ b
            H = X.T @ (X * (w * mu)[:, None]) + P
            paso = np.linalg.solve(H, grad)
            b += paso
            if np.max(np.abs(paso)) < 1e-7:
                break
        self.b = b
        return self

    def predecir(self, filas):
        X, _ = self._matriz(filas)
        return np.exp(X @ self.b)

    def parametros(self):
        """Parámetros con nombre, para exportar al panel."""
        fijas = self._columnas_fijas()
        ne = len(self.equipos)
        out = {"fijos": {c: float(self.b[i]) for i, c in enumerate(fijas)}, "goles_media": self.goles_media}
        k = len(fijas)
        out["ataque"] = {e: float(self.b[k + i]) for i, e in enumerate(self.equipos)}
        k += ne
        out["defensa"] = {e: float(self.b[k + i]) for i, e in enumerate(self.equipos)}
        k += ne
        if self.cfg["estadio"]:
            out["estadio"] = {e: float(self.b[k + i]) for i, e in enumerate(self.equipos)}
            k += ne
        if self.cfg["local_propio"]:
            out["local_propio"] = {e: float(self.b[k + i]) for i, e in enumerate(self.equipos)}
        return out


# ---------- distribución binomial negativa ----------

def nb_pmf(mu, k, nmax=40):
    """Matriz (len(mu), nmax+1) de probabilidades P(N=n). Recurrencia, sin scipy."""
    mu = np.atleast_1d(np.asarray(mu, float))
    out = np.zeros((len(mu), nmax + 1))
    q = mu / (k + mu)
    out[:, 0] = (k / (k + mu)) ** k
    for n in range(nmax):
        out[:, n + 1] = out[:, n] * (n + k) / (n + 1) * q
    return out


def nb_loglik(y, mu, k):
    y = np.asarray(y, float)
    mu = np.asarray(mu, float)
    lg = np.vectorize(math.lgamma)
    return lg(y + k) - lg(k) - lg(y + 1) + k * np.log(k / (k + mu)) + y * np.log(mu / (k + mu))


def ajustar_k(y, mu):
    mejores = [(nb_loglik(y, mu, k).sum(), k) for k in np.exp(np.linspace(np.log(2), np.log(400), 120))]
    return max(mejores)[1]


def pmf_total(mu_l, mu_v, k_equipo, nmax=40):
    """Suma de dos binomiales negativas independientes (convolución)."""
    a = nb_pmf(mu_l, k_equipo, nmax)
    c = nb_pmf(mu_v, k_equipo, nmax)
    out = np.zeros((a.shape[0], nmax + 1))
    for i in range(nmax + 1):
        out[:, i:] += a[:, [i]] * c[:, : nmax + 1 - i]
    return out
