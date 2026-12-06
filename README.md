# Value Córners LaLiga

Panel web para encontrar value en las líneas de córners de LaLiga: **córners totales** y **córners por equipo**.
Metes la línea principal de tu casa y sus cuotas, y el panel te dice si hay pick, cuál es la cuota justa y por qué.

- Panel: `docs/index.html`, una sola página que funciona en el navegador, también en el móvil.
- Datos: [football-data.co.uk](https://www.football-data.co.uk), LaLiga desde la 2017-18 (gratis).
- Se actualiza solo cada día con GitHub Actions.

---

## Publicarlo en GitHub (una sola vez)

1. Crea una cuenta gratis en <https://github.com>. Tu nombre de usuario aparecerá en el enlace del panel.
2. Arriba a la derecha, **+ → New repository**.
   - Nombre: `corners-laliga` (o el que quieras).
   - Marca **Public**. No marques "Add a README".
   - Pulsa **Create repository**.
3. En la página del repositorio vacío, pulsa **uploading an existing file**.
   Arrastra desde esta carpeta del ordenador estas carpetas y archivos (y nada más):
   - `.github`
   - `docs`
   - `resultados`
   - `scripts`
   - `.gitignore`
   - `README.md`
   - `requirements.txt`

   **No subas** la carpeta `data` (son los ficheros originales de football-data, que se descargan solos) ni `.claude`.
   Pulsa **Commit changes**.
4. **Settings → Pages**. En *Build and deployment* elige *Source: Deploy from a branch*,
   rama `main` y carpeta `/docs`. Pulsa **Save**.
5. **Actions**. Si te pide activarlas, actívalas. Entra en *Actualizar panel* y pulsa **Run workflow**.
   En 1-2 minutos los datos estarán al día.
6. A los pocos minutos el panel estará en:
   `https://TU-USUARIO.github.io/corners-laliga/`
   Ese es el enlace que tienes que pasar a quien lo vaya a probar.

### Si algo falla

- **La actualización da error al guardar (push):** *Settings → Actions → General → Workflow permissions*,
  marca **Read and write permissions** y guarda.
- **GitHub pausa la actualización automática:** pasa si el repositorio está 60 días sin cambios.
  Como el panel se guarda cada día, no debería ocurrir. Si ocurre, entra en *Actions* y pulsa *Enable workflow*.
- **Actualizar a mano:** *Actions → Actualizar panel → Run workflow*.

---

## Usarlo en tu ordenador (opcional)

Hace falta Python 3.10 o superior.

```powershell
pip install -r requirements.txt
python scripts/generar_panel.py
```

Después abre `docs/index.html` en el navegador.

## Cómo está hecho

| Archivo | Qué hace |
|---|---|
| `scripts/datos.py` | Descarga y lee los CSV de football-data (histórico + próximos partidos con cuotas 1X2). |
| `scripts/modelo.py` | Modelo de córners por equipo (regresión de Poisson ponderada en el tiempo) y distribución binomial negativa. |
| `scripts/backtest.py` | Prueba semana a semana: entrena solo con el pasado y predice la jornada siguiente. Compara variantes. |
| `scripts/calibracion.py` | Comprueba que las probabilidades están bien medidas y guarda `resultados/calibracion.json`. |
| `scripts/generar_panel.py` | Entrena con todo y genera `docs/index.html` a partir de `scripts/plantilla.html`. |

**Variables que usa:** córners que saca cada equipo, córners que concede el rival, local o visitante,
cuotas 1X2 (quién es favorito) y cuotas de goles (+/-2,5). Lo reciente pesa más: vida media de un año.

**Probadas y descartadas** porque empeoraban el backtest: estadio o terreno de juego, días de descanso,
recién ascendido, tiros y ventaja de local propia de cada equipo. El árbitro se quitó por decisión previa.

**Backtest (2021-22 a 2026-27, 2.041 partidos):** las probabilidades salen calibradas.
Por ejemplo, cuando dice 75%, pasa un 74%. Sin histórico de cuotas de córners no se puede medir todavía la rentabilidad.

**Al empezar cada temporada** conviene volver a pasar la prueba y la calibración:

```powershell
python scripts/backtest.py final
python scripts/calibracion.py
```
