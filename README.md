# Monsoon Multiverse — a digital twin of India's daily weather

Track 2 "Multiverse of Monsoon". A compact, physics-aware neural simulator that rolls India's weather forward day by day
from the last 3 days (t2m, rain, u10, v10, msl, tcwv on the 32 × 36 1° grid), and branches alternate universes when a
local shock is applied. A browser dashboard drives it live and turns the rollouts into heat, flood, crop, energy and
ensemble-uncertainty impacts.

**Team YC backed:** Abhimanyu ([@AbhimanyuGit2507](https://github.com/AbhimanyuGit2507)) ·
Bhavik Jain ([@bhavik-J](https://github.com/bhavik-J))

## Why this exists
India's farmers, flood managers, power grids and city planners all ask the same kind of question: *what happens if…?*
What if the Bay of Bengal stays 2 °C warmer for two weeks? What if the monsoon stalls over the Arabian Sea in July?
Running a full physics weather model for every such question takes supercomputers and hours. Monsoon Multiverse
answers it in **about 2 seconds on a laptop CPU**, with no internet:

- **Timeline Prime:** a 1–14 day forecast from the last 3 real days.
- **Alternate universes:** apply a local shock (warmer sea, drier air, weaker wind, anywhere you draw a box) and get a
  second, physically consistent forecast. The difference between the two is the shock's effect, day by day.
- **Impacts, not just weather:** every rollout is turned into heat stress, flood risk, crop water stress, wind and solar
  energy, and calibrated uncertainty, so a non-meteorologist can read what the shock means on the ground.
- **Reverse what-if:** pick an outcome ("40 mm of rain over Mumbai on day 3") and the model works backwards to the
  smallest realistic change to today's weather that would cause it.

## Project layout
```
serve.py            inference server (FastAPI, offline, CPU) — POST /health, /simulate, /inverse
core/               MonsoonNet: data + splits, network + ensemble, losses, inverse shock search
train.py            MonsoonNet training (CUDA / Apple MPS / CPU, time-budgeted, resumable)
fit_postproc.py     per-lead rain scale fitted on 2019 only
fit_blend.py        per-lead, per-variable blend of ensemble, baseline and climatology, fitted on 2019 only
evaluate.py         self-evaluation with the organisers' scoring functions (--v2 for the ensemble)
weights_v2/         submitted ensemble (3 seeds) + climatology/static maps (~40 MB, no LFS needed)
model.py, weights/, train_baseline.py   first baseline model (used automatically if weights_v2/ is absent)
dashboard/          interactive map dashboard (static HTML/JS, separate from the server)
brief/              2-page brief (PDF) and the script that builds it
tests/              scenario checks, dashboard-formula checks, Stage-1 rehearsal against a live server
eval/               held-out scores and diagnostics (JSON) + the script that makes them
docs/DEMO.md        4-minute live demo script
```

## How it works

### The data
Six daily variables on a 32 × 36 grid at 1° (~110 km) covering India and its seas: 2 m temperature (`t2m`), daily rain
(`tp`), 10 m wind east–west and north–south (`u10`, `v10`), sea-level pressure (`msl`) and total column water vapour
(`tcwv`). Source: ERA5 reanalysis via WeatherBench 2. Rain is modelled as `log1p(mm)` and every channel is z-scored.
Splits: **train 2005–2018, tune 2019, test 2020–2021** (never seen in training or tuning).

### One simulated day = physics first, then a learned correction
```
 today's 6 maps ──► ① PHYSICS: semi-Lagrangian advection ──► "first guess" = today's maps carried downwind
       │                                                                 │
       └──► ② CNN sees 41 channels per cell ◄───────────────────────────┘
              (last 3 days, today's anomaly, tomorrow's normal, land/terrain/lat/lon, the first guess)
              ──► a correction: rain forming/decaying, heating/cooling, terrain, seasonal drift
 ③ tomorrow = first guess + correction          ④ tomorrow becomes today; repeat up to 14 days
```
- **Physics (advection).** For every cell the model looks *upstream* along the 10 m wind to find where tomorrow's air
  is today, and interpolates the value there. Each variable has a learned "steering" factor; all three independently
  trained models converged to nearly the same values: rain and moisture move at ~11 % of the surface-wind distance,
  pressure ~9 %, wind ~5–6 %, temperature ~4 % (temperature is set locally by land, sea and sunshine). Shifts are capped
  at 2 cells/day. Because it is differentiable, it is trained together with the CNN.
- **CNN (local correction).** 3×3 stem → 8 blocks (128 features; first 2 spatial 3×3, the rest per-cell) with
  per-pixel LayerNorm and **FiLM** conditioning on season, a 16-number noise vector and the lead day → zero-initialised
  3×3 head. 868 k parameters per model. The model therefore starts as pure physics and learns only what is missing.
- **No teleporting.** The CNN only sees neighbours, so information can travel at most **5 cells (~550 km) per simulated
  day** (measured). A shock starts inside its box and spreads outward over days, like the real atmosphere.

### Training
Almost-fair **CRPS** over 2 noise members (an ensemble loss, so the model learns uncertainty instead of blurring),
latitude weights, ×3 weight on heavy rain, a spectral loss that punishes lost small-scale detail, a soft physics
penalty (no negative rain/moisture) and a **1 → 4 → 10-day rollout curriculum** so errors do not drift over long
rollouts. AdamW, cosine schedule, EMA weights; runs on CUDA, Apple MPS or CPU, time-budgeted and resumable.
Three seeds were trained in parallel on Kaggle, Colab and an M-series Mac.

### Serving
3 seeds × 8 fixed noise members are averaged, then blended per lead day and variable with a baseline CNN and
climatology (`clim + a·(ensemble − clim) + b·(baseline − clim)`, fitted on 2019 only), with a per-lead rain scale
tuned for heavy-rain skill and physical clamps (rain ≥ 0, moisture ≥ 0). The noise is fixed, so the same request always
gives the same answer and a zero shock gives exactly zero change. A start-up speed test chooses the thread count and
ensemble size so every call stays well under 5 s on any CPU.

## API
All endpoints are `POST` with JSON; arrays are nested lists in physical units (K, mm/day, m/s, Pa, kg/m²).
| Endpoint | Input | Output |
|---|---|---|
| `/health` | — | `{"status": "ready", "model_name": …}` |
| `/simulate` | `init_states` [3, 6, 32, 36], `doy_sincos` [sin, cos] of the last day, `steps` (1–14), optional `perturbation` [6, 32, 36] added to the last day, optional `"sustained": true` | `rollout` [steps, 6, 32, 36], `inference_ms` (+ matched `baseline` when sustained) |
| `/ensemble` | same as `/simulate` | mean, calibrated ± std and P(rain > 10 mm) per day |
| `/inverse` | box, target rain, day | smallest trigger perturbation + sensitivity map |

```bash
curl -X POST localhost:8000/health
```

## Dashboard: what you can do
1. **Pick a starting day** — 11 real 3-day windows: monsoon onset, peak monsoon, pre-monsoon heatwave, winter western
   disturbance, retreating monsoon, and named events (cyclones Fani, Amphan, Nisarga, Tauktae, Yaas; Mumbai extreme rain
   Aug 2020).
2. **Pick a shock** — warmer Bay of Bengal, monsoon stall, or your own: any variable, add or percent, drag a box on a map.
   Tick *Keep the shock on every day* for a persistent change (a sea that stays warm) or untick for a one-day kick.
3. **Run** (14 days by default) and **▶ Play** through the days; every map has an enlarge / full-screen view and a
   plain-language legend.
4. **Explore the tabs** (all computed in the browser from the model output):
   | Tab | What it shows |
   |---|---|
   | 🌦 Weather | Prime, what-if and difference maps for any variable, with wind arrows |
   | 🔥 Heat stress | NWS heat index (temperature + humidity); danger ≥ 41 °C feels-like |
   | 🌊 Flood risk | largest 3-day rain on land ÷ that cell's own 1-in-100-day total (≥ 1 = extreme for that place) |
   | 🌾 Crops | 0.7 × rain shortfall vs the normal for those dates + 0.3 × share of hot days (Kharif season) |
   | ⚡ Wind & solar | 100 m wind power density and a cloud/rain-adjusted solar resource |
   | 🎲 Uncertainty | ensemble ± std calibrated so it matches real past errors, chance of heavy rain |
   | 🎯 Trigger | the reverse what-if result |

### One-click scenario templates (14 days, shock held every day)
Measured change caused by the shock at day 14 (live model, this repo):
| Template | Start | Shock | Effect at day 14 |
|---|---|---|---|
| 🌾 Weak monsoon → crop failure | Peak monsoon (July) | Arabian Sea: −40 % wind, −20 % moisture, +2 hPa | +1.2 pts mean crop stress, concentrated in Gujarat/Maharashtra |
| 🌊 Bihar floods | Peak monsoon | +20 % moisture over Bihar + Nepal foothills | **+21** land cells at their 1-in-100-day rain |
| 🌡 Warm Bay → east India rain | Peak monsoon | +3 °C, +15 % moisture over the Bay | +13 extreme-rain cells |
| 🌀 Stronger Cyclone Amphan | May 2020 | Bay of Bengal +2 °C | +2 extreme-rain cells, 190 mm max 3-day total |
| 🏙 Mumbai deluge | Aug 2020 | +20 % moisture off the Konkan coast | +7 extreme-rain cells, 179 mm max 3-day total |
| 🔥 North India heatwave | Pre-monsoon | +2 °C over the plains | **+23** cells in dangerous heat |
| 🌱 Delayed monsoon onset | June, Kerala | monsoon stall | +2.0 pts mean crop stress |

## Run (what the judges do)
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only build (~200 MB instead of GBs of CUDA)
pip install numpy fastapi uvicorn
python serve.py --port 8000
```
Tested with Python 3.13 and torch 2.15 (CPU); any torch >= 2.0 should work. Startup takes ~10-15 s (weights + speed test)
before `/health` answers.
The server loads `weights_v2/` at import (≈2 s), listens on 0.0.0.0 and answers a 10-step `/simulate` in ≈1.3 s on 4 CPU cores.
**Speed guard:** at startup the server times a few 10-day rollouts on this machine (fastest of 3) and then uses as many of
the 8 noise members (× 3 seeds) as fit a 2.5 s model budget per request; it also picks 4/3/2 threads (never more than the cores it may use) if the CPU is busy. On 4 cores
all members run (≈1.3–2.8 s per call, depending on the CPU); slower machines use fewer members, which keeps every call under
the 5 s limit at a small cost in skill (measured: 10-day calls under 2 s on 1 core, 2.5 s on 2 cores). The member count depends only on
`steps`, so identical requests and the zero shock still give identical outputs.
Check it with the kit validator: `python -m monsoon_r1.schema_validator http://localhost:8000`.

## Dashboard
```bash
python serve.py --port 8000            # terminal 1: the model
python dashboard/serve_dashboard.py    # terminal 2: http://localhost:8080
```
Pick a starting state (real 3-day windows, including the brief's named events: cyclones Amphan, Nisarga, Tauktae, Yaas
and the Mumbai extreme rain of Aug 2020, each 2 days before its peak), choose a preset shock (warm Bay of Bengal, monsoon stall) or draw your own
box on any map, press **Run**. Every map is computed in the browser from the live `/simulate` output:
Weather (prime / shocked / difference by day), Heat stress, Flood risk, Kharif crop water stress, Wind & solar energy,
and Uncertainty (the trained 24-member ensemble with spread calibrated on 2019: ± std and heavy-rain probability). Shocks can be a one-day kick (as in the official test) or held every day (like a sea that stays warm). No internet or CDN is needed.

## Train
```bash
pip install -r requirements.txt
# data from the kit release: https://github.com/OfficialAbhinavSingh/yug-monsoon-kit/releases/tag/v1.0.0
mkdir -p data && curl -L -o data/india_climate_train.nc https://github.com/OfficialAbhinavSingh/yug-monsoon-kit/releases/download/v1.0.0/india_climate_train.nc
python train.py --seed 1 --minutes 150 --out weights_v2/run_s1      # one seed; GPU recommended (T4: ~2.5 h)
python train.py --seed 1 --init weights_v2/run_s1 --stages 10:1.0 --lr 3e-4 --minutes 45 --out weights_v2/run_s1   # optional 10-day fine-tune
python fit_postproc.py --weights weights_v2                          # rain scale, fitted on 2019 only
python fit_blend.py --weights weights_v2                             # blend weights, fitted on 2019 only
python evaluate.py --v2 weights_v2 --years test                      # needs the monsoon_r1 kit installed
python dashboard/make_samples.py --data data/india_climate_train.nc   # rebuild dashboard starting states
```

## Results (held-out 2020–21, organisers' scoring code, 103 windows)
| | forecast skill | heavy-rain CSI skill | anti-blur | shocks | 10-step latency |
|---|---|---|---|---|---|
| baseline local CNN | 0.103 | 0.084 | 10/10 | 12.6/15 | 31 ms |
| MonsoonNet ensemble | 0.115 | 0.092 | 10/10 | 13.9/15 | ~0.9 s |
| Ensemble (2 seeds) + blend | 0.134 | 0.092 | 10/10 | 13.6/15 | ~0.9 s |
| **Ensemble (3 seeds) + blend (submitted)** | **0.137** | **0.096** | **10/10** | **13.6/15** | ~1.3 s |

## Model in one paragraph
MonsoonNet steps one day at a time: a physics core advects every field along the 10 m wind (semi-Lagrangian, ≤ 2 cells/day),
and a local learned correction (ConvNeXt-style blocks, per-pixel norm, FiLM conditioning on season, noise and lead day) adds
the rest. Its measured reach is 5 cells per simulated day, so shocks start local and spread outward and can never teleport.
It is trained as a CRPS ensemble (2 noise members, almost-fair CRPS) with a spectral anti-blur loss, extra weight on heavy
rain, a soft physics penalty and a 1 → 4 → 10-day rollout curriculum (anti-drift). Split: train 2005–18, tune 2019, test
2020–21. Serving averages 3 seeds × 8 fixed noise members, then a per-lead blend with the baseline and climatology (fitted on 2019) (deterministic: a zero shock returns exactly the same rollout). Details, results and failure modes
are in `brief/brief.pdf`.

## Data and licences
Training data: `india_climate_train.nc` from the organisers' team kit (v1.0.0, checksums verified against its
`SHA256SUMS.txt`). Contains modified Copernicus Climate Change Service information (ERA5, Hersbach et al. 2020),
accessed through Google WeatherBench 2 (Rasp et al. 2024); ERA5 is licensed under CC BY 4.0. The model weights,
`dashboard/samples.json` (eleven 3-day starting windows) and the numbers in `eval/` are derived from it.

**What is and isn't shipped.** No archive of past weather is used for forecasting. `dashboard/samples.json` holds 33 days
(11 example starting states plus a monthly rain climatology and flood thresholds) that only the dashboard reads, to send
as `init_states`; the server never opens it. Each `weights_v*/…/climatology_norm.npy` is a day-of-year average per cell
(365 × 6 × 32 × 36, training years 2005-18), the standard climatology baseline used as a model input and in the blend
`clim + a(ensemble - clim) + b(baseline - clim)`. It is indexed by day of year, never by calendar date, so it cannot
look up any particular year's weather.
Evaluation uses the kit's `monsoon_r1` scoring code (MIT), installed separately and never imported by the server.

## Dashboard-only server extras (never used by the grader's `/simulate` calls)
- `POST /ensemble` — forecast + calibrated uncertainty from the trained ensemble (spread scaled per lead/variable on 2019;
  spread/error 0.89–1.05 on unseen 2020–21; `fit_spread.py`).
- `POST /simulate` with `"sustained": true` — keeps the shock on every day (like a persistently warm sea) and returns a
  matched `baseline`; a zero shock still returns identical runs.
- `POST /inverse` — inverse shock discovery (smallest smooth trigger for a target rain amount).

## Stage-1 dress rehearsal (`tests/grader_sim.py`)
Fresh clone of `main`, `python serve.py --port 8000`, 8 hidden-style requests over HTTP (once each, 5 s timeout) on
held-out 2020-21 analogues (Kerala onset, Mumbai heavy rain, NW heatwave, Cyclone Amphan, winter disturbance + warm Bay,
weaker Arabian-Sea wind, zero shock), scored with the kit's own functions:
ready in 8-9 s (30 s with the CPU deliberately overloaded), every request 2.0-2.6 s, peak memory 0.64 GB, zero shock
identical, qualification gate PASS, predicted automated score **81.1 / 85** (forecast 43.0, no-blur 10, shocks 13.1,
repo 15) + brief. The server picks its thread count (4/3/2) and ensemble size at start-up so a slow or busy sandbox still
answers in ~2-3 s.

## Tests
```bash
python -m monsoon_r1.schema_validator http://localhost:8000   # kit validator: both wire formats, shocks, 5 s limit
python -c "from monsoon_r1.repo_scan import scan; print(scan('.'))"   # kit repo check (15/15, no flags)
python tests/scenarios.py     # 20 scenario checks: physical ranges, shock signs/locality, zero shock, uncertainty, inverse
python tests/grader_sim.py --repo .   # Stage-1 rehearsal over HTTP (see above)
python tests/check_maps.py    # 43 checks: every dashboard map formula (run from dashboard/app.js in Node) vs an independent
                              # NumPy implementation, plus NWS heat-index table and top-of-atmosphere sunlight reference values
```


## Limitations (honest)
- 1° daily data: the model resolves regional rain bands and cyclone rain/wind fields, not a cyclone's eye, a city
  cloudburst or hourly timing.
- The flood index is rainfall-based. It flags regions with extreme rain relative to their own history; it is not a river
  or inundation model (Bihar's floods are largely river floods from rain over Nepal, which is why that template's box
  includes the foothills).
- The crop index tracks drought-type stress (shortfall + heat); it does not model cyclone wind or waterlogging damage.
- It is a data-driven model: very large or unrealistic shocks take it outside anything it saw in training. Keep shocks
  around ±2–3 K, ±20–30 % moisture, ±40 % wind. A wind-only cut is avoided in the monsoon-stall preset because in the
  data slack winds co-occur with offshore storms (correlation, not causation).
- Trained on 2005–2018 only; skill fades towards climatology after about 7–10 days, as for any weather model.
- Known scoring gaps: winter heavy-rain CSI is ~0 (rare events), and the one-day monsoon-stall kick can move a single
  wet rain cell by more than 5 standard deviations.

## Credits
Built by team **YC backed** for the Track 2 "Multiverse of Monsoon" challenge. Data: ERA5 (Copernicus C3S, CC BY 4.0)
via WeatherBench 2; scoring code: the organisers' `monsoon_r1` kit (MIT).
