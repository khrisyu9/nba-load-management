# The Load Management Paradox

**A Marginal Structural Model for Causal Inference on NBA Injury Risk**

Yue Yu (Indiana University) and Guanyu Hu (Michigan State University)

Paper: [AOAS submission](paper/aoas/main.tex)

## What this project does

Naive survival models applied to NBA game-log data yield a paradox: players with more recent minutes appear *less* likely to be injured. We show this is an artifact of the **healthy-worker survivor effect**---only healthy players take the court, so conditioning on game participation creates collider bias.

We develop a **Marginal Structural Piecewise-Exponential Model (MS-PEM)** that unifies:
- **Inverse probability weighting** (IPW) for selection bias correction
- **Piecewise-exponential additive models** (PAMM) for flexible hazard modeling
- **Weighted cumulative exposure** (WCE) for lag-structured workload effects

Applied to 78,594 player-game observations across three NBA seasons (2022--25), the IPW correction attenuates the paradoxical negative association by 1--2% and shifts covariate hazard ratios by up to 20%.

## Repository structure

```
├── src/
│   ├── data_collection/        # Scrape NBA API + injury reports
│   │   ├── collect_gamelogs.py
│   │   ├── collect_players.py
│   │   ├── collect_schedule.py
│   │   ├── collect_injuries.py
│   │   └── collect_injuries_prosports.py
│   ├── data_processing/        # Build survival dataset
│   │   ├── build_survival_data.py
│   │   ├── injury_spells.py
│   │   ├── name_matching.py
│   │   └── player_clustering.py
│   ├── models/                 # Statistical models
│   │   ├── cox_baseline.py     # Cox PH (baseline)
│   │   ├── ped.py              # Piecewise-exponential data conversion
│   │   ├── pamm.py             # PAMM via Poisson GLM
│   │   ├── wce.py              # Weighted cumulative exposure
│   │   ├── ipw.py              # Inverse probability weighting
│   │   ├── mspem.py            # MS-PEM (unified causal model)
│   │   ├── causal_dag.py       # DAG specification and plotting
│   │   ├── sensitivity.py      # E-value sensitivity analysis
│   │   ├── model_comparison.py # AIC/BIC, calibration, LOTO-CV
│   │   ├── acwr.py             # ACWR baseline comparison
│   │   └── rest_thresholds.py  # Rest-day optimization
│   └── analysis/
│       └── counterfactual.py   # Scenario simulation
├── notebooks/                  # Analysis pipeline (run in order)
│   ├── 01_EDA.ipynb
│   ├── 02_cox_baseline.ipynb
│   ├── 03_pamm_baseline.ipynb
│   ├── 04_pamm_wce.ipynb
│   ├── 05_model_comparison.ipynb
│   ├── 06_causal_analysis.ipynb
│   ├── 07_multi_season.ipynb
│   ├── 08_rest_thresholds.ipynb
│   ├── 09_counterfactual.ipynb
│   └── 10_marginal_structural.ipynb
├── paper/
│   ├── aoas/                   # AOAS submission (imsart format)
│   └── arxiv/                  # arXiv preprint
├── data/                       # Not tracked in git (see below)
│   ├── raw/                    # Game logs, injury reports, schedules
│   ├── processed/              # Survival dataset (.parquet)
│   └── external/               # Kaggle injury data
├── main.py                     # CLI entry point
└── pyproject.toml              # Dependencies (uv)
```

## Setup

Requires Python >= 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/khrisyu9/nba-load-management.git
cd nba-load-management
uv sync                  # install dependencies
source .venv/bin/activate  # Linux/Mac
# or: .venv\Scripts\activate  # Windows
```

## Reproducing the analysis

### Step 1: Collect raw data

Fetches game logs, player demographics, team schedules, and injury reports from the NBA API. Requires internet access; the NBA API has rate limits, so expect ~30 minutes.

```bash
python main.py collect
```

This populates `data/raw/` with CSV files for each season.

### Step 2: Build survival dataset

Merges raw data into Andersen--Gill counting-process format, links injury spells, and clusters players into workload tiers.

```bash
python main.py process
```

Output: `data/processed/survival_data_2022_25.parquet` (78,594 rows, 2,439 events, 771 players).

### Step 3: Run the analysis notebooks

The notebooks implement the four-model hierarchy and generate all paper figures. Run them in order:

```bash
jupyter lab notebooks/
```

| Notebook | What it does |
|----------|-------------|
| `01_EDA` | Descriptive statistics, workload distributions |
| `02_cox_baseline` | Cox PH model, forest plot, Schoenfeld residuals |
| `03_pamm_baseline` | PAMM baseline hazard, hazard surface |
| `04_pamm_wce` | WCE weight function (the paradox) |
| `05_model_comparison` | AIC/BIC table, calibration, leave-one-team-out CV |
| `06_causal_analysis` | Causal DAG, selection model diagnostics |
| `07_multi_season` | Combined three-season estimates |
| `08_rest_thresholds` | Rest-day prescriptions from hazard model |
| `09_counterfactual` | Scenario simulation and policy evaluation |
| `10_marginal_structural` | MS-PEM: naive vs. corrected comparison |

## Model hierarchy

| Model | What it adds | Key finding |
|-------|-------------|-------------|
| Cox PH | Baseline | Recent load HR = 0.993 (paradox) |
| PAMM | Flexible baseline hazard | Non-monotonic hazard over season |
| PAMM + WCE | Lag-structured exposure | Weight function uniformly negative |
| **MS-PEM** | IPW correction | 1--2% attenuation, up to 20% HR shift |

## Data

Raw data is not tracked in git due to size (~140 MB total). Run `python main.py collect` to regenerate, or contact the authors for the processed parquet file.

**Sources:**
- Game logs and schedules: [nba_api](https://github.com/swar/nba_api)
- Injury reports: Official NBA daily injury reports (PDF)
- Historical injuries: [Kaggle NBA Injury Stats](https://www.kaggle.com/datasets/loganlauton/nba-injury-stats-1951-2023)

## Citation

If you use this code or data, please cite:

```bibtex
@article{yu2026loadmanagement,
  title={The Load Management Paradox: A Marginal Structural Model
         for Causal Inference on {NBA} Injury Risk},
  author={Yu, Yue and Hu, Guanyu},
  journal={Annals of Applied Statistics},
  year={2026},
  note={Under review}
}
```

## License

MIT
