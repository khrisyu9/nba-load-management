# Research Proposal: Optimal Load Management in the NBA via Survival Analysis with Cumulative Fatigue Modeling

## Target Venues
- **Primary**: Journal of Quantitative Analysis in Sports (JQAS)
- **Secondary**: Journal of Sports Analytics (JSA)

---

## 1. Research Question

**How can survival analysis models with cumulative fatigue exposure quantify the optimal timing and frequency of rest days for NBA players to minimize injury risk while preserving competitive availability?**

### Sub-questions:
1. How does cumulative minutes played (as a time-varying exposure) affect the hazard of injury, and what is the shape of the exposure-lag-response function?
2. Do different player archetypes (by position, age, usage rate) exhibit different injury hazard patterns under varying workload accumulation?
3. Can we derive player-specific rest thresholds from the estimated hazard functions that outperform current rule-based load management strategies?
4. How do competing risks (different injury types/severities) and informative censoring (strategic rest) affect model estimation?

---

## 2. Motivation and Significance

### 2.1 The Load Management Problem
NBA teams face a fundamental optimization problem: resting players reduces short-term injury risk but costs game availability and potentially affects team performance and fan engagement. The NBA's 2023-24 Player Participation Policy formalizes constraints on when All-Stars can rest, making data-driven rest scheduling even more critical.

### 2.2 Why Survival Analysis?
Current approaches suffer from key limitations:
- **ACWR** has mathematical coupling issues and oversimplifies temporal dynamics
- **Logistic regression** (e.g., Teramoto et al., 2018) ignores the time-to-event structure
- **Deep learning** (e.g., Cohan et al., 2021) lacks interpretability for decision support
- **Simple frailty models** (e.g., Magrini et al., 2024) don't model cumulative exposure effects

Survival analysis uniquely provides:
- Natural handling of censored observations (players who don't get injured)
- Time-varying covariates (game-by-game minutes, rest days)
- Cumulative exposure modeling (how fatigue accumulates and decays)
- Interpretable hazard functions for decision support

---

## 3. Proposed Methodology

### 3.1 Study Design Overview

```
┌─────────────────────────────────────────────────────┐
│                  DATA COLLECTION                     │
│  Injury events + Game logs + Player attributes       │
│  (2024-25 season → expand to 2019-2025)             │
└───────────────────────┬─────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────┐
│              DATA PREPROCESSING                      │
│  • Define time scale (cumulative minutes played)     │
│  • Construct time-varying covariates                 │
│  • Handle competing events and censoring             │
└───────────────────────┬─────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────┐
│           MODEL HIERARCHY (3 tiers)                  │
│                                                      │
│  Tier 1: Cox PH + Frailty (Baseline)               │
│    ↓                                                 │
│  Tier 2: PAMM + WCE (Cumulative Exposure)           │
│    ↓                                                 │
│  Tier 3: Multi-state / Competing Risks              │
└───────────────────────┬─────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────┐
│          REST OPTIMIZATION FRAMEWORK                 │
│  • Derive hazard thresholds from fitted models       │
│  • Simulate rest strategies via counterfactual       │
│  • Compare with actual team decisions                │
└─────────────────────────────────────────────────────┘
```

### 3.2 Data Construction

#### Time Scale
- **Primary time scale**: Cumulative minutes played within a season
- **Calendar time**: Game date (secondary, for scheduling effects)
- **Gap time**: Minutes/days since last rest day (for PWP-GT models)

#### Event Definition
- **Primary event**: Player placed on injury list (IL) or misses game due to injury
- **Competing events**:
  - Type A: Acute traumatic injury (sprains, fractures)
  - Type B: Overuse/chronic injury (tendinitis, stress reactions)
  - Type C: Illness/non-musculoskeletal
- **Censoring**:
  - End of season (administrative)
  - Rest day (potentially informative — addressed via IPCW)
  - Trade/waiver

#### Time-Varying Covariates
| Covariate | Definition | Update Frequency |
|-----------|-----------|-----------------|
| `cum_minutes` | Total minutes played in season to date | Per game |
| `recent_load` | Minutes played in last 7 days | Per game |
| `rest_days` | Days since last game played | Per game |
| `b2b_flag` | Back-to-back game indicator | Per game |
| `usage_rate` | Player usage rate (rolling 10-game) | Per game |
| `games_played` | Number of games played in season | Per game |
| `travel_distance` | Cumulative travel distance (proxy) | Per game |

#### Baseline Covariates
| Covariate | Source |
|-----------|--------|
| `age` | Basketball-Reference |
| `position` | Basketball-Reference (G/F/C) |
| `bmi` | Height + weight |
| `experience` | Years in NBA |
| `injury_history` | Count of prior injuries (career) |
| `contract_year` | Binary: final year of contract |

### 3.3 Statistical Models

#### Tier 1: Cox PH with Shared Frailty (Baseline)

```
h_i(t) = h_0(t) * exp(β'X_i(t) + w_i)
```

Where:
- `t` = cumulative minutes played
- `X_i(t)` = time-varying covariates for player i at time t
- `w_i ~ N(0, σ²)` = player-specific frailty term

This replicates and extends Magrini et al. (2024) with:
- Minutes played as the time scale (instead of calendar time)
- Additional covariates (usage rate, travel, B2B)
- 2024-25 data with focus on modern load management era

#### Tier 2: PAMM with Weighted Cumulative Exposure

```
log(h_i(t)) = f_0(t) + Σ_l g(x_{i,t-l}, l) + z'_i β + b_i
```

Where:
- `f_0(t)` = flexible baseline log-hazard (penalized spline)
- `g(x_{i,t-l}, l)` = bi-dimensional exposure-lag-response surface
- `b_i` = player-specific random intercept

**Key innovation**: The WCE component `g(x, l)` captures:
- How the effect of workload varies by lag (recent vs. distant games)
- Non-linear dose-response (moderate load may be protective, extreme load harmful)
- Implementation via R `pammtools` package

#### Tier 3: Multi-State Competing Risks Model

```
States: Healthy → {Acute Injury, Overuse Injury, Rest Day}
         Injured → {Return to Play, Season-Ending}
```

- Transition-specific hazard functions
- Allows modeling of recovery time and re-injury risk
- Handles informative censoring by treating rest as a competing event

### 3.4 Model Diagnostics and Validation

| Aspect | Method |
|--------|--------|
| Proportional hazards | Schoenfeld residuals, scaled score tests |
| Functional form | Martingale residuals, penalized spline fits |
| Influential observations | dfbetas, likelihood displacement |
| Discrimination | Time-dependent AUC, C-index |
| Calibration | Calibration plots at specific time points |
| Validation | 5-fold cross-validation within season, temporal holdout across seasons |

### 3.5 Rest Optimization Framework

Given a fitted hazard model, derive optimal rest policy:

1. **Threshold approach**: Rest when cumulative hazard exceeds a threshold θ
   - Optimize θ to balance games missed (rest) vs. games missed (injury)
   - Player-specific thresholds via frailty estimates

2. **Counterfactual simulation**:
   - For each player, simulate season under different rest strategies
   - Compare: current team policy vs. model-recommended vs. no rest
   - Evaluate: total injuries, total minutes available, performance metrics

3. **Decision framework**:
   - Cost of rest: one game missed, potential rhythm disruption
   - Cost of injury: multiple games missed, performance decline post-return
   - Expected value calculation under different strategies

---

## 4. Data Sources and Collection Plan

### Phase 1: 2024-25 Regular Season (Primary)

| Data | Source | Method |
|------|--------|--------|
| Injury transactions | Pro Sports Transactions | Web scraping |
| Game logs | Basketball-Reference | `basketball-reference-scraper` Python package |
| Player bio | Basketball-Reference | Scraping |
| Schedule | NBA Stats API | API calls |

### Phase 2: Historical Expansion (2019-2025)
- Extend to 5+ seasons for model robustness
- Pre/post-COVID comparison
- Pre/post-load management policy changes

### Estimated Dataset Size
- ~500 players × 82 games × 1 season = ~41,000 player-game observations
- ~1,000+ injury events per season (all types)
- Expanded: ~200,000+ player-game observations across 5 seasons

---

## 5. Implementation Plan

### Phase 1: Data Infrastructure (Weeks 1-3)
- [ ] Build NBA injury data scraper (Pro Sports Transactions)
- [ ] Build game log scraper (Basketball-Reference)
- [ ] Merge and clean datasets
- [ ] Construct survival analysis data format (start-stop counting process)
- [ ] Exploratory data analysis

### Phase 2: Baseline Models (Weeks 4-6)
- [ ] Implement Cox PH with time-varying covariates
- [ ] Add shared frailty for player heterogeneity
- [ ] Diagnostic checks (Schoenfeld residuals, VIF)
- [ ] Replicate Magrini et al. (2024) results as validation

### Phase 3: Advanced Models (Weeks 7-10)
- [ ] Implement PAMM with WCE using `pammtools`
- [ ] Fit exposure-lag-response surface
- [ ] Multi-state competing risks model
- [ ] Model comparison (AIC, cross-validated C-index)

### Phase 4: Rest Optimization (Weeks 11-13)
- [ ] Derive player-specific hazard thresholds
- [ ] Counterfactual rest strategy simulation
- [ ] Comparison with actual team decisions
- [ ] Sensitivity analysis

### Phase 5: Paper Writing (Weeks 14-17)
- [ ] Results visualization
- [ ] Draft manuscript for JQAS/JSA
- [ ] Internal review and revision

---

## 6. Expected Contributions

1. **Methodological**: First application of PAMM+WCE to NBA data, providing a principled alternative to ACWR for quantifying cumulative workload effects
2. **Substantive**: Player-archetype-specific rest recommendations grounded in estimated hazard functions rather than heuristic rules
3. **Practical**: A decision framework that teams can use to optimize rest scheduling within the NBA's Player Participation Policy constraints
4. **Reproducible**: Fully open-source pipeline with publicly available data sources

---

## 7. Novelty Statement

This work makes three key innovations over existing literature:

| Existing Work | Limitation | Our Innovation |
|--------------|-----------|----------------|
| Magrini et al. (2024): Cox + frailty | No cumulative exposure modeling | PAMM + WCE for weighted temporal effects |
| Teramoto et al. (2018): Logistic regression | Ignores time-to-event structure | Full survival analysis with proper censoring |
| ACWR-based studies | Mathematical coupling, oversimplification | Principled exposure-lag-response modeling |
| Cohan et al. (2021): Deep learning | Black box, no decision support | Interpretable hazard functions with thresholds |

---

## 8. Risk Assessment

| Risk | Mitigation |
|------|-----------|
| Insufficient injury events in single season | Expand to multi-season; use recurrent events |
| Data quality issues in scraped sources | Cross-validate across sources; manual spot checks |
| Informative censoring (strategic rest) | IPCW estimation; multi-state model with rest as transition |
| Non-proportional hazards | PAMM (Tier 2) relaxes this assumption |
| Scope: JQAS/JSA may prefer simpler methods | Lead with Cox+frailty, present PAMM as extension |

---

## 9. Software and Tools

| Purpose | Tool |
|---------|------|
| Data collection | Python (requests, beautifulsoup4, basketball-reference-scraper) |
| Data processing | Python (pandas, numpy) |
| Survival analysis | R (survival, frailtypack, pammtools, mgcv) |
| Deep learning comparison | Python (pycox, scikit-survival) |
| Visualization | R (ggplot2, survminer) / Python (matplotlib, plotly) |
| Reproducibility | Hydra config, random seeds, git versioning |

---

## 10. Target Venue Fit

### JQAS (Journal of Quantitative Analysis in Sports)
- **Fit**: Methodological innovation in survival analysis applied to sports data
- **Emphasis**: Statistical rigor, model comparison, diagnostics
- **Format**: Full research article (~8,000 words)
- **Publisher**: De Gruyter / ASA

### JSA (Journal of Sports Analytics)
- **Fit**: Practical sports analytics with actionable insights
- **Emphasis**: Decision support, practical recommendations
- **Format**: Research article (~6,000-8,000 words)
- **Publisher**: IOS Press
