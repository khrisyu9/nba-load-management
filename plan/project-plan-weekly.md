# NBA Load Management Project: 13-Week Execution Plan

**Goal**: arXiv preprint + journal submission (JQAS/JSA) within 13 weeks
**Philosophy**: Statistical storytelling > prediction accuracy. We convince through interpretable hazard curves, intuitive rest-gap effects, and player-specific narratives — not RMSE leaderboards.

---

## Core Narrative Arc

The paper tells ONE compelling story in three acts:

```
Act I:  "Fatigue accumulates unevenly"
        → Show that injury hazard is not constant — it rises with
          cumulative minutes and drops with rest, but the SHAPE
          of this relationship differs by player archetype.

Act II: "The rest gap matters more than you think"
        → Demonstrate that the NUMBER of days between games
          (back-to-back vs. 1-day vs. 2-day vs. 3+ day gaps)
          creates fundamentally different hazard trajectories,
          not just a linear dose-response.

Act III: "When to rest is answerable"
         → Derive per-player, per-game-context rest recommendations
           from the fitted hazard model. Frame as: "Given player X
           has played Y cumulative minutes and the next game is a
           back-to-back, the estimated hazard exceeds threshold θ,
           recommending rest."
```

**Key insight for reviewers**: We are NOT predicting injuries (sparse, noisy).
We are **estimating a continuous hazard surface** that quantifies how risk
evolves with workload and rest patterns. The hazard itself IS the deliverable.

---

## Phase 0: Foundation (Week 1)

### Week 1: Literature Deep-Read + Data Source Validation

**Research reading (priority order):**
- [ ] Magrini et al. (2024) — Cox + frailty for NBA (our direct predecessor)
- [ ] Bender et al. (2024) — PAMM + WCE framework (our methodological backbone)
- [ ] Teramoto et al. (2018) — Game load & fatigue in NBA (key domain findings)
- [ ] Nielsen et al. (2019a, 2019b) — TTE tutorials (methodological grounding)
- [ ] Wu et al. (2025) — Next-gen models (positioning our novelty)

**Data source validation:**
- [ ] Verify Pro Sports Transactions covers 2024-25 season injury data
- [ ] Test Basketball-Reference scraper for game logs (minutes, dates, home/away)
- [ ] Check NBA API for schedule data (game gaps, back-to-back flags)
- [ ] Identify Kaggle datasets as supplementary/validation sources
- [ ] Document data availability gaps and fallback plans

**Deliverables:**
- [ ] Annotated reading notes for top 5 papers (in `Papers/notes/`)
- [ ] Data source feasibility report (what's available, what's missing)
- [ ] Refined variable list based on actual data availability

---

## Phase 1: Data Infrastructure (Weeks 2-4)

### Week 2: Data Collection Pipeline

**Scraping & collection:**
- [ ] Build injury scraper: Pro Sports Transactions → structured CSV
  - Fields: date, player, team, injury_type, IL_movement (on/off), reason
  - Distinguish: injury vs. rest vs. personal vs. illness
  - **Critical**: Capture the REASON field (injury vs. "rest" vs. "load management" vs. "not with team")
- [ ] Build game log scraper: Basketball-Reference → structured CSV
  - Fields: player, date, team, opponent, home/away, minutes_played, game_started
  - All regular season games for 2024-25
- [ ] Collect player bio data: age, position, height, weight, draft year, experience

**Schedule data:**
- [ ] Extract full 2024-25 NBA schedule with dates
- [ ] Compute game gaps for every team: days between consecutive games
- [ ] Flag back-to-back (B2B), 3-in-4, 4-in-5 scheduling patterns
- [ ] Compute team travel: home/away sequences as travel burden proxy

**Deliverables:**
- [ ] `data/raw/injuries_2024_25.csv`
- [ ] `data/raw/gamelogs_2024_25.csv`
- [ ] `data/raw/players_2024_25.csv`
- [ ] `data/raw/schedule_2024_25.csv`
- [ ] Data collection scripts in `src/data_collection/`

---

### Week 3: Data Merging + Survival Format Construction

**The most critical engineering step** — constructing the counting-process data format:

- [ ] Merge injury events with game logs by (player, date)
- [ ] For each player, create the **start-stop counting process**:
  ```
  player | t_start | t_stop | event | cum_minutes | rest_days | gap_type | ...
  ───────┼─────────┼────────┼───────┼─────────────┼───────────┼──────────┼────
  LeBron |    0    |  324   |   0   |    324      |     2     |  2-day   |
  LeBron |  324    |  660   |   0   |    660      |     1     |  B2B     |
  LeBron |  660    |  998   |   1   |    998      |     3     |  3-day   |  ← injury
  ```
- [ ] Define the **time scale**: cumulative minutes played (not calendar days)
  - Each row = one game interval for one player
  - `t_start` = cum_minutes before this game, `t_stop` = cum_minutes after
  - `event` = 1 if player reported injury at or shortly after this game
- [ ] Construct **game gap categories** (the key covariate):
  ```
  gap_type:
    B2B      = 0-1 days rest (back-to-back)
    short    = 2 days rest
    normal   = 3 days rest
    extended = 4+ days rest
  ```
- [ ] Build time-varying covariates per interval:
  - `recent_load_7d`: total minutes in last 7 calendar days
  - `recent_load_14d`: total minutes in last 14 calendar days
  - `load_ratio`: recent_7d / recent_28d (our version of ACWR, but as covariate not predictor)
  - `consecutive_games`: games played without rest since last DNP
  - `season_phase`: early (games 1-27) / mid (28-55) / late (56-82)

**Quality checks:**
- [ ] Verify no duplicate player-game rows
- [ ] Cross-validate injury counts against known reports
- [ ] Handle trades (player changes team mid-season)
- [ ] Handle players who miss time for non-injury reasons

**Deliverables:**
- [ ] `data/processed/survival_data_2024_25.parquet`
- [ ] Data dictionary document
- [ ] EDA notebook with basic counts and distributions

---

### Week 4: Exploratory Data Analysis + Historical Expansion

**EDA focused on the statistical narrative:**
- [ ] **Figure 1 draft**: Kaplan-Meier curves by game-gap type
  - Show survival probability (injury-free) by B2B vs. short vs. normal vs. extended rest
  - This is the paper's "hook" figure — immediately intuitive to any audience
- [ ] **Figure 2 draft**: Cumulative hazard by minutes played, stratified by position
  - Visualize how guards vs. forwards vs. centers accumulate risk differently
- [ ] **Table 1 draft**: Descriptive statistics
  - N players, N injuries, injury rate per 1000 minutes, by position/age/gap_type
  - Incidence rate ratios for B2B vs. non-B2B games
- [ ] Explore injury type distribution (acute vs. overuse vs. illness)
- [ ] Check proportional hazards assumption visually (log-log survival plots by gap_type)

**Historical expansion (if 2024-25 data is sparse):**
- [ ] Extend scraping to 2022-23, 2023-24 seasons
- [ ] Apply same processing pipeline
- [ ] Add `season` as a covariate/stratum

**Deliverables:**
- [ ] `notebooks/01_EDA.ipynb` with all exploratory figures
- [ ] Draft Figures 1-2 (publication quality sketches)
- [ ] Decision on single-season vs. multi-season scope
- [ ] `data/processed/survival_data_multi_season.parquet` (if expanded)

---

## Phase 2: Statistical Modeling (Weeks 5-8)

### Week 5: Tier 1 — Cox PH + Frailty Baseline

**The "solid foundation" that every reviewer expects:**

- [ ] Fit standard Cox PH with key covariates:
  ```r
  coxph(Surv(t_start, t_stop, event) ~
          gap_type + recent_load_7d + age + position + bmi +
          season_phase + home_away,
        data = surv_data)
  ```
- [ ] Add shared frailty (player-level random effect):
  ```r
  coxph(... + frailty(player_id, distribution = "gamma"))
  ```
- [ ] **Key results to extract:**
  - Hazard ratios for gap_type: "B2B games have HR = X.XX compared to 3+ day rest"
  - Hazard ratio for recent_load_7d: "Each additional 48 minutes in the past week increases hazard by X%"
  - Frailty variance: "Player heterogeneity accounts for X% of total variation"
- [ ] **Diagnostics:**
  - Schoenfeld residuals for proportional hazards assumption
  - Martingale residuals for functional form of continuous covariates
  - Identify if `gap_type` effect is non-proportional (likely yes → motivates Tier 2)

**Statistical narration checkpoint:**
> "The Cox model confirms what coaches intuit: back-to-back games elevate injury
> risk (HR = ___). But the Schoenfeld residuals reveal the effect is NOT constant
> over the season — fatigue accumulates, and the B2B penalty GROWS as cumulative
> minutes increase. This motivates our time-varying approach."

**Deliverables:**
- [ ] R scripts in `src/models/tier1_cox_frailty.R`
- [ ] Cox model coefficient table (draft Table 2)
- [ ] Diagnostic plots (Schoenfeld, Martingale)
- [ ] Forest plot of hazard ratios (draft Figure 3)

---

### Week 6: Tier 2a — PAMM Baseline + Game-Gap Effect Surface

**The methodological core of the paper:**

- [ ] Convert data to piecewise-exponential format via `pammtools::as_ped()`
- [ ] Fit PAMM with smooth baseline hazard:
  ```r
  gam(ped_status ~ s(tend) + gap_type + s(recent_load_7d) +
        age + position + s(player_id, bs = "re"),
      data = ped_data, family = poisson(), offset = offset)
  ```
- [ ] **Key innovation — Model the game-gap effect as a smooth surface:**
  ```r
  # Instead of categorical gap_type, use continuous rest_days
  # with interaction with cumulative minutes
  gam(ped_status ~ s(tend) + s(rest_days) + s(cum_minutes) +
        ti(rest_days, cum_minutes) +  # ← the money interaction
        age + position + s(player_id, bs = "re"),
      ...)
  ```
- [ ] **Figure 4 draft**: The rest-day effect surface
  - x-axis: rest_days (0 to 5+)
  - y-axis: cumulative minutes played (0 to 3000+)
  - color/z: log-hazard ratio
  - **This is THE key figure**: shows that B2B is devastating at high cumulative minutes but barely matters early in the season

**Statistical narration checkpoint:**
> "The interaction surface reveals a critical insight: the hazard penalty of
> back-to-back games is not constant. For a player with <500 cumulative minutes,
> B2B games carry minimal additional risk (HR ≈ 1.1). But at 2000+ minutes,
> the same B2B game elevates hazard by HR ≈ 2.3. This non-linear interaction
> is invisible to both ACWR and standard Cox models."

**Deliverables:**
- [ ] R scripts in `src/models/tier2_pamm.R`
- [ ] Rest-day × cumulative-minutes interaction surface (Figure 4)
- [ ] Model comparison: AIC/BIC, Cox vs. PAMM

---

### Week 7: Tier 2b — Weighted Cumulative Exposure (WCE)

**Adding temporal memory — how past workload echoes forward:**

- [ ] Implement WCE within PAMM framework:
  ```r
  # The exposure-lag-response: how does workload L games ago
  # affect today's hazard?
  gam(ped_status ~ s(tend) +
        s(minutes_lag, lag, bs = "tp") +  # WCE surface
        s(rest_days) + age + position +
        s(player_id, bs = "re"),
      ...)
  ```
- [ ] **Figure 5 draft**: Exposure-lag-response surface
  - x-axis: lag (1 to 20 games ago)
  - y-axis: minutes played in that game
  - color: weight on current hazard
  - Shows: "Minutes played 1-3 games ago have strong positive effect on
    today's hazard; games 10+ ago have negligible effect; games 5-8 ago
    may have a slight PROTECTIVE effect (adaptation)"
- [ ] Test WCE with different lag windows (10, 15, 20 games)
- [ ] Compare WCE weights across player positions:
  - Do big men show longer lag effects (joint stress accumulates slower)?
  - Do guards show sharper recent-load effects (explosive movement)?

**Statistical narration checkpoint:**
> "The WCE reveals that fatigue has a 'memory' of approximately 5-7 games.
> Heavy minutes played within this window sharply elevate current hazard,
> while workload from 10+ games ago has decayed to negligible effect.
> This provides a principled, data-driven alternative to the arbitrary
> 7-day / 28-day windows used in ACWR calculations."

**Deliverables:**
- [ ] WCE model code in `src/models/tier2_wce.R`
- [ ] Exposure-lag-response surface (Figure 5)
- [ ] Position-stratified WCE comparison
- [ ] Summary: optimal "fatigue memory window" by player type

---

### Week 8: Model Comparison + Robustness Checks

**Convince the statistician reviewer:**

- [ ] Formal model comparison table:
  | Model | AIC | BIC | C-index | Key insight |
  |-------|-----|-----|---------|-------------|
  | Cox PH (no frailty) | | | | Baseline |
  | Cox PH + frailty | | | | Player heterogeneity |
  | PAMM (smooth baseline) | | | | Flexible hazard |
  | PAMM + gap interaction | | | | Rest-gap effects |
  | PAMM + WCE | | | | Cumulative fatigue memory |

- [ ] **Robustness checks (critical for reviewers):**
  - Sensitivity to injury definition (IL only vs. any missed game)
  - Sensitivity to time scale (cum_minutes vs. cum_games vs. calendar days)
  - Leave-one-team-out cross-validation
  - Temporal validation: fit on 2022-24, validate on 2024-25 (if multi-season)
  - Exclude first 10 games per player (early-season conditioning period)
  - Check results with/without traded players

- [ ] **Address the "sparse events" concern head-on:**
  - Report effective sample size per covariate (events-per-variable, EPV ≥ 10)
  - Use penalized splines (built into PAMM) to avoid overfitting
  - Show calibration plots: predicted vs. observed event rates by decile
  - Frame as: "We do NOT claim to predict individual injuries. We estimate
    population-level hazard surfaces that quantify how risk factors combine."

**Deliverables:**
- [ ] Model comparison table (draft Table 3)
- [ ] Robustness analysis results
- [ ] Calibration plots
- [ ] Technical appendix draft with all diagnostics

---

## Phase 3: The Story — Rest Recommendations (Weeks 9-10)

### Week 9: From Hazard to Actionable Rest Strategies

**Translate statistics into decisions (convince the non-technical audience):**

- [ ] **Define the "Fatigue Score"** — a single interpretable number:
  ```
  FatigueScore_i(t) = Σ_{l=1}^{L} w(l) × minutes_{i,t-l}
  ```
  Where `w(l)` are the WCE-estimated lag weights.
  - "LeBron's fatigue score entering tonight's game is 187, which is in the
    85th percentile of his season distribution."

- [ ] **Define rest recommendation thresholds:**
  - Compute predicted hazard for each player at each game under fitted model
  - Define risk zones:
    - Green (HR < 1.0 relative to season average): no rest needed
    - Yellow (1.0 ≤ HR < 1.5): monitor closely, consider rest if B2B
    - Red (HR ≥ 1.5): strongly recommend rest
  - **Critical**: Thresholds are relative to each player's OWN baseline (via frailty),
    not absolute — a 22-year-old's "red" is different from a 37-year-old's "red"

- [ ] **Figure 6 draft**: Case study — one star player's season hazard trajectory
  - x-axis: game number (1-82)
  - y-axis: estimated hazard ratio
  - Color bands: green/yellow/red zones
  - Mark actual injury events with ×
  - Mark actual rest days with ○
  - Show: "The model's red zone preceded the actual injury by 3-5 games"

- [ ] **Figure 7 draft**: The "rest-gap prescription" chart
  - For a typical player at different fatigue scores, show:
    how many rest-days are needed to bring hazard below threshold
  - "At fatigue score 150, a single rest day reduces hazard by X%.
    At fatigue score 250, it takes 2+ consecutive rest days."

**Deliverables:**
- [ ] Fatigue score computation code
- [ ] Risk zone classification for all player-games
- [ ] Case study figure for 3-5 notable players (Figure 6)
- [ ] Rest-gap prescription chart (Figure 7)

---

### Week 10: Counterfactual Analysis + Team-Level Strategies

**The "what-if" analysis that makes the paper actionable:**

- [ ] **Counterfactual simulation framework:**
  For each player, simulate the 2024-25 season under 4 strategies:
  1. **Actual**: What the team actually did
  2. **Never rest**: Player plays every game (B2B or not)
  3. **B2B-only rest**: Rest only on back-to-back second games
  4. **Model-guided**: Rest whenever predicted hazard enters red zone

  For each strategy, compute:
  - Expected number of injuries (integral of hazard)
  - Expected games available (82 minus rest days minus expected injury days)
  - Expected total minutes available

- [ ] **Figure 8 draft**: Strategy comparison for top 20 players
  - Bar chart: games available under each strategy
  - Show that model-guided achieves MORE total availability than both
    "never rest" (injuries) and "always rest B2B" (too conservative)

- [ ] **Team-level analysis:**
  - Aggregate player-level recommendations to team schedule
  - Identify "high-risk stretches" (e.g., 4 games in 5 nights)
  - Show optimal rotation patterns during congested schedules

- [ ] **Interaction with NBA's Player Participation Policy:**
  - Can model-guided rest be implemented within the policy constraints?
  - Which stars would benefit most from strategic rest allocation?

**Deliverables:**
- [ ] Counterfactual simulation code in `src/analysis/counterfactual.py`
- [ ] Strategy comparison results (Figure 8, Table 4)
- [ ] Team-level recommendations summary
- [ ] "Executive summary" of findings for non-technical framing

---

## Phase 4: Paper Writing (Weeks 11-13)

### Week 11: Draft Manuscript — Structure and Core Sections

**Paper structure (targeting JQAS ~8000 words):**

```
1. Introduction (800 words)
   - The load management debate (accessible hook)
   - NBA's IQVIA finding: "rest doesn't help" — but is this the right question?
   - Our reframing: it's not WHETHER to rest, but WHEN and WHO

2. Related Work (600 words)
   - Survival analysis in sports (Nielsen, Rønn, Shrier)
   - NBA injury analytics (Magrini, Teramoto, Cohan)
   - Workload modeling: ACWR critique → WCE alternative

3. Data (800 words)
   - Sources and collection
   - Counting process construction (with figure)
   - Descriptive statistics (Table 1, Figure 1 KM curves)
   - Game-gap distribution analysis

4. Methods (1500 words)
   - Cox PH + Frailty (Tier 1) — brief, as baseline
   - PAMM + game-gap interaction (Tier 2a) — core
   - PAMM + WCE (Tier 2b) — key contribution
   - Fatigue score derivation
   - Rest recommendation framework

5. Results (2000 words)
   - Model comparison (Table 3)
   - Rest-day × cumulative-minutes surface (Figure 4)
   - WCE exposure-lag-response (Figure 5)
   - Player case studies (Figure 6)
   - Counterfactual strategy comparison (Figure 8)
   - Robustness checks

6. Discussion (1500 words)
   - Key findings: "fatigue has a 5-7 game memory"
   - Game-gap effect is multiplicative with cumulative load
   - Practical implications for NBA scheduling
   - Limitations: observational data, no causal claims
   - Comparison with ACWR and its shortcomings
   - Future work: wearable data, in-game load metrics

7. Conclusion (300 words)

Appendix:
   - Data dictionary
   - Full diagnostic plots
   - Sensitivity analysis tables
   - Code availability statement
```

**Week 11 deliverables:**
- [ ] Full draft of Sections 1-3 (Introduction, Related Work, Data)
- [ ] Full draft of Section 4 (Methods)
- [ ] All figures in publication-quality format
- [ ] All tables finalized

---

### Week 12: Complete Draft + Internal Review

- [ ] Write Sections 5-7 (Results, Discussion, Conclusion)
- [ ] Write Abstract (250 words, structured)
- [ ] Compile references from `references.bib`
- [ ] Format for target venue (JQAS uses De Gruyter template)
- [ ] **Self-review checklist:**
  - [ ] Every claim backed by a specific model result or figure
  - [ ] Statistical significance reported with confidence intervals, not just p-values
  - [ ] Limitations section is honest and thorough
  - [ ] Non-technical reader can follow the main argument from Figures 1, 4, 6, 8 alone
  - [ ] No causal language (observational study)
  - [ ] Code/data availability statement included
  - [ ] All figures have descriptive captions that stand alone

**Dual-audience test:**
- [ ] **Statistician test**: Can a survival analysis expert follow the methodology without ambiguity? Are model assumptions clearly stated and tested?
- [ ] **NBA analyst test**: Can someone who reads The Athletic understand the key findings from the figures alone? Does the "fatigue score" concept make intuitive sense?

**Deliverables:**
- [ ] Complete manuscript draft v1
- [ ] Supplementary materials document
- [ ] Self-review report

---

### Week 13: Polish, arXiv Submission, Journal Submission

- [ ] Address self-review findings
- [ ] Polish all figures (consistent color scheme, font sizes, axis labels)
- [ ] Proofread entire manuscript
- [ ] Prepare arXiv submission:
  - [ ] Compile LaTeX (or convert from markdown)
  - [ ] Include all figures as separate files
  - [ ] Write arXiv abstract
  - [ ] Submit to arXiv (stat.AP or stat.ME)
- [ ] Prepare journal submission:
  - [ ] Format per JQAS/JSA guidelines
  - [ ] Write cover letter
  - [ ] Suggest reviewers (sports analytics + survival analysis expertise)
  - [ ] Submit via journal portal
- [ ] Prepare GitHub repository:
  - [ ] Clean code, add README
  - [ ] Include reproduction instructions
  - [ ] Add data collection scripts (not raw data, for copyright reasons)
  - [ ] Link from paper

**Deliverables:**
- [ ] arXiv preprint posted
- [ ] Journal submission completed
- [ ] Public GitHub repository
- [ ] Social media announcement draft (Twitter/LinkedIn)

---

## Figure Inventory (8 Main Figures)

| # | Figure | Purpose | Audience |
|---|--------|---------|----------|
| 1 | KM survival curves by game-gap type | Hook — show rest matters | Everyone |
| 2 | Cumulative hazard by position | Player archetype differences | Sports analysts |
| 3 | Forest plot of Cox hazard ratios | Standard statistical summary | Statisticians |
| 4 | Rest-days × cum-minutes interaction surface | **KEY** — non-linear game-gap effect | Both |
| 5 | WCE exposure-lag-response surface | Fatigue memory structure | Statisticians |
| 6 | Star player season hazard trajectory | Case study narrative | Everyone |
| 7 | Rest-gap prescription chart | Actionable guidance | Teams/analysts |
| 8 | Counterfactual strategy comparison | "What-if" results | Everyone |

---

## Table Inventory (4 Main Tables)

| # | Table | Content |
|---|-------|---------|
| 1 | Descriptive statistics | N, injury rates, by position/age/gap_type |
| 2 | Cox + frailty results | Hazard ratios with 95% CI |
| 3 | Model comparison | AIC, BIC, C-index across all models |
| 4 | Counterfactual strategy results | Expected injuries & availability by strategy |

---

## Risk-Adjusted Timeline Buffers

| Risk | Probability | Impact | Buffer |
|------|-------------|--------|--------|
| 2024-25 data incomplete (season ongoing) | Medium | Use 2023-24 as primary | Week 4 decision point |
| Too few injury events for WCE | Medium | Pool multi-season, simplify lag structure | Week 7 fallback |
| Reviewer wants competing risks model | Low | Prepare as appendix, not main text | Week 8 |
| PAMM convergence issues | Low | Simplify random effects structure | Week 6-7 |
| Scraping blocked/rate-limited | Medium | Use Kaggle datasets as fallback | Week 2 |

---

## Weekly Checkpoint Questions

Ask yourself every Friday:

1. **Can I explain this week's result to a basketball coach in 2 sentences?**
2. **Would a survival analysis reviewer find a methodological flaw?**
3. **Am I on track for the paper draft by Week 11?**
4. **Is the "fatigue score → rest recommendation" pipeline end-to-end working?**

---

## Success Criteria

The project is successful if the paper delivers:

- [ ] A **single compelling figure** (Figure 4: rest-gap × cumulative-minutes surface) that makes the entire argument visually
- [ ] A **fatigue score** that any NBA front office could compute with publicly available data
- [ ] A **model comparison** showing PAMM+WCE captures structure that Cox PH misses
- [ ] **Honest limitations**: we estimate hazard, not predict individual injuries
- [ ] **Reproducibility**: anyone can rerun the analysis from our public code + data scripts
