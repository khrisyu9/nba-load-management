# Literature Review: NBA Player Clustering and Role Classification

**Purpose**: Inform the choice of player-role covariate for our survival analysis model (PAMM + WCE) for NBA injury prediction. Instead of traditional position labels (G, F, C), we want to cluster players by functional workload/role profile.

**Date**: 2026-03-04

---

## Table of Contents

1. [Foundational Works](#1-foundational-works)
2. [Academic Papers on NBA Player Clustering](#2-academic-papers-on-nba-player-clustering)
3. [Usage-Rate / Workload-Based Player Stratification](#3-usage-rate--workload-based-player-stratification)
4. [Injury Risk by Player Role](#4-injury-risk-by-player-role)
5. [Practical Implementations](#5-practical-implementations)
6. [Summary Table of Key Studies](#6-summary-table-of-key-studies)
7. [Recommended Approaches for Our Model](#7-recommended-approaches-for-our-model)

---

## 1. Foundational Works

### Alagappan (2012) — "From 5 to 13: Redefining the Positions in Basketball"

- **Venue**: MIT Sloan Sports Analytics Conference (Best Paper, "Evolution of Sports" category)
- **Method**: Topological Data Analysis (TDA) using Ayasdi software
- **Features**: 7 basic per-minute stats (PTS, REB, AST, STL, BLK, TOV, PF)
- **Clusters**: 13 player types identified from topological network maps
- **Key Finding**: The five-position system is an artifact of basketball's rules, not a reflection of how players actually play. TDA revealed 13 statistically distinct player groups.
- **Limitations**: Criticized for conflating player quality with position (some "clusters" were really tiers of ability, not roles). Outlier sensitivity was a major concern.
- **Relevance to our model**: Established the intellectual foundation for all subsequent clustering work. The critique about quality-vs-role is directly relevant: we must decide whether our clusters should capture workload tier (high-minutes star vs. bench player) or playing style (3-and-D vs. floor general) or both.

### Lutz (2012) — "A Cluster Analysis of NBA Players"

- **Venue**: MIT Sloan Sports Analytics Conference
- **Method**: Multivariate cluster analysis (Ward's hierarchical method)
- **Features**: Minutes, assists, rebounds, shots attempted from different areas, shooting percentages
- **Clusters**: 10 distinct player types including: Durable Shooters, Combo Guards, Aggressive Bigs, Perimeter Scorers, Ball Handlers, Big Bodies
- **Key Finding**: The 3-way combination of Perimeter Scorer + Durable Shooter + Combo Guard was found on winning teams 24/25 times. Analyzed how each cluster affects point differential.
- **Relevance to our model**: First to show that player type combinations matter for outcomes. The "Durable Shooter" cluster — defined partly by minutes durability — is conceptually close to what we want for injury modeling.

---

## 2. Academic Papers on NBA Player Clustering

### Kalman & Bosch (2020) — "NBA Lineup Analysis on Clustered Player Tendencies"

- **Venue**: MIT Sloan Sports Analytics Conference
- **Method**: Gaussian Mixture Model (GMM) with soft assignment (probabilistic cluster membership)
- **Features**: 23 metrics including points/turnovers per 100 possessions, usage rate, assist rate, rebound rate, steal rate, block rate, FGA and shooting percentages from various zones, player height, dunk rate
- **Clusters**: 9 new positions
- **Key Finding**: GMM soft assignment allows players to have probabilistic membership across clusters, better reflecting the positionless nature of modern NBA. Demonstrated that certain player-type combinations produce superior lineup efficiency.
- **Relevance to our model**: HIGH. The 23-feature GMM approach is the gold standard in this literature. However, it requires tracking data (shooting zones, dunk rate) we do not have. The soft-assignment concept is interesting — a player's injury risk profile may genuinely blend across roles.

### Edwards-Thro (2022) — "NBA Player Clustering Using Gaussian Mixture Modeling"

- **Venue**: Wake Forest University Honors Thesis
- **Method**: GMM (extending Kalman & Bosch)
- **Features**: Same 23 metrics as Kalman & Bosch, tested on 10 vs. 13 seasons of data
- **Clusters**: 9 clusters (replicating Kalman & Bosch), including "Traditional Centers" and "Mid Range Bigs"
- **Key Finding**: Cluster consistency was low across time periods — the NBA's evolution from paint-dominant to perimeter-dominant play means clusters shift significantly over 3-5 year windows. The Golden State Warriors' players migrated from "Traditional Centers" to "Mid Range Bigs" over time.
- **Relevance to our model**: Critical warning — if we cluster on historical data and apply to current season, the clusters may not transfer well. Since we focus on 2024-25, we should cluster within-season only.

### Duman, Sennaroglu & Tuzkaya (2024) — "A Cluster Analysis of Basketball Players for Each of the Five Traditionally Defined Positions"

- **Venue**: Proceedings of the Institution of Mechanical Engineers, Part P: Journal of Sports Engineering and Technology
- **Method**: Hierarchical clustering with cluster validity indices (CVIs)
- **Features**: 17 game-related statistics from 15 NBA seasons
- **Clusters**: Position-specific — 4 clusters each for PG, SG, SF; 5 for PF; 6 for C
- **Key Finding**: Within each traditional position, there are 4-6 distinct subtypes with different statistical profiles. This "nested" approach (cluster within position) captures both role and style.
- **Relevance to our model**: Interesting nested design, but overly complex for a covariate. For injury modeling, we want a single categorical variable, not 20+ subclusters.

### Penner (2025) — "Player Archetypes Within Basketball: Optimizing Roster Composition to Create a Championship Team"

- **Venue**: Frontiers in Sports and Active Living
- **Method**: K-means with z-score standardization
- **Features**: 13 per-48-minute box score stats (PTS, OREB, DREB, AST, BLK, STL, PF, FTA, FT%, 2PA, 2P%, 3PA, 3P%)
- **Clusters**: 9 archetypes: Low Efficiency Defender, Catch-and-Shoot Shooter, 3-and-D, Athletic Shooter, Aggressive Shot-Blocker, Aggressive Scorer, High Efficiency Scorer, Fouler, Floor General
- **Key Finding**: Championship teams have higher proportions of "Aggressive Scorer", "High Efficiency Scorer", and "Floor General" archetypes. Analyzed 22,500 athletes across 110 leagues.
- **Relevance to our model**: HIGH. Uses only box score stats (which we have) and per-48 normalization. The 9-archetype framework could be directly applied to our data. "Floor General" and "Aggressive Scorer" likely have very different workload and injury profiles.

### Ke, Bian & Chandra (2024) — "A Unified Machine Learning Framework for Basketball Team Roster Construction: NBA and WNBA"

- **Venue**: Applied Soft Computing, Vol 153
- **Method**: PCA + clustering (method unspecified in abstract) + neural network for team optimization
- **Features**: Player performance statistics (reduced via PCA)
- **Clusters**: 10 clusters total, 4 classified as "elite"
- **Key Finding**: Optimal teams require 2 players from two elite clusters plus best players from 2 non-elite clusters. Rating system incorporates performing trends and ability under pressure.
- **Relevance to our model**: The 4-elite vs. 6-non-elite split maps well to a workload-tier approach (stars vs. role players vs. bench). The "trend" component is interesting for injury modeling.

### Yamada & Fujii (2024) — "Offensive Lineup Analysis in Basketball with Clustering Players Based on Shooting Style and Offensive Role"

- **Venue**: arXiv preprint (2403.13821)
- **Method**: Two-stage: (1) shooting style clustering via Wasserstein distances on tracking data, (2) offensive role clustering via soft clustering on playtype data
- **Features**: Hand-crafted shot features from tracking data, annotated playtype data, advanced statistics
- **Key Finding**: Playing style compatibility significantly impacts scoring efficiency. Which combinations of 5 players are effective depends on role diversity.
- **Relevance to our model**: LOW for direct use (requires tracking data), but the concept of separating shooting style from offensive role is methodologically sound.

### Cheng (2019) — "Using Machine Learning to Find the 8 Types of Players in the NBA"

- **Venue**: Fastbreak Data (Medium/analytics blog)
- **Method**: K-Means + Linear Discriminant Analysis (LDA) for dimensionality reduction
- **Features**: 50+ features from Basketball-Reference including USG%, TS%, 3P%, AST%, BLK%
- **Clusters**: 8 types: Floor General, Combo Guard, Offensive Wing, Shooting Wing, 3-and-D Wing, Versatile Forward, Offensive Forward, Defensive Center
- **Key Finding**: LDA outperforms PCA for dimensionality reduction when cluster labels are available (semi-supervised approach). The 8-type framework balances granularity with interpretability.
- **Relevance to our model**: MODERATE. The 8 types are intuitive and could serve as a covariate. However, the features include advanced stats we would need to derive. Code available on GitHub (acheng1230/NBA_Player_Types).

---

## 3. Usage-Rate / Workload-Based Player Stratification

### Lewis (2018) — "It's a Hard-Knock Life: Game Load, Fatigue, and Injury Risk in the NBA"

- **Venue**: Journal of Athletic Training, 53(5):503-509
- **Method**: Multilevel logistic regression
- **Features**: Minutes played, rest days, rebounds, field-goal attempts, years of experience, height
- **Key Finding**: Injury odds +2.87% per 96 minutes played; -15.96% per rest day; +8.23% per 3 rebounds; +9.87% per 3 FGA. Rest was the single strongest protective factor.
- **Relevance to our model**: CRITICAL. While not a clustering study, it demonstrates that workload variables (minutes, FGA, rebounds) are significant injury predictors. These are exactly the variables we should use for workload-based clustering.

### Morikawa et al. (2022) — "Effect of a Condensed NBA Season on Injury Risk"

- **Venue**: Orthopaedic Journal of Sports Medicine
- **Method**: Stratification by minutes-per-game tiers
- **Tiers**: <10 MPG, 10-19.9 MPG, 20-29.9 MPG, 30+ MPG
- **Key Finding**: Players averaging 20-29.9 and 30+ MPG showed the most significant injury rate increases during the condensed 2020 season. Injury incidence correlated with increasing MPG across all seasons.
- **Relevance to our model**: VERY HIGH. This is the closest existing work to what we want. Simple MPG-based stratification already reveals differential injury risk. Our clustering should capture this tier structure while adding nuance from other workload variables.

### Caparros et al. (2018) — "Low External Workloads Are Related to Higher Injury Risk in Professional Male Basketball Games"

- **Venue**: Journal of Sports Science and Medicine, 17:289-297
- **Method**: Workload quartile stratification using k-means and two-step clustering
- **Features**: Decelerations per game, miles run per game (from tracking data)
- **Key Finding**: COUNTERINTUITIVE — athletes with lowest workloads (<=3 decelerations/game, <=1.3 miles/game) had HIGHER injury risk. Suggests a U-shaped relationship between workload and injury.
- **Relevance to our model**: Important methodological note — very low workload may indicate players coming off injury or being managed, creating reverse causation. Our clustering should be based on healthy-season workload, not including managed/injured periods.

### NBA Load Management Study (2024) — NBA Internal

- **Venue**: NBA.com (shared with teams)
- **Method**: Internal epidemiological analysis
- **Key Finding**: The NBA's own data supported that structured rest reduces season-ending injuries. Results were shared with all 30 teams to inform load management policies.
- **Relevance to our model**: Validates the significance of our research question at the league level.

---

## 4. Injury Risk by Player Role

### Magrini et al. (2024) — "The Role of the Frailty in the Evaluation of Injury Risk Factors for NBA Players"

- **Venue**: Computational Statistics (Springer)
- **Method**: Cox regression with frailty (shared frailty model)
- **Features**: BMI, position (Guard/Forward/Center), cumulative minutes played (as time scale)
- **Key Finding**: Position IS a significant injury risk factor — Centers HR=1.609 vs Guards (reference). Frailty variance theta=0.75 (p<0.001), confirming substantial between-player heterogeneity. BMI also significant.
- **Relevance to our model**: CRITICAL. This is our baseline — traditional position matters for injury risk. The question is whether functional role clusters explain injury variance BETTER than G/F/C. Our model should test both and compare AIC/BIC.

### Soccer Literature — Position-Specific Injury Patterns

- **Venue**: Multiple (Frontiers in Sports and Active Living 2025, PMC 2022, systematic reviews)
- **Key Finding**: In soccer, midfielders have highest injury frequency (43.6%), with position-specific injury types (defenders: contact injuries; midfielders: overuse from field coverage; forwards: hamstring strains). Goalkeepers have lowest overall risk but highest upper-limb injury rate.
- **Relevance to our model**: Establishes the general principle that functional role (not just position label) determines injury exposure pattern. In basketball, a "floor general" PG who covers the full court has different mechanical demands than a "spot-up shooter" PG.

### Cohan & Fernandez (2021) — "A Deep Learning Approach to Injury Forecasting in NBA Basketball"

- **Venue**: Journal of Sports Analytics
- **Method**: Deep learning (METIC model) with iterative stratified splitting
- **Features**: Game logs, injury history, player demographics
- **Key Finding**: The model can stratify injury risk to inform athlete management decisions. Player position and workload history were among the important features.
- **Relevance to our model**: Confirms that ML-based risk stratification is viable. However, our survival analysis approach (PAMM + WCE) provides more interpretable hazard surfaces than a deep learning black box.

---

## 5. Practical Implementations

### GitHub Repositories

| Repository | Method | Features | Language | Status |
|------------|--------|----------|----------|--------|
| [acheng1230/NBA_Player_Types](https://github.com/acheng1230/NBA_Player_Types) | K-Means + LDA | 50+ BBRef stats | Python (Jupyter) | Deprecated (2021) |
| [sVujke/nba-player-positions-machine-learning](https://github.com/sVujke/nba-player-positions-machine-learning) | PCA + K-Means | Per-game stats | Python (Jupyter) | Active |
| [samruthv/NBA_players_Clustering-Regression_Modeling](https://github.com/samruthv/NBA_players_Clustering-Regression_Modeling) | K-Means | Box score stats | Python (sklearn) | Active |
| [Gabriel-Azevedo-Ferreira/TDA-NBA](https://github.com/Gabriel-Azevedo-Ferreira/TDA-NBA) | TDA (Mapper) | Per-minute stats | Python | Active |

### Tutorials and Blog Posts

- [Stern — "Clustering NBA Player Types"](https://alexcstern.github.io/hoopDown.html): Comprehensive tutorial covering K-Means, GMM, PCA, and graphical networks. Reproducible R code.
- [Dribble Analytics — "Defining NBA Players by Role"](https://dribbleanalytics.blog/2019/04/positional-clustering/): K-Means with usage rate, 3PA rate, paint scoring rate.
- [Yale Sports Analytics Group — "Clustering NBA Players"](https://sports.sites.yale.edu/clustering-nba-players): Student project with clean methodology.
- [Best Ball Stats — "Generating NBA Archetypes"](https://bestballstats.com/2022/07/23/generating-nba-archetypes-using-k-means-clustering/): Focuses on fantasy-relevant archetypes.
- [Marlo.works — "Clustering NBA Players"](https://www.marlo.works/posts/nba/): Clean implementation with visualization.

### Python Libraries

- **scikit-learn**: KMeans, GaussianMixture, PCA, StandardScaler — all standard tools
- **nba_api**: Data source for game logs and player stats (what we already use)
- **basketball_reference_scraper**: Alternative data source for advanced stats

---

## 6. Summary Table of Key Studies

| Study | Year | Venue | Method | N Clusters | Features | Workload Vars? | Injury Link? | Usable with Our Data? |
|-------|------|-------|--------|-----------|----------|---------------|-------------|----------------------|
| Alagappan | 2012 | MIT Sloan | TDA | 13 | 7 per-min stats | No | No | Yes |
| Lutz | 2012 | MIT Sloan | Hierarchical | 10 | Minutes, shots, assists | Partial (minutes) | No | Yes |
| Lewis | 2018 | J Athletic Training | MLR | N/A (no clustering) | Minutes, rest, FGA, REB | Yes | Yes (OR) | Yes |
| Cheng | 2019 | Fastbreak Data | K-Means + LDA | 8 | 50+ advanced stats | Yes (USG%) | No | Partially |
| Kalman & Bosch | 2020 | MIT Sloan | GMM | 9 | 23 metrics incl. tracking | Yes (USG%) | No | Partially |
| Edwards-Thro | 2022 | Wake Forest thesis | GMM | 9 | 23 metrics | Yes (USG%) | No | Partially |
| Morikawa et al. | 2022 | OJSM | MPG tiers | 4 tiers | MPG only | Yes | Yes (incidence) | Yes |
| Duman et al. | 2024 | JSET | Hierarchical | 4-6 per position | 17 game stats | Partial | No | Yes |
| Magrini et al. | 2024 | Comput. Stat. | Cox + frailty | N/A (position) | BMI, position, minutes | Yes | Yes (HR) | Yes |
| Ke et al. | 2024 | Appl. Soft Comput. | PCA + clustering | 10 (4 elite) | Performance stats | Partial | No | Yes |
| Penner | 2025 | Front. Sports | K-Means | 9 | 13 per-48 stats | Partial | No | Yes |

---

## 7. Recommended Approaches for Our Model

Given our data (gamelogs_2024_25.csv with minutes, pts, reb, ast, fgm, fga, fg_pct, plus_minus, stl, blk, tov, pf; players_2024_25.csv with usg_pct, ts_pct, ast_pct, bmi, position_approx), here are three concrete clustering approaches ranked by feasibility and relevance to our injury model.

### Approach A: Workload-Tier Clustering (Recommended as Primary)

**Rationale**: For injury modeling, workload profile matters more than playing style. A "spot-up shooter" playing 35 MPG and a "floor general" playing 35 MPG face similar cumulative fatigue, even though their style differs.

**Method**: K-Means (k=4-5) on season-aggregated workload features

**Features** (all derivable from our gamelogs):
1. `avg_minutes` — mean minutes per game
2. `games_played` — total games played (availability/durability)
3. `usg_pct` — usage rate (from players file)
4. `avg_fga` — mean FGA per game (physical exertion proxy)
5. `avg_reb` — mean rebounds per game (physical contact/exertion proxy)
6. `pct_high_minutes_games` — fraction of games with 30+ minutes (workload concentration)
7. `b2b_games_played` — number of back-to-back games played (rest management indicator)

**Expected Clusters** (~4-5):
- **High-Usage Stars**: 32+ MPG, high USG%, play most games, rarely rest B2Bs
- **Starting Role Players**: 25-32 MPG, moderate USG%, play most games
- **Rotation Players**: 15-25 MPG, lower USG%, variable games played
- **Bench/Spot Minutes**: <15 MPG, low USG%, fewer games
- (Optional 5th) **Load-Managed Stars**: High USG% when playing but fewer total games

**Implementation**:
```python
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import pandas as pd
import numpy as np

# Aggregate from gamelogs to player-season level
player_season = gamelogs.groupby('player_id').agg(
    avg_minutes=('minutes', 'mean'),
    games_played=('game_id', 'count'),
    avg_fga=('fga', 'mean'),
    avg_reb=('reb', 'mean'),
    avg_pts=('pts', 'mean'),
    pct_high_min=('minutes', lambda x: (x >= 30).mean()),
    b2b_count=('is_b2b', 'sum'),
).reset_index()

# Merge usage rate from players file
player_season = player_season.merge(
    players[['player_id', 'usg_pct']], on='player_id', how='left'
)

# Feature matrix
features = ['avg_minutes', 'games_played', 'usg_pct', 'avg_fga',
            'avg_reb', 'pct_high_min', 'b2b_count']
X = StandardScaler().fit_transform(player_season[features].fillna(0))

# Optimal k via silhouette
for k in range(3, 8):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X)
    print(f"k={k}, silhouette={silhouette_score(X, labels):.3f}")

# Final clustering
km = KMeans(n_clusters=4, random_state=42, n_init=10)
player_season['workload_tier'] = km.fit_predict(X)
```

**Integration with survival model**: Use `workload_tier` as a factor covariate in PAMM:
```r
mod <- gam(ped_status ~ s(tend) + workload_tier + s(tz_latency, by=minutes.tz*LL) +
           s(player_id, bs="re"), data=ped, family=poisson(), offset=offset)
```

### Approach B: Playing-Style Clustering (Complementary)

**Rationale**: Within a workload tier, playing style may modulate injury risk — a paint-dominant big absorbs more contact than a perimeter shooter.

**Method**: PCA (retain ~80% variance) + K-Means (k=6-8)

**Features** (per-36-minute normalized from gamelogs):
1. `pts_per36` — scoring volume
2. `reb_per36` — rebounding
3. `ast_per36` — playmaking
4. `fg3a_per36` — 3-point attempt rate (perimeter orientation)
5. `fg3_pct` — 3-point accuracy
6. `fga_per36` — shot volume
7. `stl_per36` — perimeter defense
8. `blk_per36` — rim protection
9. `tov_per36` — ball-handling responsibility
10. `pf_per36` — physicality
11. `oreb_per36` — offensive rebounding (paint presence)

**Expected Clusters** (~6-8):
- Floor Generals (high AST, low REB)
- 3-and-D Wings (high 3PA, high STL, low AST)
- Scoring Wings (high PTS, moderate 3PA)
- Stretch Bigs (high REB, moderate 3PA)
- Paint Bigs (high REB, high BLK, high OREB, low 3PA)
- Low-Usage Role Players (low across the board)

**Implementation**:
```python
from sklearn.decomposition import PCA

# Per-36-minute normalization
per36 = gamelogs.groupby('player_id').agg({
    'pts': 'sum', 'reb': 'sum', 'ast': 'sum', 'fg3a': 'sum',
    'fg3_pct': 'mean', 'fga': 'sum', 'stl': 'sum', 'blk': 'sum',
    'tov': 'sum', 'pf': 'sum', 'oreb': 'sum', 'minutes': 'sum'
}).reset_index()

# Normalize to per-36
for col in ['pts', 'reb', 'ast', 'fg3a', 'fga', 'stl', 'blk', 'tov', 'pf', 'oreb']:
    per36[f'{col}_per36'] = per36[col] / per36['minutes'] * 36

# Filter: minimum 20 games and 10 MPG
per36 = per36[per36['minutes'] > 20 * 10]

features_style = [c for c in per36.columns if c.endswith('_per36')] + ['fg3_pct']
X_style = StandardScaler().fit_transform(per36[features_style].fillna(0))

pca = PCA(n_components=0.80)
X_pca = pca.fit_transform(X_style)
print(f"PCA components: {pca.n_components_}, explained: {pca.explained_variance_ratio_.sum():.2f}")

km_style = KMeans(n_clusters=7, random_state=42, n_init=10)
per36['style_cluster'] = km_style.fit_predict(X_pca)
```

### Approach C: Hybrid Two-Stage Clustering (Most Comprehensive)

**Rationale**: Combine workload tier (Approach A) with playing style within tier (Approach B) to create a rich covariate that captures both how much a player works and how they play.

**Method**:
1. Stage 1: K-Means on workload features (k=4) to create tiers
2. Stage 2: Within each tier, PCA + K-Means on playing style features (k=2-3 per tier)
3. Final variable: concatenation of tier + style (e.g., "Star_Scorer", "Star_Playmaker", "Rotation_Big", "Rotation_Wing")

**Expected Result**: 8-12 player role categories that combine workload and style information.

**Trade-off**: More granular, but smaller sample sizes per cluster may weaken statistical power in the survival model. With 569 players, ~12 clusters gives ~47 players per cluster on average, which may be borderline for hazard estimation.

---

## Design Decision Recommendation

**For the injury survival model, use Approach A (Workload-Tier Clustering) as the primary covariate** for the following reasons:

1. **Direct injury relevance**: Workload variables (minutes, FGA, rebounds) are proven injury predictors (Lewis 2018, Magrini 2024). Playing style features (3P%, AST rate) have no established injury link.

2. **Statistical power**: 4-5 clusters with 569 players gives ~115-140 players per cluster, sufficient for hazard estimation.

3. **Interpretability**: "High-usage stars have 2.3x the injury hazard of bench players" is more actionable than "Floor generals have 1.4x the hazard of 3-and-D wings."

4. **Comparison with baseline**: We can directly compare the model fit of `workload_tier` vs. `position_approx` (G/F/C) using AIC/BIC, testing whether functional workload grouping improves over traditional position.

5. **Clinical relevance**: Load management decisions are made based on workload, not playing style. Clustering by workload directly maps to interventions.

**Use Approach B as a sensitivity analysis** — add style clusters as an additional covariate or interaction term to test whether playing style provides incremental explanatory power beyond workload tier.

---

## References

1. Alagappan, M. (2012). From 5 to 13: Redefining the positions in basketball. MIT Sloan Sports Analytics Conference.
2. Lutz, D. (2012). A cluster analysis of NBA players. MIT Sloan Sports Analytics Conference.
3. Lewis, M. (2018). It's a hard-knock life: Game load, fatigue, and injury risk in the NBA. Journal of Athletic Training, 53(5), 503-509.
4. Cheng, A. (2019). Using machine learning to find the 8 types of players in the NBA. Fastbreak Data.
5. Kalman, S. & Bosch, J. (2020). NBA lineup analysis on clustered player tendencies. MIT Sloan Sports Analytics Conference.
6. Cohan, A. & Fernandez, J. (2021). A deep learning approach to injury forecasting in NBA basketball. Journal of Sports Analytics.
7. Edwards-Thro, N. (2022). NBA player clustering using Gaussian mixture modeling. Wake Forest University Honors Thesis.
8. Morikawa, L.H. et al. (2022). Effect of a condensed NBA season on injury risk. Orthopaedic Journal of Sports Medicine.
9. Caparros, T. et al. (2018). Low external workloads are related to higher injury risk in professional male basketball games. Journal of Sports Science and Medicine, 17, 289-297.
10. Duman, E.A., Sennaroglu, B. & Tuzkaya, G. (2024). A cluster analysis of basketball players for each of the five traditionally defined positions. Journal of Sports Engineering and Technology.
11. Magrini, A. et al. (2024). The role of the frailty in the evaluation of injury risk factors for NBA players. Computational Statistics (Springer).
12. Ke, Y., Bian, L. & Chandra, S. (2024). A unified machine learning framework for basketball team roster construction: NBA and WNBA. Applied Soft Computing, 153, 111298.
13. Yamada, K. & Fujii, K. (2024). Offensive lineup analysis in basketball with clustering players based on shooting style and offensive role. arXiv:2403.13821.
14. Penner, L.S.J. (2025). Player archetypes within basketball: Optimizing roster composition to create a championship team. Frontiers in Sports and Active Living.
