# Data Dictionary: survival_data_2024_25.parquet

Counting-process survival dataset for the 2024-25 NBA regular season.
One row per player-game observation in Andersen-Gill format.

## Identifiers

| Column | Type | Description | Source |
|--------|------|-------------|--------|
| `player_id` | int64 | Unique NBA player ID | nba_api |
| `player_name` | string | Player display name (First Last) | nba_api |
| `team_id` | int64 | NBA team ID (changes on trade) | nba_api |
| `team_abbr` | string | 3-letter team abbreviation (e.g., LAL) | nba_api |
| `game_id` | string | Unique NBA game ID | nba_api |
| `game_date` | datetime | Game date (YYYY-MM-DD) | nba_api |

## Survival Process

| Column | Type | Description | Source |
|--------|------|-------------|--------|
| `t_start` | float64 | Interval start: cumulative minutes at previous game (0 for first game) | Derived |
| `t_stop` | float64 | Interval end: cumulative minutes at current game | Derived |
| `event` | int (0/1) | 1 = injury onset linked to this game, 0 = censored | Injury reports |
| `spell_number` | int | Cumulative event count for this player (Andersen-Gill) | Derived |

## Workload (Time-Varying)

| Column | Type | Description | Source |
|--------|------|-------------|--------|
| `minutes` | float64 | Minutes played in this game | nba_api |
| `cum_minutes` | float64 | Cumulative minutes played this season | Derived |
| `rest_days` | int | Calendar days since last game played (-1 = first game) | Derived |
| `gap_type` | category | Rest category: B2B (0-1d), short (2d), normal (3d), extended (4+d) | Derived |
| `is_b2b` | int (0/1) | Back-to-back game flag | Derived |
| `recent_load_7d` | float64 | Sum of minutes in last 7 calendar days | Derived |
| `recent_load_14d` | float64 | Sum of minutes in last 14 calendar days | Derived |
| `recent_load_28d` | float64 | Sum of minutes in last 28 calendar days | Derived |
| `load_ratio` | float64 | ACWR proxy: recent_load_7d / recent_load_28d | Derived |
| `consecutive_games` | int | Consecutive games with ≤2 rest days | Derived |
| `game_number` | int | Player's nth game this season | Derived |

## Schedule Features

| Column | Type | Description | Source |
|--------|------|-------------|--------|
| `is_home` | int (0/1) | Home game flag | nba_api matchup |
| `is_3in4` | int (0/1) | 3rd game in 4 days for team | Schedule |
| `is_4in5` | int (0/1) | 4th game in 5 days for team | Schedule |
| `road_games_last_5` | float64 | Road games in last 5 team games | Schedule |
| `season_phase` | category | early (games 1-27), mid (28-55), late (56-82) | Derived |

## Player Demographics (Baseline)

| Column | Type | Description | Source |
|--------|------|-------------|--------|
| `age` | float64 | Age at season start (years) | nba_api |
| `position_approx` | string | Position group: G, G-F, F, F-C, C | nba_api |
| `workload_tier` | string | PCA+K-Means workload cluster: High-Usage Star, Starting Role Player, Rotation Player, Low-Minutes Reserve | Clustering |
| `height_inches` | int | Height in inches | nba_api |
| `weight_lbs` | float64 | Weight in pounds | nba_api |
| `bmi` | float64 | Body mass index: weight_lbs / height_inches² × 703 | Derived |
| `experience` | float64 | NBA seasons played | nba_api |

## Injury Metadata (event=1 rows only)

| Column | Type | Description | Source |
|--------|------|-------------|--------|
| `body_part` | string | Injured body part (ankle, knee, etc.) | Injury reports |
| `injury_type` | string | acute, overuse, illness, or unspecified | Derived from reason text |

## Additional Columns (from game logs)

| Column | Type | Description |
|--------|------|-------------|
| `season` | string | Season identifier (2024-25) |
| `team_name` | string | Full team name |
| `matchup` | string | Game matchup string (e.g., "LAL vs. MIN") |
| `win_loss` | string | W or L |
| `fgm`, `fga`, `fg_pct` | float | Field goals made/attempted/pct |
| `pts`, `reb`, `ast`, `tov` | float | Basic box score stats |
| `plus_minus` | float | Plus/minus for the game |
| `opponent` | string | Opponent team abbreviation |

## Notes

- **Time scale**: Cumulative minutes played (not calendar time). This is the appropriate
  scale for workload-injury analysis per Nielsen (2019) and Bender (2024).
- **Events**: Linked from official NBA injury reports. An injury onset date is matched to
  the player's last game played on or before that date.
- **Censoring**: Right-censored at season end (April 13, 2025). Players traded mid-season
  continue as a single record with `team_id` as a time-varying covariate.
- **Zero-exposure**: Rows where minutes=0 are excluded (3 rows removed).
- **Recurrent events**: `spell_number` supports Andersen-Gill counting process for
  multiple injuries per player within the season.
- **Unmatched injuries**: ~212 injury spells could not be linked because the player
  had no prior game log entries (e.g., injured before season opener).
