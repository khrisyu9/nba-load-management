"""Generate improved player timeline figures for the paper.

- Split into 3 columns (one per season)
- Single neutral color for played games; injury bars color-coded by type
- Larger font sizes throughout for readability
- Per-cell team labels (not just y-axis) so traded players show correct teams
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# --------------- CONFIG ---------------

CASE_STUDY_PLAYERS = [
    "Kawhi Leonard",
    "Kyrie Irving",
    "Damian Lillard",
    "Joel Embiid",
    "Anthony Davis",
]

SEASONS = ["2022-23", "2023-24", "2024-25"]

PLAYED_COLOR = "#4682B4"
MISSED_COLOR = "#e0e0e0"

INJURY_TYPE_COLORS = {
    "acute": "#d62728",       # red
    "overuse": "#ff7f0e",     # orange
    "illness": "#9467bd",     # purple
    "unspecified": "#7f7f7f", # gray
}

OUTPUT_DIR = Path(__file__).parent / "figures"
DATA_PATH = Path(__file__).parent.parent.parent / "data" / "processed" / "survival_data_2022_25.parquet"


def load_data() -> pd.DataFrame:
    df = pd.read_parquet(DATA_PATH)
    df["game_date"] = pd.to_datetime(df["game_date"])
    return df


def build_team_schedule(df: pd.DataFrame) -> dict:
    """Build {(team_abbr, season): sorted list of game_dates}."""
    schedule = {}
    for (team, season), grp in df.groupby(["team_abbr", "season"]):
        schedule[(team, season)] = sorted(grp["game_date"].unique())
    return schedule


def plot_player_timelines(df: pd.DataFrame, schedule: dict) -> None:
    """Main figure: 5 players x 3 seasons grid."""
    n_players = len(CASE_STUDY_PLAYERS)
    n_seasons = len(SEASONS)

    fig, axes = plt.subplots(
        n_players, n_seasons,
        figsize=(20, 4.0 * n_players),
        sharey=True,
    )

    for row, name in enumerate(CASE_STUDY_PLAYERS):
        player_all = df[df["player_name"] == name]

        for col, season in enumerate(SEASONS):
            ax = axes[row, col]
            player_season = player_all[player_all["season"] == season].sort_values("game_date")

            if player_season.empty:
                ax.text(0.5, 0.5, "Did not play", transform=ax.transAxes,
                        ha="center", va="center", fontsize=16, color="gray",
                        fontstyle="italic")
                ax.set_xlim(0, 83)
                ax.set_ylim(0, 55)
                if row == 0:
                    ax.set_title(season, fontsize=18, fontweight="bold")
                if col == 0:
                    ax.set_ylabel(name, fontsize=15, fontweight="bold")
                ax.set_xticks([1, 20, 40, 60, 82])
                ax.tick_params(labelsize=12)
                continue

            # All teams this player played for this season
            teams_this_season = player_season["team_abbr"].unique()
            teams_str = "/".join(teams_this_season)

            # Build full timeline from team schedule
            team_dates = set()
            for t in teams_this_season:
                key = (t, season)
                if key in schedule:
                    team_dates |= set(schedule[key])
            team_dates = sorted(team_dates)

            timeline = pd.DataFrame({"game_date": team_dates})
            timeline = timeline.merge(
                player_season[["game_date", "minutes", "event", "body_part",
                               "injury_type", "team_abbr"]],
                on="game_date", how="left",
            )
            timeline["game_num"] = range(1, len(timeline) + 1)
            timeline["played"] = timeline["minutes"].notna()
            timeline["minutes_plot"] = timeline["minutes"].fillna(0)

            # Draw bars
            for _, row_data in timeline.iterrows():
                gn = row_data["game_num"]
                mins = row_data["minutes_plot"]

                if row_data["event"] == 1:
                    itype = row_data["injury_type"] if pd.notna(row_data["injury_type"]) else "unspecified"
                    bar_color = INJURY_TYPE_COLORS.get(itype, INJURY_TYPE_COLORS["unspecified"])
                    ax.bar(gn, mins, color=bar_color, width=1.0, edgecolor="none",
                           zorder=3)
                    ax.plot(gn, min(mins + 2, 54), marker="v", color=bar_color,
                            markersize=6, zorder=4)
                elif row_data["played"]:
                    ax.bar(gn, mins, color=PLAYED_COLOR, width=1.0,
                           edgecolor="none", alpha=0.85, zorder=2)
                else:
                    ax.bar(gn, 2, color=MISSED_COLOR, width=1.0, edgecolor="none",
                           zorder=1)

            # Avg minutes line
            avg_min = player_season["minutes"].mean()
            ax.axhline(y=avg_min, color="#333333", linestyle="--",
                       alpha=0.45, linewidth=1.2, zorder=5)

            # Stats text -- include team(s) so traded players are clear
            games_played = int(timeline["played"].sum())
            total_games = len(timeline)
            n_events = int(player_season["event"].sum())

            ax.text(0.98, 0.95,
                    f"{teams_str}  {games_played}/{total_games} gp, "
                    f"avg {avg_min:.1f} min, {n_events} inj",
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=13, color="black",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                              alpha=0.88, edgecolor="none"))

            # Formatting
            ax.set_xlim(0, 83)
            ax.set_ylim(0, 55)
            ax.set_xticks([1, 20, 40, 60, 82])
            ax.tick_params(labelsize=12)

            if row == 0:
                ax.set_title(season, fontsize=18, fontweight="bold")
            if col == 0:
                ax.set_ylabel(name, fontsize=15, fontweight="bold")

    # X-axis label on bottom row only
    for col in range(n_seasons):
        axes[-1, col].set_xlabel("Team Game Number", fontsize=14)

    # Universal legend at the top
    legend_handles = [
        mpatches.Patch(color=PLAYED_COLOR, label="Played"),
        mpatches.Patch(color=MISSED_COLOR, label="Missed"),
        mpatches.Patch(color=INJURY_TYPE_COLORS["acute"], label="Injury: acute"),
        mpatches.Patch(color=INJURY_TYPE_COLORS["overuse"], label="Injury: overuse"),
        mpatches.Patch(color=INJURY_TYPE_COLORS["illness"], label="Injury: illness"),
        mpatches.Patch(color=INJURY_TYPE_COLORS["unspecified"], label="Injury: unspecified"),
        plt.Line2D([0], [0], color="#333333", linestyle="--", label="Avg min/game"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center",
        ncol=4, fontsize=13, frameon=True, fancybox=True,
        bbox_to_anchor=(0.5, 1.03),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = OUTPUT_DIR / "fig_player_timelines.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Saved: {out_path}")
    plt.close(fig)


def plot_cum_minutes_trajectory(df: pd.DataFrame) -> None:
    """Cumulative minutes trajectory, split by season."""
    n_seasons = len(SEASONS)
    fig, axes = plt.subplots(1, n_seasons, figsize=(18, 5.5), sharey=True)

    player_colors = {
        "Kawhi Leonard": "#e41a1c",
        "Kyrie Irving": "#377eb8",
        "Damian Lillard": "#4daf4a",
        "Joel Embiid": "#984ea3",
        "Anthony Davis": "#ff7f00",
    }

    for col, season in enumerate(SEASONS):
        ax = axes[col]

        for name in CASE_STUDY_PLAYERS:
            player_season = df[(df["player_name"] == name) & (df["season"] == season)]
            player_season = player_season.sort_values("game_date")

            if player_season.empty:
                continue

            color = player_colors.get(name, "#333333")

            cum_min = player_season["minutes"].cumsum()
            game_nums = range(1, len(cum_min) + 1)

            ax.plot(game_nums, cum_min, label=name, color=color, linewidth=2.2)

            ev_mask = player_season["event"] == 1
            if ev_mask.any():
                ev_game_nums = [i + 1 for i, v in enumerate(ev_mask) if v]
                ev_cum_min = cum_min.values[ev_mask.values]
                ax.scatter(ev_game_nums, ev_cum_min, color=color, s=100,
                           marker="X", edgecolors="black", linewidths=0.7,
                           zorder=5)

        x_ref = np.arange(1, 83)
        ax.plot(x_ref, x_ref * 30, color="gray", linestyle=":", alpha=0.4,
                label="30 min/game" if col == 0 else None)

        ax.set_xlabel("Player Game Number", fontsize=14)
        ax.set_title(season, fontsize=17, fontweight="bold")
        ax.set_xlim(0, 82)
        ax.set_ylim(0, 3100)
        ax.tick_params(labelsize=12)

    axes[0].set_ylabel("Cumulative Minutes Played", fontsize=14)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, fontsize=13,
               frameon=True, fancybox=True, bbox_to_anchor=(0.5, 1.05))

    fig.suptitle("Cumulative Load Trajectory (X = injury event)",
                 fontsize=17, fontweight="bold", y=1.09)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = OUTPUT_DIR / "fig_cum_minutes_trajectory.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Saved: {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    print("Loading data...")
    df = load_data()
    schedule = build_team_schedule(df)

    print("Generating player timelines...")
    plot_player_timelines(df, schedule)

    print("Generating cumulative minutes trajectory...")
    plot_cum_minutes_trajectory(df)

    print("Done.")
