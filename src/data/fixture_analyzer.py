"""
Fixture Analysis Module

Analyzes upcoming fixtures for transfer decisions (NOT used in model training).
Looks ahead 3-5 gameweeks to evaluate fixture difficulty and quality.
"""

import logging
from typing import Optional
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class FixtureAnalyzer:
    """Analyzes upcoming fixtures for players to inform transfer decisions

    IMPORTANT: This is ONLY used for transfer recommendations, NOT for model training.
    This prevents data leakage while allowing strategic forward-looking analysis.
    """

    def __init__(self, fixtures_data: pd.DataFrame, bootstrap_data: dict):
        """Initialize fixture analyzer with fixture and bootstrap data

        Args:
            fixtures_data: DataFrame with all fixtures (from FPL API)
            bootstrap_data: Bootstrap data with teams info
        """
        self.fixtures_data = fixtures_data
        self.bootstrap_data = bootstrap_data

        # Create team mapping (team_id -> team_name)
        if bootstrap_data and "teams" in bootstrap_data:
            self.team_id_to_name = {
                team["id"]: team["name"]
                for team in bootstrap_data["teams"]
            }
        else:
            self.team_id_to_name = {}

    def get_player_team_id(self, player_data: dict) -> Optional[int]:
        """Extract team ID from player data

        Args:
            player_data: Player dictionary or Series

        Returns:
            Team ID or None if not found
        """
        if isinstance(player_data, pd.Series):
            return player_data.get("team")
        return player_data.get("team")

    def get_next_n_fixtures(
        self,
        player_data: dict,
        current_gw: int,
        horizon: int = 5
    ) -> list[dict]:
        """Get next N gameweek fixtures for a player

        Args:
            player_data: Player dictionary with 'team' field
            current_gw: Current gameweek number
            horizon: Number of gameweeks to look ahead

        Returns:
            List of fixture dicts with keys: 'gameweek', 'difficulty', 'is_home', 'opponent'
        """
        team_id = self.get_player_team_id(player_data)
        if team_id is None:
            logger.warning(f"No team ID found for player: {player_data.get('player_name', 'Unknown')}")
            return []

        fixtures = []

        for gw in range(current_gw + 1, current_gw + horizon + 1):
            # Find fixture for this team in this gameweek
            home_fixture = self.fixtures_data[
                (self.fixtures_data["team_h"] == team_id) &
                (self.fixtures_data["event"] == gw)
            ]

            away_fixture = self.fixtures_data[
                (self.fixtures_data["team_a"] == team_id) &
                (self.fixtures_data["event"] == gw)
            ]

            if not home_fixture.empty:
                fixture = home_fixture.iloc[0]
                opponent_id = fixture.get("team_a")
                fixtures.append({
                    "gameweek": gw,
                    "difficulty": int(fixture.get("team_h_difficulty", 3)),
                    "is_home": True,
                    "opponent": self.team_id_to_name.get(opponent_id, "Unknown")
                })
            elif not away_fixture.empty:
                fixture = away_fixture.iloc[0]
                opponent_id = fixture.get("team_h")
                fixtures.append({
                    "gameweek": gw,
                    "difficulty": int(fixture.get("team_a_difficulty", 3)),
                    "is_home": False,
                    "opponent": self.team_id_to_name.get(opponent_id, "Unknown")
                })
            # No fixture found (blank gameweek) - skip

        return fixtures

    def calculate_fixture_metrics(self, fixtures: list[dict]) -> dict:
        """Calculate aggregate metrics from fixture list

        Args:
            fixtures: List of fixture dicts from get_next_n_fixtures()

        Returns:
            Dictionary with metrics:
                - avg_difficulty: Average difficulty (1-5 scale)
                - easy_count: Count of easy fixtures (difficulty <= 2)
                - hard_count: Count of hard fixtures (difficulty >= 4)
                - has_easy_run: 3+ easy fixtures
                - has_hard_run: 3+ hard fixtures
                - total_fixtures: Total fixtures found
        """
        if not fixtures:
            return {
                "avg_difficulty": 3.0,
                "easy_count": 0,
                "hard_count": 0,
                "has_easy_run": False,
                "has_hard_run": False,
                "total_fixtures": 0,
            }

        difficulties = [f["difficulty"] for f in fixtures]
        avg_difficulty = np.mean(difficulties)

        easy_count = sum(1 for d in difficulties if d <= 2)
        hard_count = sum(1 for d in difficulties if d >= 4)

        return {
            "avg_difficulty": round(float(avg_difficulty), 2),
            "easy_count": easy_count,
            "hard_count": hard_count,
            "has_easy_run": easy_count >= 3,
            "has_hard_run": hard_count >= 3,
            "total_fixtures": len(fixtures),
            "difficulties": difficulties,  # Keep for detailed analysis
        }

    def compare_fixture_runs(
        self,
        player_out_data: dict,
        player_in_data: dict,
        current_gw: int,
        horizon: int = 5
    ) -> dict:
        """Compare fixture quality between two players for transfer decision

        Args:
            player_out_data: Player being transferred out
            player_in_data: Player being transferred in
            current_gw: Current gameweek
            horizon: Number of gameweeks to compare

        Returns:
            Dictionary with comparison:
                - player_out_fixtures: List of fixtures for player out
                - player_in_fixtures: List of fixtures for player in
                - player_out_avg: Average difficulty for player out
                - player_in_avg: Average difficulty for player in
                - avg_diff_change: Improvement (negative = better fixtures)
                - has_significant_swing: True if change >= 1.0 difficulty
                - verdict: Human-readable assessment
        """
        out_fixtures = self.get_next_n_fixtures(player_out_data, current_gw, horizon)
        in_fixtures = self.get_next_n_fixtures(player_in_data, current_gw, horizon)

        out_metrics = self.calculate_fixture_metrics(out_fixtures)
        in_metrics = self.calculate_fixture_metrics(in_fixtures)

        out_avg = out_metrics["avg_difficulty"]
        in_avg = in_metrics["avg_difficulty"]

        # Positive = getting harder fixtures, Negative = getting easier fixtures
        avg_diff_change = in_avg - out_avg

        has_significant_swing = abs(avg_diff_change) >= 1.0

        # Generate verdict
        if avg_diff_change <= -1.0:
            verdict = f"✅ Much better fixtures ({out_avg:.1f} → {in_avg:.1f})"
        elif avg_diff_change <= -0.5:
            verdict = f"✅ Better fixtures ({out_avg:.1f} → {in_avg:.1f})"
        elif avg_diff_change >= 1.0:
            verdict = f"⚠️ Much worse fixtures ({out_avg:.1f} → {in_avg:.1f})"
        elif avg_diff_change >= 0.5:
            verdict = f"⚠️ Worse fixtures ({out_avg:.1f} → {in_avg:.1f})"
        else:
            verdict = f"Similar fixtures ({out_avg:.1f} → {in_avg:.1f})"

        return {
            "player_out_fixtures": out_fixtures,
            "player_in_fixtures": in_fixtures,
            "player_out_avg": out_avg,
            "player_in_avg": in_avg,
            "avg_diff_change": round(avg_diff_change, 2),
            "has_significant_swing": has_significant_swing,
            "out_metrics": out_metrics,
            "in_metrics": in_metrics,
            "verdict": verdict,
        }

    def get_fixture_quality_adjustment(
        self,
        fixtures: list[dict],
        base_score: float
    ) -> float:
        """Calculate fixture quality adjustment to expected points

        Adjusts a player's expected points based on upcoming fixture difficulty.

        Args:
            fixtures: List of fixture dicts
            base_score: Player's base expected points per gameweek

        Returns:
            Total expected points across all fixtures with difficulty adjustment
        """
        if not fixtures:
            # No fixtures found - use neutral difficulty
            return base_score * 5  # Assume 5 GWs

        total_score = 0.0

        for fixture in fixtures:
            difficulty = fixture["difficulty"]

            # Fixture factor: easier fixtures boost score, harder reduce it
            # Difficulty 1 (easiest): 1.2x multiplier
            # Difficulty 3 (neutral): 1.0x multiplier
            # Difficulty 5 (hardest): 0.8x multiplier
            fixture_factor = 1.0 + (3 - difficulty) * 0.1

            # Apply to base score
            gw_score = base_score * fixture_factor
            total_score += gw_score

        return round(total_score, 2)
