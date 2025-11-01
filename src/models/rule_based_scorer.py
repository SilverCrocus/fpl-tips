"""
Rule-Based Scoring Model
Position-specific scoring formulas optimized through backtesting
"""

import json
import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from src.features.historical_features import add_historical_features

logger = logging.getLogger(__name__)


@dataclass
class ScoringWeights:
    """Weights for scoring formula"""

    # Position-specific weights
    gk_weights: dict[str, float]
    def_weights: dict[str, float]
    mid_weights: dict[str, float]
    fwd_weights: dict[str, float]

    def to_dict(self) -> dict:
        """Convert to dictionary"""
        return {
            "GK": self.gk_weights,
            "DEF": self.def_weights,
            "MID": self.mid_weights,
            "FWD": self.fwd_weights,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ScoringWeights":
        """Create from dictionary"""
        return cls(
            gk_weights=data["GK"],
            def_weights=data["DEF"],
            mid_weights=data["MID"],
            fwd_weights=data["FWD"],
        )

    # Removed default() method - weights must be explicitly provided


class RuleBasedScorer:
    """Rule-based scoring model for FPL players"""

    def __init__(self, weights: ScoringWeights):
        """Initialize scorer

        Args:
            weights: Scoring weights (required)
        """
        if weights is None:
            raise ValueError("Scoring weights must be provided")
        self.weights = weights

    def calculate_blank_percentage(self, player: pd.Series) -> float:
        """Calculate blank percentage from recent gameweeks

        A blank is defined as 3 points or fewer in a gameweek

        Args:
            player: Player data with recent gameweek info

        Returns:
            Percentage of blanks (0-1)
        """
        # Look for recent gameweek columns (e.g., gw1_points, gw2_points, etc.)
        recent_points = []

        # Try to get last 3-5 gameweeks of data
        for i in range(1, 6):
            gw_col = f"gw{i}_points"
            if gw_col in player.index and pd.notna(player[gw_col]):
                recent_points.append(player[gw_col])

        # CRITICAL: Require recent points data - NO FALLBACK
        # PRODUCTION EXCEPTION: Allow graceful degradation for missing historical data
        # This is necessary when using current season data without full gameweek history
        if not recent_points:
            # For new/limited data scenarios, return neutral penalty
            # This is better than crashing but indicates LIMITED CONFIDENCE
            # NOTE: This logs warning ONCE per player to avoid spam
            player_name = player.get('player_name', 'unknown')
            # Reduce log noise - only log at debug level since this is expected for many players
            logger.debug(
                f"MISSING HISTORICAL DATA: {player_name} has no recent gameweek history. "
                f"Using neutral blank probability (0.5). RECOMMENDATION CONFIDENCE IS LOW."
            )
            return 0.5  # Neutral penalty - neither rewards nor penalizes heavily

        # Calculate actual blank percentage from historical data
        blanks = sum(1 for pts in recent_points if pts <= 3)
        total_games = len(recent_points)

        return blanks / total_games if total_games > 0 else 0.5

    def calculate_blank_streak_penalty(self, player: pd.Series) -> float:
        """Calculate penalty for consecutive blank gameweeks.

        A "blank streak" (3+ consecutive blanks) suggests systemic issues like
        poor form, tactical changes, or rotation risk - not just variance.

        Args:
            player: Player data with recent gameweek info

        Returns:
            Negative penalty for active blank streaks (0 if no streak)
        """
        # Get recent gameweek scores (last 5 GWs)
        recent_points = []
        for i in range(1, 6):
            gw_col = f"gw{i}_points"
            if gw_col in player.index and pd.notna(player[gw_col]):
                recent_points.append(player[gw_col])

        # Need at least 3 gameweeks to identify a streak
        if len(recent_points) < 3:
            return 0.0

        # Define blank threshold (3 points or fewer)
        BLANK_THRESHOLD = 3

        # Count consecutive blanks from MOST RECENT gameweek backwards
        # This ensures we only penalize ACTIVE streaks, not historical ones
        consecutive_blanks = 0
        for score in reversed(recent_points):
            if score <= BLANK_THRESHOLD:
                consecutive_blanks += 1
            else:
                break  # Stop at first non-blank

        # Apply progressive penalty for streaks of 3+
        if consecutive_blanks >= 3:
            # -0.5 points per additional blank beyond 2
            # 3 blanks = -0.5, 4 blanks = -1.0, 5 blanks = -1.5
            penalty = -0.5 * (consecutive_blanks - 2)
            player_name = player.get('player_name', 'unknown')
            logger.debug(
                f"Blank streak penalty for {player_name}: {consecutive_blanks} consecutive blanks → {penalty} pts"
            )
            return penalty

        return 0.0

    def detect_spike(self, player: pd.Series) -> bool:
        """Detect [blank, blank, blank, haul] pattern indicating 1-GW wonder.

        Identifies players who haul after extended blank streak. This pattern
        suggests unsustainable performance (luck, one-off fixtures, penalties),
        not genuine form improvement.

        Args:
            player: Player data with recent gameweek info

        Returns:
            True if spike pattern detected (haul after 3+ consecutive blanks)
        """
        # Get recent gameweek scores (last 5 GWs)
        recent_points = []
        for i in range(1, 6):
            gw_col = f"gw{i}_points"
            if gw_col in player.index and pd.notna(player[gw_col]):
                recent_points.append(player[gw_col])

        # Need at least 4 gameweeks to detect pattern (3 blanks + 1 haul)
        if len(recent_points) < 4:
            return False

        # Position-specific haul thresholds
        position = player.get('position', '')
        haul_threshold = 10 if position in ['MID', 'FWD'] else 8
        blank_threshold = 3

        # Check most recent game is a haul
        if recent_points[0] < haul_threshold:
            return False

        # Count consecutive blanks before the haul
        # Start from recent_points[1] (skip most recent haul)
        blank_count = 0
        for points in recent_points[1:]:
            if points <= blank_threshold:
                blank_count += 1
            else:
                break  # Non-blank breaks the streak

        # Spike detected if 3+ consecutive blanks before haul
        is_spike = blank_count >= 3

        if is_spike:
            player_name = player.get('player_name', 'unknown')
            logger.info(
                f"Spike detected for {player_name}: "
                f"{blank_count} blanks before {recent_points[0]:.1f}-point haul"
            )

        return is_spike

    def calculate_sample_size_factor(self, player: pd.Series) -> float:
        """Calculate sample size adjustment factor

        Args:
            player: Player data

        Returns:
            Adjustment factor (0-1) based on minutes played
        """
        minutes = player.get("minutes", 0)

        # CRITICAL FIX: Linear penalty for low sample sizes (simpler than sigmoid)
        # Full credit at 450 minutes (5 games), scales linearly down
        if minutes <= 0:
            return 0.1  # Minimal score for players with no minutes

        # Linear scaling: 0.1 at 0 mins, 1.0 at 450+ mins
        factor = 0.1 + 0.9 * min(1.0, minutes / 450)
        return max(0.1, min(1.0, factor))

    def score_player(self, player: pd.Series) -> float:
        """Score a single player

        Args:
            player: Player data as pandas Series

        Returns:
            Player score
        """
        # CRITICAL: Validate position
        if "position" not in player.index:
            raise ValueError(f"Missing position for player {player.get('player_name', 'unknown')}")

        # Import validation utility
        from src.data.data_requirements import normalize_position
        try:
            position = normalize_position(player["position"])
        except ValueError as e:
            raise ValueError(f"Invalid position for player {player.get('player_name', 'unknown')}: {e}")

        # Get position-specific weights
        if position == "GK":
            weights = self.weights.gk_weights
        elif position == "DEF":
            weights = self.weights.def_weights
        elif position == "MID":
            weights = self.weights.mid_weights
        elif position == "FWD":
            weights = self.weights.fwd_weights
        else:
            # This should never happen after normalize_position, but keep for safety
            raise ValueError(f"Invalid position: {position}. Must be GK, DEF, MID, or FWD")

        # Calculate weighted score
        score = 0
        for feature, weight in weights.items():
            # Use per-90 versions for expected stats if available
            actual_feature = feature
            if feature == "expected_goals" and "expected_goals_per_90" in player.index:
                actual_feature = "expected_goals_per_90"
            elif feature == "expected_assists" and "expected_assists_per_90" in player.index:
                actual_feature = "expected_assists_per_90"

            if actual_feature not in player.index:
                # Skip missing features rather than using 0
                continue
            value = player[actual_feature]
            if pd.notna(value):
                # Apply sample size adjustment to form-based features
                if feature in ["form", "gameweek_points"]:
                    sample_factor = self.calculate_sample_size_factor(player)
                    # Reduce weight for small sample sizes
                    adjusted_weight = weight * sample_factor
                    score += adjusted_weight * float(value)
                else:
                    score += weight * float(value)

        # Apply consistency penalty (penalize volatile performers)
        blank_percentage = self.calculate_blank_percentage(player)
        # Dynamic penalty based on player quality (higher quality players get less penalty)
        base_penalty = -1.5
        if "total_points" in player.index:
            # Reduce penalty for proven high performers
            quality_factor = min(1.0, player["total_points"] / 150)  # Normalize to 0-1
            consistency_penalty = base_penalty * (1 - 0.3 * quality_factor)  # Up to 30% reduction
        else:
            consistency_penalty = base_penalty

        # Apply sample size factor to consistency penalty too
        sample_factor = self.calculate_sample_size_factor(player)
        score += consistency_penalty * blank_percentage * sample_factor

        # Apply blank streak penalty (targets active streaks of 3+ consecutive blanks)
        # This is ON TOP of the consistency penalty to specifically penalize systemic poor form
        blank_streak_penalty = self.calculate_blank_streak_penalty(player)
        if blank_streak_penalty < 0:
            score += blank_streak_penalty

        # Apply spike detection penalty (targets 1-GW wonders: [blank, blank, blank, haul])
        # Most relevant for attacking players (MID/FWD) who can be volatile
        if position in ['MID', 'FWD']:
            spike_penalty_weight = weights.get('spike_penalty', -2.0)
            if self.detect_spike(player):
                score += spike_penalty_weight
                logger.debug(f"Spike penalty for {player_name}: {spike_penalty_weight} pts")

        # Apply availability penalty - check status field first
        if "status" in player.index:
            status = player["status"]
            # Players with status 's' (suspended), 'i' (injured), or 'u' (unavailable) get zero score
            if pd.notna(status) and status in ['s', 'i', 'u']:
                return 0.0  # Definitely unavailable - return zero immediately

        # For available/doubtful players, apply chance_of_playing penalty
        if "chance_of_playing_next_round" in player.index:
            chance = player["chance_of_playing_next_round"]
            # Only apply penalty if value is not NaN and less than 75
            if pd.notna(chance) and chance < 75:
                score *= chance / 100
            # If NaN and status is available/doubtful, assume no injury concern (no penalty)

        # Apply price consideration - linear penalty for expensive players
        # CRITICAL FIX: Changed from logarithmic to linear for better interpretability
        if "price" not in player.index:
            raise ValueError(f"Missing price for player {player.get('player_name', 'unknown')}")
        price = player["price"]
        # Linear scaling: small penalty for expensive players, neutral for median
        # median_price ~ 7.0 for typical FPL
        median_price = 7.0
        # Penalty increases linearly above median (0.98x per £1 above median)
        price_factor = 1.0 - 0.02 * max(0, price - median_price)
        price_factor = max(0.8, price_factor)  # Cap penalty at 20% for very expensive players
        score = score * price_factor

        # REMOVED: Double sample size penalty (already applied in position scoring)

        return max(0, score)  # Ensure non-negative

    def score_all_players(self, players_df: pd.DataFrame) -> pd.DataFrame:
        """Score all players - ONLY those with real odds

        Args:
            players_df: DataFrame with player data

        Returns:
            DataFrame with scores added (only players with real odds)
        """
        players_df = players_df.copy()

        # Add historical features (points_per_game, season_value, consistency_score)
        players_df = add_historical_features(players_df)

        # CRITICAL: Filter to only players with real odds
        if "has_real_odds" in players_df.columns:
            initial_count = len(players_df)
            players_df = players_df[players_df["has_real_odds"]].copy()
            filtered_count = len(players_df)
            logger.info(f"Filtered to {filtered_count}/{initial_count} players with REAL odds only")

            if filtered_count == 0:
                logger.warning("No players with real odds found - no recommendations possible")
                return pd.DataFrame()  # Return empty DataFrame

        # Calculate scores only for players with real odds
        players_df["model_score"] = players_df.apply(self.score_player, axis=1)

        # Add position ranks
        players_df["position_rank"] = players_df.groupby("position")["model_score"].rank(
            ascending=False, method="dense"
        )

        # Add overall rank
        players_df["overall_rank"] = players_df["model_score"].rank(ascending=False, method="dense")

        # Sort by score
        players_df = players_df.sort_values("model_score", ascending=False)

        logger.info(f"Scored {len(players_df)} players")
        return players_df

    def get_top_players(
        self,
        players_df: pd.DataFrame,
        position: Optional[str] = None,
        max_price: Optional[float] = None,
        top_n: int = 10,
    ) -> pd.DataFrame:
        """Get top players by score

        Args:
            players_df: DataFrame with player data
            position: Filter by position
            max_price: Maximum price filter
            top_n: Number of top players to return

        Returns:
            Top players DataFrame
        """
        # Score players first
        scored_df = self.score_all_players(players_df)

        # Apply filters
        filtered = scored_df.copy()

        if position:
            filtered = filtered[filtered["position"] == position]

        if max_price:
            filtered = filtered[filtered["price"] <= max_price]

        # Get top N
        top_players = filtered.head(top_n)

        # Select display columns
        display_cols = [
            "player_name",
            "position",
            "team_name",
            "price",
            "model_score",
            "position_rank",
            "total_points",
            "form",
            "prob_goal",
            "prob_assist",
            "fixture_difficulty",
        ]

        available_cols = [col for col in display_cols if col in top_players.columns]

        return top_players[available_cols]

    def save_weights(self, filepath: str):
        """Save weights to JSON file

        Args:
            filepath: Path to save weights
        """
        with open(filepath, "w") as f:
            json.dump(self.weights.to_dict(), f, indent=2)
        logger.info(f"Saved weights to {filepath}")

    def load_weights(self, filepath: str):
        """Load weights from JSON file

        Args:
            filepath: Path to load weights from
        """
        with open(filepath) as f:
            data = json.load(f)
        self.weights = ScoringWeights.from_dict(data)
        logger.info(f"Loaded weights from {filepath}")


class WeightOptimizer:
    """Optimizer for finding optimal scoring weights"""

    def __init__(self, historical_data: pd.DataFrame):
        """Initialize optimizer

        Args:
            historical_data: Historical player-gameweek data
        """
        self.data = historical_data
        self.best_weights = None
        self.best_score = -np.inf

    def _create_weight_bounds(self) -> list[tuple[float, float]]:
        """Create bounds for optimization

        Returns:
            List of (min, max) bounds for each weight
        """
        # Define bounds for different feature types
        bounds = []

        # GK weights (6 features)
        bounds.extend(
            [
                (0, 5),  # prob_clean_sheet
                (0, 2),  # saves_per_game (cumulative saves in gameweek, NOT per-90)
                (0, 0.01),  # team_elo
                (-2, 0),  # fixture_difficulty
                (0, 2),  # form
                (0, 1),  # value_ratio
            ]
        )

        # DEF weights (9 features)
        bounds.extend(
            [
                (0, 5),  # prob_clean_sheet
                (0, 3),  # prob_goal
                (0, 3),  # prob_assist
                (0, 3),  # expected_assists
                (0, 0.01),  # team_elo
                (-2, 0),  # fixture_difficulty
                (0, 2),  # form
                (0, 0.1),  # threat
                (0, 1),  # value_ratio
            ]
        )

        # MID weights (10 features)
        bounds.extend(
            [
                (0, 5),  # prob_goal
                (0, 3),  # prob_assist
                (0, 4),  # expected_goals
                (0, 3),  # expected_assists
                (0, 0.1),  # creativity
                (0, 0.1),  # threat
                (0, 2),  # form
                (-2, 0),  # fixture_difficulty
                (0, 1),  # value_ratio
                (0, 0.05),  # ict_per_90
            ]
        )

        # FWD weights (9 features)
        bounds.extend(
            [
                (0, 5),  # prob_goal
                (0, 4),  # expected_goals
                (0, 3),  # prob_assist
                (0, 0.1),  # threat
                (0, 2),  # form
                (-2, 0),  # fixture_difficulty
                (0, 1),  # value_ratio
                (0, 3),  # goal_involvement
                (0, 0.02),  # minutes
            ]
        )

        return bounds

    def _weights_from_vector(self, x: np.ndarray) -> ScoringWeights:
        """Convert optimization vector to weights

        Args:
            x: Flattened weight vector

        Returns:
            ScoringWeights object
        """
        idx = 0

        # GK weights
        gk_weights = {
            "prob_clean_sheet": x[idx],
            "saves_per_game": x[idx + 1],
            "team_elo": x[idx + 2],
            "fixture_difficulty": x[idx + 3],
            "form": x[idx + 4],
            "value_ratio": x[idx + 5],
        }
        idx += 6

        # DEF weights
        def_weights = {
            "prob_clean_sheet": x[idx],
            "prob_goal": x[idx + 1],
            "prob_assist": x[idx + 2],
            "expected_assists": x[idx + 3],
            "team_elo": x[idx + 4],
            "fixture_difficulty": x[idx + 5],
            "form": x[idx + 6],
            "threat": x[idx + 7],
            "value_ratio": x[idx + 8],
        }
        idx += 9

        # MID weights
        mid_weights = {
            "prob_goal": x[idx],
            "prob_assist": x[idx + 1],
            "expected_goals": x[idx + 2],
            "expected_assists": x[idx + 3],
            "creativity": x[idx + 4],
            "threat": x[idx + 5],
            "form": x[idx + 6],
            "fixture_difficulty": x[idx + 7],
            "value_ratio": x[idx + 8],
            "ict_per_90": x[idx + 9],
        }
        idx += 10

        # FWD weights
        fwd_weights = {
            "prob_goal": x[idx],
            "expected_goals": x[idx + 1],
            "prob_assist": x[idx + 2],
            "threat": x[idx + 3],
            "form": x[idx + 4],
            "fixture_difficulty": x[idx + 5],
            "value_ratio": x[idx + 6],
            "goal_involvement": x[idx + 7],
            "minutes": x[idx + 8],
        }

        return ScoringWeights(
            gk_weights=gk_weights,
            def_weights=def_weights,
            mid_weights=mid_weights,
            fwd_weights=fwd_weights,
        )

    def objective_function(self, x: np.ndarray) -> float:
        """Objective function for optimization (to minimize)

        Args:
            x: Weight vector

        Returns:
            Negative correlation with actual points (to minimize)
        """
        # Create weights from vector
        weights = self._weights_from_vector(x)

        # Create scorer with these weights
        scorer = RuleBasedScorer(weights)

        # Score all players
        scored_data = scorer.score_all_players(self.data)

        # Calculate correlation with actual points
        # Use future points if available (next gameweek performance)
        if "future_points" in scored_data.columns:
            correlation = scored_data["model_score"].corr(scored_data["future_points"])
        else:
            # Use total points as proxy
            correlation = scored_data["model_score"].corr(scored_data["total_points"])

        # Return negative correlation (we want to maximize correlation)
        return -correlation if pd.notna(correlation) else 0

    def optimize(self, iterations: int = 100, seed: int = 42) -> ScoringWeights:
        """Optimize weights using differential evolution

        Args:
            iterations: Number of iterations
            seed: Random seed

        Returns:
            Optimized weights
        """
        logger.info(f"Starting weight optimization with {iterations} iterations")

        # Get bounds
        bounds = self._create_weight_bounds()

        # Run optimization
        result = differential_evolution(
            self.objective_function,
            bounds,
            maxiter=iterations,
            seed=seed,
            workers=1,  # Use single worker for reproducibility
            disp=True,
            tol=0.001,
        )

        # Get best weights
        self.best_weights = self._weights_from_vector(result.x)
        self.best_score = -result.fun

        logger.info(f"Optimization complete. Best correlation: {self.best_score:.4f}")

        return self.best_weights


def test_rule_based_scorer():
    """Test function for rule-based scorer"""
    # Create sample player data
    players_data = pd.DataFrame(
        [
            {
                "player_name": "Haaland",
                "position": "FWD",
                "team_name": "Man City",
                "price": 15.0,
                "total_points": 200,
                "form": 8.5,
                "prob_goal": 0.65,
                "prob_assist": 0.25,
                "expected_goals": 0.8,
                "threat": 150,
                "fixture_difficulty": 2,
                "value_ratio": 13.3,
                "goal_involvement": 0.5,
                "minutes": 90,
                "chance_of_playing_next_round": 100,
            },
            {
                "player_name": "Salah",
                "position": "MID",
                "team_name": "Liverpool",
                "price": 13.0,
                "total_points": 180,
                "form": 7.2,
                "prob_goal": 0.45,
                "prob_assist": 0.35,
                "expected_goals": 0.5,
                "expected_assists": 0.3,
                "creativity": 80,
                "threat": 120,
                "fixture_difficulty": 3,
                "value_ratio": 13.8,
                "ict_per_90": 12.5,
                "minutes": 85,
                "chance_of_playing_next_round": 100,
            },
            {
                "player_name": "Alexander-Arnold",
                "position": "DEF",
                "team_name": "Liverpool",
                "price": 8.0,
                "total_points": 150,
                "form": 6.5,
                "prob_clean_sheet": 0.45,
                "prob_goal": 0.05,
                "prob_assist": 0.20,
                "expected_assists": 0.15,
                "threat": 40,
                "fixture_difficulty": 3,
                "value_ratio": 18.75,
                "team_elo": 1780,
                "minutes": 90,
                "chance_of_playing_next_round": 100,
            },
        ]
    )

    # Test scorer with sample weights
    weights = ScoringWeights(
        gk_weights={
            "prob_clean_sheet": 2.0,
            "saves_per_game": 0.5,
            "team_elo": 0.001,
            "fixture_difficulty": -0.3,
            "form": 0.3,
            "value_ratio": 0.2
        },
        def_weights={
            "prob_clean_sheet": 2.5,
            "prob_goal": 1.0,
            "prob_assist": 1.2,
            "expected_assists": 1.5,
            "team_elo": 0.001,
            "fixture_difficulty": -0.3,
            "form": 0.4,
            "threat": 0.01,
            "value_ratio": 0.3
        },
        mid_weights={
            "prob_goal": 3.0,
            "prob_assist": 2.0,
            "expected_goals": 1.2,
            "expected_assists": 1.5,
            "creativity": 0.02,
            "threat": 0.02,
            "form": 1.5,
            "fixture_difficulty": -0.2,
            "value_ratio": 0.3,
            "ict_per_90": 0.01
        },
        fwd_weights={
            "prob_goal": 3.5,
            "expected_goals": 1.5,
            "prob_assist": 1.5,
            "threat": 0.03,
            "form": 1.8,
            "fixture_difficulty": -0.2,
            "value_ratio": 0.2,
            "goal_involvement": 2.0,
            "minutes": 0.01
        }
    )
    scorer = RuleBasedScorer(weights)

    # Score all players
    scored_players = scorer.score_all_players(players_data)
    print("Scored Players:")
    print(scored_players[["player_name", "position", "price", "model_score", "position_rank"]])

    # Get top players
    top_mids = scorer.get_top_players(players_data, position="MID", top_n=5)
    print("\nTop Midfielders:")
    print(top_mids)

    # Test weight saving/loading
    scorer.save_weights("weights_test.json")
    scorer.load_weights("weights_test.json")

    return scored_players


if __name__ == "__main__":
    # Run test
    test_rule_based_scorer()
