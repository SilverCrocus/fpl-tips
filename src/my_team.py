"""
My Team Management Module
Handles personalized team analysis and transfer recommendations
Uses MILP optimization for transfers and chip timing
Captain selection simplified to argmax (highest expected points)
With strategic chip timing based on FPL best practices
"""

import logging
from dataclasses import dataclass
from typing import Optional

import pandas as pd

# Import strategic chip advisor
from .chip_strategy import StrategicChipAdvisor

# Import MILP components (only for transfers now - captain selection simplified to argmax)
from .milp_team_manager import MILPTransferOptimizer

# Import strategic transfer evaluator
from .transfer_strategy import StrategicTransferEvaluator

# Import centralized captain scorer
from .captain_scorer import calculate_captain_selection_score, calculate_captain_score

logger = logging.getLogger(__name__)

# Expected points calculation constants
# Configurable parameters for penalty expectations
PENALTY_PROB_PER_GAME = 0.15  # Average penalties per game for main penalty taker
PENALTY_CONVERSION_RATE = 0.80  # Average success rate for penalties (~80%)


@dataclass
class MyTeam:
    """Represents user's current FPL team"""

    players: list[int]  # Player IDs
    captain: int
    vice_captain: int
    bank: float
    free_transfers: int = 1
    wildcard_available: bool = True
    free_hit_available: bool = True
    bench_boost_available: bool = True
    triple_captain_available: bool = True


@dataclass
class TransferRecommendation:
    """Transfer recommendation"""

    player_out: dict  # Player to remove
    player_in: dict  # Player to bring in
    net_cost: float
    score_improvement: float
    reason: str
    priority: int  # 1=urgent, 2=recommended, 3=optional
    hit_evaluation: Optional[dict] = None  # Strategic hit evaluation
    is_constraint_critical: bool = False  # Required to maintain FPL constraints
    constraint_reason: Optional[str] = None  # Explanation of constraint dependency


class TeamAnalyzer:
    """Analyze user's team and provide recommendations"""

    def __init__(
        self,
        scorer,
        data: pd.DataFrame,
        fixture_analyzer: Optional[object] = None,
        current_gw: Optional[int] = None
    ):
        """Initialize team analyzer

        Args:
            scorer: Scorer object for player evaluation
            data: Player data DataFrame
            fixture_analyzer: Optional FixtureAnalyzer for multi-GW fixture analysis
            current_gw: Current gameweek number
        """
        self.scorer = scorer
        self.data = data
        self.fixture_conflicts = []  # Track fixture conflicts
        self.fixture_analyzer = fixture_analyzer
        self.current_gw = current_gw

    @staticmethod
    def calculate_expected_points_with_variance(player_row: pd.Series) -> dict:
        """UNIFIED EXPECTED POINTS CALCULATION - Single source of truth

        Calculates expected FPL points with variance estimation for captain selection.
        Uses hybrid scoring: TAB odds (when available) > LSTM predictions > rule-based.

        Args:
            player_row: Player data with odds, LSTM predictions, and stats

        Returns:
            Dictionary with:
                - expected_points: Mean expected points
                - variance: Points variance (for captain risk assessment)
                - goal_points: Expected goal points component
                - assist_points: Expected assist points component
                - cs_points: Expected clean sheet points component
                - bonus_points: Expected bonus points
                - data_source: 'odds', 'lstm', or 'rule_based'
        """
        import logging
        logger = logging.getLogger(__name__)

        position = player_row.get('position', 'MID')
        player_name = player_row.get('player_name', 'Unknown')
        has_goal_odds = player_row.get('has_goal_odds', False)

        # Base points for playing
        base_points = 2.0

        # Track data source quality for variance calculation
        data_source = 'rule_based'  # Default

        # ===== GOALS =====
        goal_prob = None
        if has_goal_odds and pd.notna(player_row.get('prob_goal')):
            # Best: Real betting odds (player-specific)
            goal_prob = player_row.get('prob_goal')
            data_source = 'odds'
        elif pd.notna(player_row.get('lstm_xG')):
            # Good: LSTM prediction
            goal_prob = player_row.get('lstm_xG')
            if data_source == 'rule_based':
                data_source = 'lstm'
        elif pd.notna(player_row.get('expected_goals_per_90')):
            # Fallback: FPL xG per 90 (requires minutes adjustment)
            minutes = player_row.get('minutes', 90)
            minutes_factor = min(1.0, minutes / 90) if minutes > 0 else 0.5
            goal_prob = player_row.get('expected_goals_per_90') * minutes_factor
        else:
            goal_prob = 0

        goal_prob = max(0.0, min(1.0, goal_prob))

        # Position-specific goal points
        if position in ['GK', 'DEF']:
            goal_points = goal_prob * 6
        elif position == 'MID':
            goal_points = goal_prob * 5
        else:  # FWD
            goal_points = goal_prob * 4

        # ===== ASSISTS =====
        assist_prob = None
        if pd.notna(player_row.get('prob_assist')):
            # TAB assist odds (if available)
            assist_prob = player_row.get('prob_assist')
        elif pd.notna(player_row.get('lstm_xA')):
            # LSTM prediction
            assist_prob = player_row.get('lstm_xA')
        elif pd.notna(player_row.get('expected_assists_per_90')):
            # FPL xA per 90
            minutes = player_row.get('minutes', 90)
            minutes_factor = min(1.0, minutes / 90) if minutes > 0 else 0.5
            assist_prob = player_row.get('expected_assists_per_90') * minutes_factor
        else:
            assist_prob = 0

        assist_prob = max(0.0, min(1.0, assist_prob))
        assist_points = assist_prob * 3

        # ===== CLEAN SHEETS =====
        # Team-based, all defenders on same team share this
        cs_prob = player_row.get('prob_clean_sheet', 0)
        if pd.isna(cs_prob):
            cs_prob = player_row.get('lstm_xCS', 0)
        if pd.isna(cs_prob):
            cs_prob = 0

        cs_prob = max(0.0, min(1.0, cs_prob))

        # FWD and MID do NOT get clean sheet points
        if position == 'FWD':
            if cs_prob > 0:
                raise ValueError(
                    f"DATA ERROR: FWD {player_name} has prob_clean_sheet={cs_prob:.3f}. "
                    f"Forwards do not earn clean sheet points in FPL."
                )
            cs_points = 0
        elif position == 'MID':
            cs_points = cs_prob * 1
        else:  # GK, DEF
            cs_points = cs_prob * 4

        # ===== SAVES (GK only) =====
        saves_points = 0
        if position == 'GK':
            saves = player_row.get('saves_per_90', player_row.get('saves', 0))
            if pd.notna(saves):
                saves_points = saves / 3  # 1 point per 3 saves

        # ===== BONUS POINTS =====
        # Players who score/assist have ~30% chance of 2 bonus points
        # Defenders with CS have ~20% chance of 2 bonus points
        if goal_prob > 0.3 or assist_prob > 0.3:
            bonus_points = (goal_prob + assist_prob) * 0.3 * 2.0
        elif position in ['GK', 'DEF'] and cs_prob > 0.5:
            bonus_points = cs_prob * 0.2 * 2.0
        else:
            bonus_points = 0

        # ===== PENALTIES =====
        # Use team-specific penalty data if available
        penalty_points = 0
        is_penalty_taker = player_row.get('penalties_order', 0)
        if pd.notna(is_penalty_taker) and is_penalty_taker == 1:
            # Team penalty rate: average ~0.15 penalties per game per TEAM
            # Penalty conversion: ~75%
            penalty_prob = 0.15 * 0.75  # = 0.1125 per game
            if position == 'MID':
                penalty_points = penalty_prob * 5
            elif position == 'FWD':
                penalty_points = penalty_prob * 4
            elif position == 'DEF':
                penalty_points = penalty_prob * 6

        # ===== TOTAL EXPECTED POINTS =====
        expected_points = (
            base_points +
            goal_points +
            assist_points +
            cs_points +
            saves_points +
            bonus_points +
            penalty_points
        )

        # Apply availability penalty
        status = player_row.get('status')
        if pd.notna(status) and status in ['s', 'i', 'u']:
            expected_points = 0  # Definitely unavailable
        else:
            chance = player_row.get('chance_of_playing_next_round')
            if pd.notna(chance) and chance < 75:
                expected_points *= (chance / 100)

        # ===== VARIANCE CALCULATION (for captain selection) =====
        # Higher variance = riskier pick
        # Calculate based on volatility of outcomes

        # Goal variance (binomial: p * (1-p) * points^2)
        goal_multiplier = 6 if position in ['GK', 'DEF'] else 5 if position == 'MID' else 4
        goal_variance = goal_prob * (1 - goal_prob) * (goal_multiplier ** 2)

        # Assist variance
        assist_variance = assist_prob * (1 - assist_prob) * (3 ** 2)

        # CS variance
        cs_multiplier = 4 if position in ['GK', 'DEF'] else 1 if position == 'MID' else 0
        cs_variance = cs_prob * (1 - cs_prob) * (cs_multiplier ** 2)

        # Bonus variance (uncertain component)
        bonus_variance = bonus_points * 2  # Bonus is inherently volatile

        # Data source uncertainty
        # Odds = low uncertainty, LSTM = medium, rule-based = high
        uncertainty_multiplier = {
            'odds': 1.0,
            'lstm': 1.5,
            'rule_based': 2.0
        }[data_source]

        total_variance = (goal_variance + assist_variance + cs_variance + bonus_variance) * uncertainty_multiplier

        return {
            'expected_points': round(expected_points, 2),
            'variance': round(total_variance, 2),
            'goal_points': round(goal_points, 2),
            'assist_points': round(assist_points, 2),
            'cs_points': round(cs_points, 2),
            'bonus_points': round(bonus_points, 2),
            'saves_points': round(saves_points, 2),
            'penalty_points': round(penalty_points, 2),
            'data_source': data_source
        }

    def calculate_expected_points(self, player_row: pd.Series) -> float:
        """Calculate expected FPL points (backward compatibility wrapper)

        For new code, use calculate_expected_points_with_variance() instead.
        """
        result = self.calculate_expected_points_with_variance(player_row)
        return result['expected_points']

    def _validate_data_for_optimization(
        self,
        data: pd.DataFrame,
        required_fields: list[str],
        min_rows: int,
        operation_name: str
    ) -> dict | None:
        """Validate data completeness for expensive MILP operations

        This prevents crashes by checking data requirements before calling
        computationally expensive optimizers.

        Args:
            data: DataFrame to validate
            required_fields: List of required column names
            min_rows: Minimum number of rows required
            operation_name: Human-readable operation name for error messages

        Returns:
            None if data is valid, error dict with diagnostic info if insufficient
        """
        # Check for required fields
        missing_fields = [f for f in required_fields if f not in data.columns]
        if missing_fields:
            logger.warning(
                f"Cannot perform {operation_name}: missing required fields {missing_fields}"
            )
            return {
                "status": "insufficient_data",
                "error": f"Missing required fields for {operation_name}: {missing_fields}",
                "recommendation": "Run 'uv run python fpl.py fetch-data' to populate complete player data",
                "operation": operation_name,
            }

        # Check for fields with all NULL values
        null_fields = [f for f in required_fields if data[f].isna().all()]
        if null_fields:
            logger.warning(
                f"Cannot perform {operation_name}: fields have all NULL values {null_fields}"
            )
            return {
                "status": "insufficient_data",
                "error": f"Fields contain no data for {operation_name}: {null_fields}",
                "recommendation": "Run 'fetch-data' to populate player data",
                "operation": operation_name,
            }

        # Check minimum row count
        if len(data) < min_rows:
            logger.warning(
                f"Cannot perform {operation_name}: only {len(data)} rows "
                f"(minimum {min_rows} required)"
            )
            return {
                "status": "insufficient_data",
                "error": f"Not enough data for {operation_name}: {len(data)} rows (need at least {min_rows})",
                "recommendation": "Run 'fetch-data' to load complete dataset",
                "available": len(data),
                "required": min_rows,
                "operation": operation_name,
            }

        return None  # Data is valid

    def analyze_team(self, my_team: MyTeam) -> dict:
        """Comprehensive team analysis

        Args:
            my_team: User's current team

        Returns:
            Analysis dictionary with insights
        """
        analysis = {}

        # Get team players data
        team_data = self.data[self.data["player_id"].isin(my_team.players)]

        # Overall metrics
        analysis["total_team_value"] = team_data["price"].sum()
        # Calculate expected points using TAB odds and LSTM predictions
        team_data["expected_points"] = team_data.apply(self.calculate_expected_points, axis=1)
        analysis["total_expected_points"] = team_data["expected_points"].sum()
        analysis["average_ownership"] = team_data["selected_by_percent"].mean()

        # Position breakdown
        position_counts = team_data["position"].value_counts()
        analysis["position_breakdown"] = position_counts.to_dict()

        # Team distribution
        team_counts = team_data["team_name"].value_counts()
        analysis["team_distribution"] = team_counts.to_dict()

        # Identify weaknesses
        analysis["weaknesses"] = self._identify_weaknesses(team_data)

        # Fixture analysis
        analysis["fixture_analysis"] = self._analyze_fixtures(team_data)

        # Captain analysis (may fail gracefully if data incomplete)
        captain_analysis = self._analyze_captain(team_data, my_team.captain)
        if captain_analysis.get("status") in ["insufficient_data", "incomplete_team"]:
            logger.warning(
                f"Captain analysis skipped: {captain_analysis.get('error')} "
                f"- {captain_analysis.get('recommendation')}"
            )
        analysis["captain_analysis"] = captain_analysis

        return analysis

    def get_post_transfer_lineup(
        self, team_data: pd.DataFrame, transfers: list[TransferRecommendation]
    ) -> dict:
        """Get lineup suggestion after applying recommended transfers

        Args:
            team_data: Current team DataFrame
            transfers: List of transfer recommendations to apply

        Returns:
            Dictionary with post-transfer lineup
        """
        # Create a copy of team data
        new_team_data = team_data.copy()

        # Apply transfers
        for transfer in transfers:
            # Remove player out
            new_team_data = new_team_data[new_team_data["player_id"] != transfer.player_out["id"]]

            # Add player in
            # Get full data for the new player
            new_player_data = self.data[self.data["player_id"] == transfer.player_in["id"]]
            if not new_player_data.empty:
                new_team_data = pd.concat([new_team_data, new_player_data], ignore_index=True)

        # Generate lineup for the new team
        return self.get_lineup_suggestion(new_team_data)

    def get_lineup_suggestion(self, team_data: pd.DataFrame) -> dict:
        """Suggest optimal starting 11 and bench order

        Args:
            team_data: DataFrame with team players

        Returns:
            Dictionary with lineup suggestion
        """
        # Score all players for lineup selection
        team_data = team_data.copy()

        # Use model_score for expected points (consistent with captain selection)
        # CRITICAL FIX: Use same scoring method as captain to avoid confusion
        # model_score comes from rule_based_scorer or xgboost_scorer
        team_data["expected_points"] = team_data["model_score"]

        # Add lineup score based on form, availability, and fixtures
        team_data["lineup_score"] = 0

        # Base score from model_score (expected points) - prioritize actual expected output
        # Reduced form weight from 2x to 0.5x to prevent low-scoring high-form players starting
        # over high-scoring proven performers (e.g., João Pedro 6.0 pts > Anthony 2.6 pts)
        if "form" in team_data.columns:
            team_data["lineup_score"] += team_data["form"] * 0.5
        # Use model_score for lineup decisions (primary factor)
        team_data["lineup_score"] += team_data["model_score"] * 2

        # Penalize for difficult fixtures
        if "fixture_difficulty" in team_data.columns:
            team_data["lineup_score"] += 5 - team_data["fixture_difficulty"]

        # Heavy penalty for injured/doubtful players
        if "chance_of_playing_next_round" in team_data.columns:
            team_data = team_data.copy()
            team_data.loc[team_data["chance_of_playing_next_round"] < 75, "lineup_score"] *= 0.3
        if "is_available" in team_data.columns:
            if "chance_of_playing_next_round" not in team_data.columns:
                team_data = team_data.copy()
            team_data.loc[team_data["is_available"] == 0, "lineup_score"] *= 0.1

        # Separate by position
        gkp = team_data[team_data["position"] == "GK"].sort_values("lineup_score", ascending=False)
        defs = team_data[team_data["position"] == "DEF"].sort_values(
            "lineup_score", ascending=False
        )
        mids = team_data[team_data["position"] == "MID"].sort_values(
            "lineup_score", ascending=False
        )
        fwds = team_data[team_data["position"] == "FWD"].sort_values(
            "lineup_score", ascending=False
        )

        # Determine best formation based on available players and scores
        formations = []

        # Try common formations
        for def_count, mid_count, fwd_count in [
            (3, 4, 3),
            (3, 5, 2),
            (4, 3, 3),
            (4, 4, 2),
            (4, 5, 1),
            (5, 3, 2),
            (5, 4, 1),
        ]:
            if len(defs) >= def_count and len(mids) >= mid_count and len(fwds) >= fwd_count:
                # Calculate formation score
                formation_score = (
                    gkp.head(1)["lineup_score"].sum()
                    + defs.head(def_count)["lineup_score"].sum()
                    + mids.head(mid_count)["lineup_score"].sum()
                    + fwds.head(fwd_count)["lineup_score"].sum()
                )
                formations.append(
                    {
                        "formation": f"{def_count}-{mid_count}-{fwd_count}",
                        "score": formation_score,
                        "def": def_count,
                        "mid": mid_count,
                        "fwd": fwd_count,
                    }
                )

        if not formations:
            return {"status": "insufficient_players"}

        # Pick best formation
        best_formation = max(formations, key=lambda x: x["score"])

        # Select starting 11
        starting_11 = []
        bench = []

        # Always play 1 goalkeeper
        if len(gkp) > 0:
            starting_11.append(gkp.iloc[0].to_dict())
            for _, player in gkp.iloc[1:].iterrows():
                bench.append(player.to_dict())

        # Add defenders
        for _, player in defs.head(best_formation["def"]).iterrows():
            starting_11.append(player.to_dict())
        for _, player in defs.iloc[best_formation["def"] :].iterrows():
            bench.append(player.to_dict())

        # Add midfielders
        for _, player in mids.head(best_formation["mid"]).iterrows():
            starting_11.append(player.to_dict())
        for _, player in mids.iloc[best_formation["mid"] :].iterrows():
            bench.append(player.to_dict())

        # Add forwards
        for _, player in fwds.head(best_formation["fwd"]).iterrows():
            starting_11.append(player.to_dict())
        for _, player in fwds.iloc[best_formation["fwd"] :].iterrows():
            bench.append(player.to_dict())

        # Sort bench by score (best first for auto-sub priority)
        if len(bench) > 0:
            bench = sorted(bench, key=lambda x: x.get("lineup_score", 0), reverse=True)

        # Calculate total expected points for starting XI
        total_expected_points = sum(p.get("expected_points", 0) for p in starting_11)

        return {
            "formation": best_formation["formation"],
            "formation_score": best_formation["score"],
            "total_expected_points": round(total_expected_points, 1),
            "starting_11": [
                {
                    "name": p.get("player_name", "Unknown"),
                    "position": p.get("position", "Unknown"),
                    "score": round(p.get("lineup_score", 0), 1),
                    "expected_points": round(p.get("expected_points", 0), 1),
                }
                for p in starting_11
            ],
            "bench": [
                {
                    "name": p.get("player_name", "Unknown"),
                    "position": p.get("position", "Unknown"),
                    "score": round(p.get("lineup_score", 0), 1),
                    "expected_points": round(p.get("expected_points", 0), 1),
                }
                for p in bench
            ],
        }

    def _identify_weaknesses(self, team_data: pd.DataFrame) -> list[dict]:
        """Identify team weaknesses"""
        weaknesses = []

        # Check for injured/unavailable players
        if "is_available" in team_data.columns:
            unavailable = team_data[team_data["is_available"] == 0]
            for _, player in unavailable.iterrows():
                weaknesses.append(
                    {"type": "unavailable", "player": player["player_name"], "severity": "high"}
                )

        # Check for players with poor form (exclude unavailable players - they're already flagged)
        poor_form = team_data[team_data["form"] < 2.0]
        if "is_available" in team_data.columns:
            poor_form = poor_form[poor_form["is_available"] != 0]

        for _, player in poor_form.iterrows():
            weaknesses.append(
                {
                    "type": "poor_form",
                    "player": player["player_name"],
                    "form": player["form"],
                    "severity": "medium",
                }
            )

        # Check for players with difficult current fixtures
        # Note: Using fixture_difficulty (current gameweek) instead of removed fixture_diff_next5
        if "fixture_difficulty" in team_data.columns:
            # Ensure numeric dtype
            if pd.api.types.is_numeric_dtype(team_data["fixture_difficulty"]):
                hard_fixtures = team_data[team_data["fixture_difficulty"] > 4]
                for _, player in hard_fixtures.iterrows():
                    weaknesses.append(
                        {
                            "type": "hard_fixtures",
                            "player": player["player_name"],
                            "difficulty": player["fixture_difficulty"],
                            "severity": "low",
                        }
                    )

        return weaknesses

    def _analyze_fixtures(self, team_data: pd.DataFrame) -> dict:
        """Analyze team's current gameweek fixtures

        Note: Uses fixture_difficulty (current gameweek) instead of removed forward-looking
        fixture_diff_next5 to prevent data leakage.
        """
        if "fixture_difficulty" not in team_data.columns:
            return {"status": "no_fixture_data"}

        # Ensure column is numeric dtype (prevent dtype=object issues)
        if not pd.api.types.is_numeric_dtype(team_data["fixture_difficulty"]):
            logger.warning("fixture_difficulty has non-numeric dtype, cannot analyze fixtures")
            return {"status": "no_fixture_data"}

        return {
            "average_difficulty": team_data["fixture_difficulty"].mean(),
            "easiest_fixtures": team_data.nsmallest(3, "fixture_difficulty")[
                ["player_name", "team_name", "fixture_difficulty"]
            ].to_dict("records"),
            "hardest_fixtures": team_data.nlargest(3, "fixture_difficulty")[
                ["player_name", "team_name", "fixture_difficulty"]
            ].to_dict("records"),
        }

    def _analyze_captain(self, team_data: pd.DataFrame, captain_id: int) -> dict:
        """Analyze captain choice using MILP optimization

        Args:
            team_data: DataFrame with team players
            captain_id: Current captain player ID

        Returns:
            Captain analysis dictionary

        Raises:
            ValueError: If MILP optimization fails
        """
        # CRITICAL FIX: Validate data completeness before MILP optimization
        # Prevents crash when database has incomplete team data

        # Check for required fields
        required_fields = ['player_id', 'player_name', 'position', 'model_score']
        missing_fields = [f for f in required_fields if f not in team_data.columns]

        if missing_fields:
            logger.warning(f"Cannot perform captain analysis: missing fields {missing_fields}")
            return {
                "status": "insufficient_data",
                "error": f"Missing required fields: {missing_fields}",
                "recommendation": "Run 'uv run python fpl.py fetch-data' to populate complete player data",
                "current_captain": captain_id,
                "reason": "Database has incomplete player records"
            }

        # Check for fields with all NULL values
        null_fields = [f for f in required_fields if team_data[f].isna().all()]
        if null_fields:
            logger.warning(f"Cannot perform captain analysis: fields have all NULL values {null_fields}")
            return {
                "status": "insufficient_data",
                "error": f"Fields contain no data: {null_fields}",
                "recommendation": "Run 'fetch-data' to populate player data",
                "current_captain": captain_id,
                "reason": "Required fields are empty"
            }

        # Check for minimum viable team size (need at least 2 outfield for captain + vice)
        outfield_players = team_data[team_data["position"] != "GK"]
        if len(outfield_players) < 2:
            logger.warning(
                f"Cannot perform captain analysis: only {len(outfield_players)} outfield players "
                f"found in database (need at least 2)"
            )
            return {
                "status": "incomplete_team",
                "error": f"Only {len(outfield_players)} outfield players found (need at least 2)",
                "recommendation": "Run 'fetch-data' to load your complete team",
                "current_captain": captain_id,
                "available_players": len(team_data),
                "reason": "Insufficient team data for captain selection"
            }

        # SIMPLIFIED APPROACH: Use argmax instead of MILP optimization
        # Captain selection is just finding the player with highest expected points - no constraints needed
        # CRITICAL: Do NOT consider ownership for captain selection - pick the highest expected points

        # Calculate captain selection scores for all outfield players
        captain_results = outfield_players.apply(
            lambda row: calculate_captain_selection_score(
                row,
                consider_effective_ownership=False,  # FIXED: Pure expected points, no ownership penalties
                scorer=self.scorer,
                data=self.data
            ),
            axis=1,
        )

        # Add scores to dataframe for ranking
        outfield_with_scores = outfield_players.copy()
        outfield_with_scores["captain_score"] = captain_results.apply(lambda x: x["selection_score"])
        outfield_with_scores["expected_points"] = captain_results.apply(lambda x: x["expected_points"])

        # Sort by captain selection score (highest first)
        # Multi-column sort to handle ties: captain_score → expected_points → form
        sorted_candidates = outfield_with_scores.sort_values(
            by=["captain_score", "expected_points", "form"],
            ascending=[False, False, False]
        )

        # Validation: Log ties in top candidates for debugging
        if len(sorted_candidates) >= 2:
            top_two_score_diff = sorted_candidates.iloc[0]["captain_score"] - sorted_candidates.iloc[1]["captain_score"]
            if abs(top_two_score_diff) < 0.01:  # Effectively tied
                logger.info(
                    f"Captain tie detected: {sorted_candidates.iloc[0]['player_name']} "
                    f"({sorted_candidates.iloc[0]['captain_score']:.2f}) vs "
                    f"{sorted_candidates.iloc[1]['player_name']} "
                    f"({sorted_candidates.iloc[1]['captain_score']:.2f}) - "
                    f"tie-broken by expected_points: {sorted_candidates.iloc[0]['expected_points']:.2f} vs "
                    f"{sorted_candidates.iloc[1]['expected_points']:.2f}"
                )

        # Get top 3 candidates
        captain = sorted_candidates.iloc[0]
        vice = sorted_candidates.iloc[1] if len(sorted_candidates) > 1 else captain
        third = sorted_candidates.iloc[2] if len(sorted_candidates) > 2 else vice

        # Get current captain data
        captain_data = team_data[team_data["player_id"] == captain_id]
        current_captain_name = (
            captain_data.iloc[0]["player_name"] if not captain_data.empty else "Unknown"
        )

        # Check if current captain is optimal
        is_optimal = (captain["player_id"] == captain_id)

        # Build top 3 options list
        top_options = [
            {
                "player": captain["player_name"],
                "score": captain["captain_score"],
                "expected_points": captain["expected_points"]
            },
            {
                "player": vice["player_name"],
                "score": vice["captain_score"],
                "expected_points": vice["expected_points"]
            },
            {
                "player": third["player_name"],
                "score": third["captain_score"],
                "expected_points": third["expected_points"]
            }
        ]

        return {
            "current_captain": current_captain_name,
            "is_optimal": is_optimal,
            "recommended_captain": {
                "player": captain["player_name"],
                "score": captain["captain_score"],
                "form": captain.get("form", 0),
                "fixture": captain.get("fixture_difficulty", 3),
            },
            "vice_captain": {
                "player": vice["player_name"],
                "score": vice["captain_score"],
            },
            "top_3_options": top_options,
            "method": "Simple argmax (highest expected points)",
            "message": (
                "Optimal" if is_optimal else f"Consider switching to {captain['player_name']}"
            ),
        }

    def get_post_transfer_team_data(
        self,
        team_data: pd.DataFrame,
        transfers: list[TransferRecommendation],
    ) -> pd.DataFrame:
        """Get team data after applying transfers

        Args:
            team_data: Current team data
            transfers: List of transfer recommendations to apply

        Returns:
            DataFrame with post-transfer team data
        """
        # Create new team data by applying transfers
        new_team_data = team_data.copy()

        # Apply each transfer
        for transfer in transfers:
            # Remove transferred out player
            new_team_data = new_team_data[new_team_data["player_id"] != transfer.player_out["id"]]

            # Add transferred in player
            new_player_data = self.data[self.data["player_id"] == transfer.player_in["id"]]
            if not new_player_data.empty:
                new_team_data = pd.concat([new_team_data, new_player_data], ignore_index=True)

        return new_team_data

    def get_post_transfer_captain_analysis(
        self,
        team_data: pd.DataFrame,
        transfers: list[TransferRecommendation],
        current_captain_id: int,
    ) -> dict:
        """Analyze captain options for post-transfer team

        Args:
            team_data: Current team data
            transfers: List of transfer recommendations to apply
            current_captain_id: Current captain player ID

        Returns:
            Dictionary with captain analysis for post-transfer team
        """
        # Get the post-transfer team data
        new_team_data = self.get_post_transfer_team_data(team_data, transfers)

        # Check if current captain is still in the team
        captain_in_new_team = current_captain_id in new_team_data["player_id"].values

        # If captain was transferred out, use the best non-GK player as new captain
        if not captain_in_new_team:
            non_gk_data = new_team_data[new_team_data["position"] != "GK"]
            if not non_gk_data.empty:
                # Use model_score to find best player for captaincy
                best_idx = non_gk_data["model_score"].idxmax()
                current_captain_id = non_gk_data.loc[best_idx, "player_id"]

        # Get captain data
        captain = new_team_data[new_team_data["player_id"] == current_captain_id]
        if captain.empty:
            return {"error": "Could not find captain in post-transfer team"}

        # Use the fixed _analyze_captain method (pass the captain_id, not the data)
        return self._analyze_captain(new_team_data, current_captain_id)

    def detect_fixture_conflicts(
        self, team_data: pd.DataFrame, transfers: list[TransferRecommendation] = None
    ) -> list[dict]:
        """Detect when players in team or transfers face each other

        Args:
            team_data: Current team DataFrame
            transfers: List of transfer recommendations to check

        Returns:
            List of fixture conflicts
        """
        conflicts = []

        # Get teams in current squad
        team_players = {}
        if "team_name" in team_data.columns:
            for _, player in team_data.iterrows():
                team = player.get("team_name", "Unknown")
                if team not in team_players:
                    team_players[team] = []
                team_players[team].append(player.get("player_name", "Unknown"))

        # Add transfer players
        if transfers:
            for transfer in transfers:
                # Player coming in
                in_team = transfer.player_in.get("team_name", "Unknown")
                if in_team not in team_players:
                    team_players[in_team] = []
                team_players[in_team].append(transfer.player_in.get("web_name", "Unknown"))

        # Check for opposing fixtures (simplified check based on fixture difficulty)
        # In a full implementation, we'd check actual fixtures
        all_teams = list(team_players.keys())

        for i, team1 in enumerate(all_teams):
            for team2 in all_teams[i + 1 :]:
                # Get average fixture difficulties
                team1_players_df = (
                    team_data[team_data["team_name"] == team1]
                    if "team_name" in team_data.columns
                    else pd.DataFrame()
                )
                team2_players_df = (
                    team_data[team_data["team_name"] == team2]
                    if "team_name" in team_data.columns
                    else pd.DataFrame()
                )

                if not team1_players_df.empty and not team2_players_df.empty:
                    team1_diff = (
                        team1_players_df["fixture_difficulty"].mean()
                        if "fixture_difficulty" in team1_players_df.columns
                        else 3
                    )
                    team2_diff = (
                        team2_players_df["fixture_difficulty"].mean()
                        if "fixture_difficulty" in team2_players_df.columns
                        else 3
                    )

                    # If one team has easy fixtures (<=2) and other has hard (>=4), they might be playing each other
                    if (team1_diff <= 2 and team2_diff >= 4) or (
                        team1_diff >= 4 and team2_diff <= 2
                    ):
                        conflicts.append(
                            {
                                "team1": team1,
                                "team1_players": team_players[team1],
                                "team2": team2,
                                "team2_players": team_players[team2],
                                "type": "opposing_fixture",
                                "severity": "warning",
                                "message": f"⚠️ Players from {team1} and {team2} may face each other - one's success hurts the other's points!",
                            }
                        )

        return conflicts

    def validate_transfers_maintain_constraints(
        self, my_team: MyTeam, transfers: list[TransferRecommendation]
    ) -> dict:
        """Validate that a subset of transfers doesn't violate FPL constraints

        Args:
            my_team: Current team state
            transfers: Subset of transfers to validate

        Returns:
            {
                'valid': bool,
                'violations': list[str],  # Human-readable constraint violations
                'constraint_types': list[str]  # Types: 'team_limit', 'position_count', 'budget'
            }
        """
        # Get current team data
        team_player_ids = my_team.players[:15]
        team_data = self.data[self.data["player_id"].isin(team_player_ids)].copy()

        # Simulate applying transfers
        simulated_team = team_data.copy()

        for transfer in transfers:
            # Remove player out
            simulated_team = simulated_team[
                simulated_team["player_id"] != transfer.player_out["id"]
            ]
            # Add player in
            new_player = self.data[self.data["player_id"] == transfer.player_in["id"]]
            if not new_player.empty:
                simulated_team = pd.concat([simulated_team, new_player], ignore_index=True)

        violations = []
        constraint_types = []

        # Check 1: Max 3 players per team
        team_counts = simulated_team["team"].value_counts()
        for team_id, count in team_counts.items():
            if count > 3:
                # Get team name
                team_name = simulated_team[simulated_team["team"] == team_id].iloc[0].get(
                    "team_name", f"Team {team_id}"
                )
                violations.append(
                    f"{count} players from {team_name} (max 3 allowed)"
                )
                constraint_types.append('team_limit')

        # Check 2: Position counts (2 GK, 5 DEF, 5 MID, 3 FWD)
        required_positions = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
        position_counts = simulated_team["position"].value_counts()

        for position, required in required_positions.items():
            actual = position_counts.get(position, 0)
            if actual != required:
                violations.append(
                    f"{actual} {position} (need exactly {required})"
                )
                constraint_types.append('position_count')

        # Check 3: Budget constraint
        running_budget = my_team.bank
        for transfer in transfers:
            running_budget = running_budget + transfer.player_out["price"] - transfer.player_in["price"]

        if running_budget < -0.1:  # Small tolerance for floating point
            violations.append(
                f"Budget deficit: £{abs(running_budget):.1f}m short"
            )
            constraint_types.append('budget')

        return {
            'valid': len(violations) == 0,
            'violations': violations,
            'constraint_types': constraint_types
        }

    def get_transfer_recommendations(
        self, my_team: MyTeam, num_transfers: int = 2
    ) -> list[TransferRecommendation]:
        """Get transfer recommendations using MILP optimization

        Args:
            my_team: User's current team
            num_transfers: Number of transfers to recommend

        Returns:
            List of transfer recommendations

        Raises:
            ValueError: If MILP optimization fails or data is insufficient
        """
        # INPUT VALIDATION: Check num_transfers parameter
        if num_transfers < 1:
            raise ValueError(f"num_transfers must be at least 1, got {num_transfers}")
        if num_transfers > 15:
            raise ValueError(f"num_transfers cannot exceed 15 (entire squad), got {num_transfers}")

        # VALIDATION: Check data completeness before expensive MILP optimization
        required_fields = ['player_id', 'player_name', 'position', 'price', 'model_score', 'team']

        error = self._validate_data_for_optimization(
            self.data,
            required_fields=required_fields,
            min_rows=30,  # Need 15 current + at least 15 potential transfers
            operation_name="transfer optimization"
        )

        if error:
            raise ValueError(
                f"{error['error']}\n"
                f"💡 Solution: {error['recommendation']}"
            )

        # Check that current team players exist in database
        team_player_ids = set(my_team.players[:15])
        available_player_ids = set(self.data["player_id"].tolist())
        missing_players = team_player_ids - available_player_ids

        if len(missing_players) > 3:  # Allow small amount of missing data (bench players)
            raise ValueError(
                f"Too many team players missing from database: {len(missing_players)}/15\n"
                f"Available: {len(available_player_ids & team_player_ids)}/15 players\n"
                f"💡 Solution: Run 'uv run python fpl.py fetch-data' to load complete player database"
            )

        # Use MILP optimizer (with fixture analysis if available)
        milp_optimizer = MILPTransferOptimizer(
            self.scorer,
            self.data,
            fixture_analyzer=self.fixture_analyzer,
            current_gw=self.current_gw
        )

        result = milp_optimizer.optimize_transfers(
            current_team_ids=my_team.players,
            budget=my_team.bank,
            free_transfers=my_team.free_transfers,
            max_transfers=num_transfers,
            horizon_weeks=5,
        )

        if result.optimization_status != "optimal" or not result.transfers_out:
            # No fallback - raise error so we can fix the issue
            raise ValueError(
                f"MILP optimization failed: {result.optimization_status}\n"
                f"Please check the constraints and data. Consider:\n"
                f"- Is there enough budget for transfers?\n"
                f"- Are there enough eligible players with 180+ minutes?\n"
                f"- Are the team/position constraints satisfiable?"
            )

        # Convert MILP result to TransferRecommendation format
        recommendations = []

        # Initialize strategic evaluator (with fixture analysis if available)
        strategic_evaluator = StrategicTransferEvaluator(
            self.data,
            self.scorer,
            fixture_analyzer=self.fixture_analyzer,
            current_gw=self.current_gw
        )

        # CRITICAL: Allocate free transfers to most urgent players first
        # This ensures suspended/injured players use free transfers, not hits
        urgent_transfers = []
        optional_transfers = []

        for i, (player_out, player_in) in enumerate(zip(result.transfers_out, result.transfers_in)):
            # Get full player data for reason generation
            out_data = self.data[self.data["player_id"] == player_out["id"]]
            in_data = self.data[self.data["player_id"] == player_in["id"]]

            if not out_data.empty and not in_data.empty:
                reason = self._get_transfer_reason(out_data.iloc[0], in_data.iloc[0])
                priority = self._get_transfer_priority(out_data.iloc[0], in_data.iloc[0])

                transfer_data = {
                    'player_out': player_out,
                    'player_in': player_in,
                    'out_data': out_data.iloc[0],
                    'in_data': in_data.iloc[0],
                    'reason': reason,
                    'priority': priority
                }

                if priority == 1:  # URGENT
                    urgent_transfers.append(transfer_data)
                else:
                    optional_transfers.append(transfer_data)
            else:
                # Missing data - treat as optional low priority
                optional_transfers.append({
                    'player_out': player_out,
                    'player_in': player_in,
                    'out_data': None,
                    'in_data': None,
                    'reason': f"Upgrade: {player_in['score']:.1f} vs {player_out['score']:.1f} score",
                    'priority': 3
                })

        # CRITICAL: DO NOT reorder transfers if it breaks budget constraints
        # The MILP has already ordered transfers to ensure affordability
        # Reordering by urgency can make the first transfer unaffordable
        #
        # Instead: Keep MILP order but mark urgency in the transfer data
        # The display layer can show urgency without changing execution order
        reordered_transfers = urgent_transfers + optional_transfers if urgent_transfers else []
        if not reordered_transfers:
            # If no transfers were categorized (empty lists), use original MILP order
            reordered_transfers = []
            for i, (player_out, player_in) in enumerate(zip(result.transfers_out, result.transfers_in)):
                out_data = self.data[self.data["player_id"] == player_out["id"]]
                in_data = self.data[self.data["player_id"] == player_in["id"]]

                if not out_data.empty and not in_data.empty:
                    reason = self._get_transfer_reason(out_data.iloc[0], in_data.iloc[0])
                    priority = self._get_transfer_priority(out_data.iloc[0], in_data.iloc[0])
                else:
                    reason = f"Upgrade: {player_in['score']:.1f} vs {player_out['score']:.1f} score"
                    priority = 3

                reordered_transfers.append({
                    'player_out': player_out,
                    'player_in': player_in,
                    'out_data': out_data.iloc[0] if not out_data.empty else None,
                    'in_data': in_data.iloc[0] if not in_data.empty else None,
                    'reason': reason,
                    'priority': priority
                })
        else:
            # We have categorized transfers - check if reordering breaks budget
            # Simulate execution in reordered sequence
            running_budget = my_team.bank
            reorder_breaks_budget = False

            for transfer_data in urgent_transfers + optional_transfers:
                player_out = transfer_data['player_out']
                player_in = transfer_data['player_in']

                # Check if this transfer is affordable
                budget_after_sale = running_budget + player_out['price']
                if budget_after_sale < player_in['price']:
                    reorder_breaks_budget = True
                    break

                # Update running budget
                running_budget = budget_after_sale - player_in['price']

            # If reordering breaks budget, use original MILP order instead
            if reorder_breaks_budget:
                logger.warning("Reordering by urgency would break budget constraints - keeping MILP execution order")
                reordered_transfers = []
                for i, (player_out, player_in) in enumerate(zip(result.transfers_out, result.transfers_in)):
                    out_data = self.data[self.data["player_id"] == player_out["id"]]
                    in_data = self.data[self.data["player_id"] == player_in["id"]]

                    if not out_data.empty and not in_data.empty:
                        reason = self._get_transfer_reason(out_data.iloc[0], in_data.iloc[0])
                        priority = self._get_transfer_priority(out_data.iloc[0], in_data.iloc[0])
                    else:
                        reason = f"Upgrade: {player_in['score']:.1f} vs {player_out['score']:.1f} score"
                        priority = 3

                    reordered_transfers.append({
                        'player_out': player_out,
                        'player_in': player_in,
                        'out_data': out_data.iloc[0] if not out_data.empty else None,
                        'in_data': in_data.iloc[0] if not in_data.empty else None,
                        'reason': reason,
                        'priority': priority
                    })
            else:
                # Reordering is safe
                optional_transfers.sort(key=lambda t: t['priority'])
                reordered_transfers = urgent_transfers + optional_transfers

        # Build recommendations with correct free transfer allocation
        for i, transfer_data in enumerate(reordered_transfers):
            is_free_transfer = i < my_team.free_transfers

            # Evaluate individual hit (for display)
            if transfer_data['out_data'] is not None and transfer_data['in_data'] is not None:
                hit_evaluation = strategic_evaluator.evaluate_transfer_hit(
                    transfer_data['out_data'], transfer_data['in_data'], is_free_transfer
                )
            else:
                hit_evaluation = None

            recommendations.append(
                TransferRecommendation(
                    player_out=transfer_data['player_out'],
                    player_in=transfer_data['player_in'],
                    net_cost=transfer_data['player_in']["price"] - transfer_data['player_out']["price"],
                    score_improvement=transfer_data['player_in']["score"] - transfer_data['player_out']["score"],
                    reason=transfer_data['reason'],
                    priority=transfer_data['priority'],
                    hit_evaluation=hit_evaluation,
                )
            )

        # CRITICAL FIX: Truncate to requested number BEFORE package evaluation
        # This ensures package evaluation matches what user actually sees
        recommendations = recommendations[:num_transfers]
        reordered_transfers = reordered_transfers[:num_transfers]  # Keep in sync

        # Add package evaluation for all hit transfers (in displayed recommendations only)
        if len(recommendations) > my_team.free_transfers:
            # Collect all hit transfers (those beyond free transfers)
            # CRITICAL: Skip transfers with missing data (out_data/in_data=None)
            hit_transfers = []
            for i, rec in enumerate(recommendations):
                if i >= my_team.free_transfers:
                    transfer_data = reordered_transfers[i]
                    # Only include transfers with valid data
                    if (transfer_data['out_data'] is not None and
                        transfer_data['in_data'] is not None):
                        hit_transfers.append((
                            transfer_data['out_data'],
                            transfer_data['in_data']
                        ))

            # Only evaluate package if we have valid hit transfers
            if hit_transfers:
                # Evaluate the package
                package_eval = strategic_evaluator.evaluate_transfer_package(
                    hit_transfers, my_team.free_transfers
                )

                # Attach package evaluation to first hit transfer with valid evaluation
                if my_team.free_transfers < len(recommendations) and recommendations[my_team.free_transfers].hit_evaluation:
                    recommendations[my_team.free_transfers].hit_evaluation['package_evaluation'] = package_eval

        # CRITICAL: Mark constraint-critical transfers
        # Check if removing any transfer would violate FPL constraints
        for i in range(len(recommendations)):
            # Check if removing this transfer violates constraints
            transfers_without_this = recommendations[:i] + recommendations[i+1:]

            validation = self.validate_transfers_maintain_constraints(
                my_team, transfers_without_this
            )

            if not validation['valid']:
                # This transfer is critical for maintaining constraints
                recommendations[i].is_constraint_critical = True
                recommendations[i].constraint_reason = "; ".join(validation['violations'])
                logger.info(
                    f"Transfer {i+1} marked as constraint-critical: "
                    f"{recommendations[i].player_out['name']} → {recommendations[i].player_in['name']} "
                    f"(reason: {recommendations[i].constraint_reason})"
                )

        return recommendations  # Already truncated above

    def _get_transfer_reason(self, player_out: pd.Series, player_in: pd.Series) -> str:
        """Generate transfer reason"""
        reasons = []

        # Check injury/availability
        if player_out.get("is_available", 1) == 0:
            reasons.append("Injured/unavailable")

        # Check chance of playing
        chance_of_playing = player_out.get("chance_of_playing_next_round", 100)
        if chance_of_playing < 75:
            if chance_of_playing == 0:
                reasons.append("OUT - Not playing")
            elif chance_of_playing <= 25:
                reasons.append(f"DOUBTFUL - {chance_of_playing}% chance")
            elif chance_of_playing <= 50:
                reasons.append(f"50/50 - {chance_of_playing}% chance")
            else:
                reasons.append(f"75% doubt - {chance_of_playing}% chance")

        # Check form difference
        form_diff = player_in.get("form", 0) - player_out.get("form", 0)
        if form_diff > 3:
            reasons.append(f"Much better form (+{form_diff:.1f})")
        elif form_diff > 1:
            reasons.append(f"Better form (+{form_diff:.1f})")

        # Check current fixture difficulty
        # Note: Using fixture_difficulty (current GW) instead of removed fixture_diff_next5
        if "fixture_difficulty" in player_out and "fixture_difficulty" in player_in:
            fix_diff = player_out["fixture_difficulty"] - player_in["fixture_difficulty"]
            if fix_diff > 1:
                reasons.append(f"Better current fixture (diff: {fix_diff:.1f})")

        # Check goal probability
        if "prob_goal" in player_out and "prob_goal" in player_in:
            goal_diff = player_in["prob_goal"] - player_out["prob_goal"]
            if goal_diff > 0.2:
                reasons.append(f"Higher goal threat (+{goal_diff*100:.0f}%)")

        return " | ".join(reasons) if reasons else "Better overall value"

    def _get_transfer_priority(self, player_out: pd.Series, player_in: pd.Series) -> int:
        """Determine transfer priority (1=urgent, 2=recommended, 3=optional)"""

        # Urgent: Player unavailable, injured, or suspended
        # Check both status field and is_available (match MILP logic)
        status = player_out.get("status")
        is_available = player_out.get("is_available", 1)

        if status in ['s', 'i', 'u'] or is_available == 0:
            return 1

        # Check chance of playing (injured/doubtful)
        chance_of_playing = player_out.get("chance_of_playing_next_round", 100)
        if pd.notna(chance_of_playing) and chance_of_playing < 75:  # Less than 75% chance is concerning
            return 1

        # Very poor form is also urgent
        if player_out.get("form", 5) < 1:
            return 1

        # Recommended: Significant score improvement or poor form
        score_diff = player_in.get("model_score", 0) - player_out.get("model_score", 0)
        if score_diff > 3:
            return 2

        # Poor but not terrible form
        if player_out.get("form", 5) < 3:
            return 2

        # Optional: Minor improvements
        return 3


class ChipAdvisor:
    """Advise on chip usage (Wildcard, Free Hit, etc.) using MILP optimization"""

    def __init__(self, data: pd.DataFrame, scorer=None):
        self.data = data
        self.scorer = scorer  # Needed for MILP wildcard optimization

    def get_all_chip_advice(
        self,
        my_team: MyTeam,
        analysis: dict,
        team_data: pd.DataFrame,
        use_strategic: bool = True,
    ) -> dict:
        """Get advice for all available chips using strategic FPL best practices

        Args:
            my_team: User's team
            analysis: Team analysis results
            team_data: DataFrame with team players
            use_strategic: Whether to use strategic DGW/BGW aware logic

        Returns:
            Dictionary with advice for each chip
        """
        # Use strategic advisor for DGW/BGW aware recommendations
        if not use_strategic:
            raise ValueError(
                "Strategic chip advisor is required. Set use_strategic=True.\n"
                "Non-strategic chip advice has been removed per no-fallback policy."
            )

        strategic_advisor = StrategicChipAdvisor(self.data, self.scorer)

        # Get captain analysis for Triple Captain evaluation
        analyzer = TeamAnalyzer(self.scorer, self.data)
        captain_analysis = analyzer._analyze_captain(team_data, my_team.captain)

        # Get team issues for Wildcard evaluation
        team_issues = analysis.get("weaknesses", [])

        # Build available chips dict
        available_chips = {
            "triple_captain": my_team.triple_captain_available,
            "bench_boost": my_team.bench_boost_available,
            "wildcard": my_team.wildcard_available,
            "free_hit": my_team.free_hit_available,
        }

        # Get comprehensive strategic advice
        return strategic_advisor.get_comprehensive_chip_strategy(
            team_data=team_data,
            team_issues=team_issues,
            captain_analysis=captain_analysis,
            available_chips=available_chips,
        )

    def should_use_wildcard(self, my_team: MyTeam, analysis: dict) -> dict:
        """Determine if wildcard should be used

        Args:
            my_team: User's current team
            analysis: Team analysis results

        Returns:
            Advice dictionary
        """
        if not my_team.wildcard_available:
            return {"use": False, "reason": "Wildcard not available"}

        reasons_to_use = []
        score = 0

        # Check team value vs template
        if analysis.get("total_team_value", 100) < 95:
            reasons_to_use.append("Team value significantly below template")
            score += 2

        # Check number of weaknesses
        weaknesses = analysis.get("weaknesses", [])
        high_severity = sum(1 for w in weaknesses if w.get("severity") == "high")
        if high_severity >= 3:
            reasons_to_use.append(f"{high_severity} urgent issues in team")
            score += 3

        # Check fixture swing
        avg_difficulty = analysis.get("fixture_analysis", {}).get("average_difficulty_next5", 3)
        if avg_difficulty > 3.8:
            reasons_to_use.append("Very difficult fixtures ahead")
            score += 2

        # Decision
        if score >= 5:
            return {"use": True, "confidence": "high", "reasons": reasons_to_use}
        elif score >= 3:
            return {"use": "consider", "confidence": "medium", "reasons": reasons_to_use}
        else:
            return {"use": False, "confidence": "low", "reasons": ["Team is in reasonable shape"]}

    def should_use_free_hit(self, my_team: MyTeam, analysis: dict, team_data: pd.DataFrame) -> dict:
        """Determine if free hit should be used

        Free Hit is best for:
        - Blank gameweeks (many teams not playing)
        - Very difficult fixtures for most of your team
        - When many players are injured/unavailable temporarily
        """
        if not my_team.free_hit_available:
            return {"use": False, "reason": "Free Hit not available"}

        reasons = []
        score = 0

        # Check for multiple injuries/unavailable
        weaknesses = analysis.get("weaknesses", [])
        unavailable_count = sum(1 for w in weaknesses if w.get("type") == "unavailable")
        if unavailable_count >= 4:
            reasons.append(f"{unavailable_count} players unavailable")
            score += 3

        # Check fixture difficulty
        avg_difficulty = analysis.get("fixture_analysis", {}).get("average_difficulty_next5", 3)
        if avg_difficulty > 4.0:
            reasons.append("Extremely difficult fixtures")
            score += 2

        # Check if too many players from same team (blank gameweek indicator)
        team_distribution = analysis.get("team_distribution", {})
        max_from_team = max(team_distribution.values()) if team_distribution else 0
        if max_from_team >= 5:
            reasons.append(f"Too many players from one team ({max_from_team})")
            score += 2

        if score >= 4:
            return {"use": True, "confidence": "medium", "reasons": reasons}
        else:
            return {
                "use": False,
                "confidence": "low",
                "reasons": ["Save for blank/difficult gameweek"],
            }

    def should_use_bench_boost(self, team_data: pd.DataFrame) -> dict:
        """Determine if bench boost should be used

        Bench Boost is best when:
        - Bench players have easy fixtures
        - Double gameweek (players play twice)
        - All bench players are fit and starting
        """
        # Separate bench players
        if len(team_data) < 15:
            return {"use": False, "reason": "Incomplete team"}

        # Get bench players (marked as benched)
        bench_players = (
            team_data[team_data.get("is_benched", 0) == 1]
            if "is_benched" in team_data.columns
            else team_data.tail(4)
        )

        # If no bench players found, fall back to last 4 players
        if bench_players.empty or len(bench_players) < 4:
            bench_players = team_data.tail(4)

        # Check bench fixture difficulty
        avg_bench_difficulty = (
            bench_players["fixture_difficulty"].mean()
            if "fixture_difficulty" in bench_players.columns
            else 3
        )

        # Check bench availability
        bench_available = (
            (bench_players.get("is_available", 1) == 1).all()
            if "is_available" in bench_players.columns
            else True
        )

        # Calculate bench expected points
        if "expected_points" in bench_players.columns:
            bench_expected = bench_players["expected_points"].sum()
        elif "model_score" in bench_players.columns:
            bench_expected = bench_players["model_score"].sum()
        else:
            bench_expected = 12  # Default assumption

        reasons = []

        if avg_bench_difficulty <= 2.5:
            reasons.append(f"Easy bench fixtures (avg: {avg_bench_difficulty:.1f})")

        if not bench_available:
            return {"use": False, "confidence": "low", "reasons": ["Bench players unavailable"]}

        if bench_expected >= 20:  # Good bench boost potential
            reasons.append(f"High bench potential ({bench_expected:.0f} pts expected)")
            return {"use": True, "confidence": "high", "reasons": reasons}
        elif bench_expected >= 15:
            return {"use": "consider", "confidence": "medium", "reasons": reasons}
        else:
            return {"use": False, "confidence": "low", "reasons": ["Low bench scoring potential"]}

    def should_use_triple_captain(self, analysis: dict) -> dict:
        """Determine if triple captain should be used

        Triple Captain is best for:
        - Premium captain with very high expected points
        - Easy fixture for captain
        - Double gameweek for captain (best case)
        """
        captain_analysis = analysis.get("captain_analysis", {})

        if not captain_analysis or not captain_analysis.get("recommended_captain"):
            return {"use": False, "reason": "No clear captain choice"}

        top_captain = captain_analysis.get("recommended_captain", {})
        captain_score = top_captain.get("score", 0)
        captain_name = top_captain.get("player", "Unknown")

        # Get player data to check if premium and get model_score
        from src.captain_scorer import is_premium_captain
        team_data = self.data[self.data["player_name"] == captain_name]
        is_premium = False
        model_score = 0  # Default if not found
        if not team_data.empty:
            is_premium = is_premium_captain(team_data.iloc[0])
            model_score = team_data.iloc[0].get("model_score", 0)

        reasons = []

        # High threshold for Triple Captain without additional context
        # Match chip_strategy.py thresholds for consistency
        if captain_score >= 15 and is_premium:
            reasons.append(f"Premium captain with exceptional score ({captain_score:.1f})")
            reasons.append("⚠️ Consider waiting for DGW unless emergency")
            return {
                "use": "consider",
                "confidence": "medium",
                "reasons": reasons,
                "player": captain_name,
                "expected_points": model_score * 3,  # Triple captain multiplier (using actual predicted points, not inflated captain_score)
                "strategic_advice": "⚠️ Consider waiting for DGW unless emergency"
            }
        elif captain_score >= 10 and is_premium:
            reasons.append(f"Premium captain with strong score ({captain_score:.1f})")
            reasons.append("💡 Better to wait for Double Gameweek")
            return {
                "use": False,
                "confidence": "low",
                "reasons": reasons,
                "player": captain_name,
                "strategic_advice": "💡 Wait for DGW when captain plays twice"
            }
        else:
            return {
                "use": False,
                "confidence": "high",
                "reasons": ["Save for premium captain opportunity in DGW"],
                "strategic_advice": "💎 HOLD - wait for optimal opportunities (DGW/BGW)"
            }
