"""
Layer 2: Odds Integrator

Adjusts event probabilities BEFORE Monte Carlo simulation using betting odds.
Uses logit blending (not linear) for proper probability combination.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class OddsData:
    """Betting odds for a player."""
    player_id: int
    player_name: str
    team: str
    anytime_scorer_odds: Optional[float] = None  # Decimal odds (e.g., 3.5)
    first_scorer_odds: Optional[float] = None
    last_scorer_odds: Optional[float] = None
    # Team-level odds (shared across team)
    team_win_odds: Optional[float] = None
    team_clean_sheet_odds: Optional[float] = None
    over_2_5_odds: Optional[float] = None


@dataclass
class BlendedProbabilities:
    """Probabilities after odds adjustment."""
    player_id: int
    p_goal_stats: float
    p_goal_odds: float
    p_goal_blended: float
    p_assist_stats: float
    p_assist_blended: float
    p_clean_sheet_stats: float
    p_clean_sheet_odds: float
    p_clean_sheet_blended: float
    weight_used: float  # Actual weight after Big Delta adjustment
    trust_odds: bool  # True if Big Delta triggered


class OddsIntegrator:
    """
    Integrates betting odds with stats-based probabilities.

    Key Features:
    - Logit blending (not linear average)
    - Per-market debiasing
    - Big Delta heuristic: trust odds more when they diverge significantly
    - Substitute trap prevention: downgrade odds for low-minute players
    """

    # Bookmaker margins (vig) to remove
    MARGIN_MULTIPLIERS = {
        'anytime_scorer': 0.85,  # ~15% overround typically
        'clean_sheet': 0.92,  # ~8% overround
        'match_result': 0.95,  # ~5% overround
        'over_under': 0.92,
    }

    # Big Delta threshold
    BIG_DELTA_THRESHOLD = 0.15
    BIG_DELTA_ODDS_WEIGHT = 0.80  # Trust odds 80% when big delta

    def __init__(
        self,
        default_weight: float = 0.60,
        min_probability: float = 0.001,
    ):
        """
        Initialize odds integrator.

        Args:
            default_weight: Default weight for stats (vs odds) in blend
            min_probability: Minimum probability to avoid log(0)
        """
        self.default_weight = default_weight
        self.min_probability = min_probability

    @staticmethod
    def logit(p: float) -> float:
        """Convert probability to log-odds."""
        p = np.clip(p, 1e-10, 1 - 1e-10)
        return np.log(p / (1 - p))

    @staticmethod
    def inverse_logit(l: float) -> float:
        """Convert log-odds to probability."""
        return 1 / (1 + np.exp(-l))

    def odds_to_probability(
        self,
        decimal_odds: float,
        market: str = 'anytime_scorer',
    ) -> float:
        """
        Convert decimal odds to fair probability (removing margin).

        Args:
            decimal_odds: Decimal odds (e.g., 3.5 means you get £3.50 for £1 stake)
            market: Market type for margin adjustment

        Returns:
            Fair probability after margin removal
        """
        if decimal_odds is None or decimal_odds <= 1:
            return None

        # Implied probability
        implied_prob = 1 / decimal_odds

        # Remove bookmaker margin
        margin_mult = self.MARGIN_MULTIPLIERS.get(market, 0.90)
        fair_prob = implied_prob * margin_mult

        return np.clip(fair_prob, self.min_probability, 1 - self.min_probability)

    def blend_probabilities(
        self,
        p_stats: float,
        p_odds: float,
        weight: Optional[float] = None,
    ) -> Tuple[float, float, bool]:
        """
        Blend probabilities in logit space.

        Args:
            p_stats: Probability from statistical model
            p_odds: Probability from betting odds
            weight: Weight for stats (1-weight for odds). If None, uses Big Delta heuristic.

        Returns:
            Tuple of (blended_probability, weight_used, big_delta_triggered)
        """
        if p_odds is None:
            return p_stats, 1.0, False

        # Clamp probabilities
        p_stats = np.clip(p_stats, self.min_probability, 1 - self.min_probability)
        p_odds = np.clip(p_odds, self.min_probability, 1 - self.min_probability)

        # Big Delta heuristic
        delta = abs(p_odds - p_stats)
        big_delta = delta > self.BIG_DELTA_THRESHOLD

        if weight is None:
            if big_delta:
                # Market knows something - trust odds more
                weight = 1 - self.BIG_DELTA_ODDS_WEIGHT  # 20% stats, 80% odds
                logger.debug(f"Big delta detected: {delta:.3f}, trusting odds more")
            else:
                weight = self.default_weight

        # Logit blend
        l_stats = self.logit(p_stats)
        l_odds = self.logit(p_odds)
        l_blended = weight * l_stats + (1 - weight) * l_odds

        p_blended = self.inverse_logit(l_blended)

        return p_blended, weight, big_delta

    def adjust_for_minutes(
        self,
        p_goal: float,
        expected_minutes: float,
        is_from_odds: bool = True,
    ) -> float:
        """
        Adjust goalscorer probability for expected playing time.

        Prevents the "substitute trap" where bookmakers price in 90 mins
        but player might only get 20 mins.

        Args:
            p_goal: Raw probability of scoring
            expected_minutes: Expected minutes (0-90)
            is_from_odds: Whether this is from odds (needs full adjustment)

        Returns:
            Adjusted probability
        """
        if expected_minutes >= 75:
            # Full game expected - minimal adjustment
            return p_goal

        if expected_minutes < 10:
            # Unlikely to play - severe downgrade
            return p_goal * 0.1

        # Linear adjustment based on minutes
        # Bookmakers assume 90 mins, so scale accordingly
        minute_factor = expected_minutes / 90

        # Apply more aggressive scaling for odds (bookmaker assumes full 90)
        if is_from_odds:
            return p_goal * minute_factor
        else:
            # Stats-based already accounts for minutes somewhat
            return p_goal * (0.5 + 0.5 * minute_factor)

    def integrate_player_odds(
        self,
        player_id: int,
        team: str,
        position: str,
        p_goal_stats: float,
        p_assist_stats: float,
        p_clean_sheet_stats: float,
        expected_minutes: float,
        odds: Optional[OddsData],
    ) -> BlendedProbabilities:
        """
        Integrate all odds for a single player.

        Args:
            player_id: Player ID
            team: Team name
            position: Position (GK, DEF, MID, FWD)
            p_goal_stats: P(goal) from stats model
            p_assist_stats: P(assist) from stats model
            p_clean_sheet_stats: P(clean sheet) from team model
            expected_minutes: Expected minutes from minutes model
            odds: Betting odds data (can be None)

        Returns:
            BlendedProbabilities with all adjusted probabilities
        """
        # Defaults
        p_goal_odds = None
        p_goal_blended = p_goal_stats
        p_assist_blended = p_assist_stats
        p_clean_sheet_odds = None
        p_clean_sheet_blended = p_clean_sheet_stats
        weight_used = 1.0
        trust_odds = False

        if odds is not None:
            # Goal probability from anytime scorer odds
            if odds.anytime_scorer_odds:
                p_goal_odds = self.odds_to_probability(
                    odds.anytime_scorer_odds,
                    market='anytime_scorer'
                )

                # Adjust both for minutes
                p_goal_stats_adj = self.adjust_for_minutes(
                    p_goal_stats, expected_minutes, is_from_odds=False
                )
                p_goal_odds_adj = self.adjust_for_minutes(
                    p_goal_odds, expected_minutes, is_from_odds=True
                )

                # Blend
                p_goal_blended, weight_used, trust_odds = self.blend_probabilities(
                    p_goal_stats_adj, p_goal_odds_adj
                )
            else:
                p_goal_blended = self.adjust_for_minutes(
                    p_goal_stats, expected_minutes, is_from_odds=False
                )

            # Clean sheet from team odds (GK/DEF only benefit)
            if odds.team_clean_sheet_odds and position in ['GK', 'DEF']:
                p_clean_sheet_odds = self.odds_to_probability(
                    odds.team_clean_sheet_odds,
                    market='clean_sheet'
                )

                # Weight clean sheet towards odds (very accurate market)
                p_clean_sheet_blended, _, _ = self.blend_probabilities(
                    p_clean_sheet_stats, p_clean_sheet_odds, weight=0.40
                )
        else:
            # No odds - just adjust for minutes
            p_goal_blended = self.adjust_for_minutes(
                p_goal_stats, expected_minutes, is_from_odds=False
            )

        # Assists: No direct odds market, use goal correlation heuristic
        # Assist probability roughly scales with game involvement
        if expected_minutes < 60:
            p_assist_blended = p_assist_stats * (expected_minutes / 90)

        return BlendedProbabilities(
            player_id=player_id,
            p_goal_stats=p_goal_stats,
            p_goal_odds=p_goal_odds or 0.0,
            p_goal_blended=p_goal_blended,
            p_assist_stats=p_assist_stats,
            p_assist_blended=p_assist_blended,
            p_clean_sheet_stats=p_clean_sheet_stats,
            p_clean_sheet_odds=p_clean_sheet_odds or 0.0,
            p_clean_sheet_blended=p_clean_sheet_blended,
            weight_used=weight_used,
            trust_odds=trust_odds,
        )

    def batch_integrate(
        self,
        players_df: pd.DataFrame,
        odds_dict: Dict[int, OddsData],
    ) -> pd.DataFrame:
        """
        Integrate odds for all players in batch.

        Args:
            players_df: DataFrame with columns:
                - player_id, team, position
                - p_goal, p_assist, p_clean_sheet
                - expected_minutes
            odds_dict: Dict mapping player_id to OddsData

        Returns:
            DataFrame with blended probabilities added
        """
        results = []

        for _, row in players_df.iterrows():
            player_id = row['player_id']
            odds = odds_dict.get(player_id)

            blended = self.integrate_player_odds(
                player_id=player_id,
                team=row['team'],
                position=row['position'],
                p_goal_stats=row.get('p_goal', 0.1),
                p_assist_stats=row.get('p_assist', 0.05),
                p_clean_sheet_stats=row.get('p_clean_sheet', 0.3),
                expected_minutes=row.get('expected_minutes', 60),
                odds=odds,
            )

            results.append({
                'player_id': player_id,
                'p_goal_blended': blended.p_goal_blended,
                'p_assist_blended': blended.p_assist_blended,
                'p_clean_sheet_blended': blended.p_clean_sheet_blended,
                'odds_weight_used': blended.weight_used,
                'big_delta': blended.trust_odds,
            })

        results_df = pd.DataFrame(results)
        return players_df.merge(results_df, on='player_id', how='left')

    def validate_odds_quality(
        self,
        odds_dict: Dict[int, OddsData],
        min_coverage: float = 0.70,
    ) -> Tuple[bool, str]:
        """
        Validate odds data quality before integration.

        Args:
            odds_dict: Dict mapping player_id to OddsData
            min_coverage: Minimum fraction of players with odds

        Returns:
            Tuple of (is_valid, message)
        """
        if not odds_dict:
            return False, "No odds data provided"

        total = len(odds_dict)
        with_scorer_odds = sum(
            1 for o in odds_dict.values()
            if o.anytime_scorer_odds is not None
        )

        coverage = with_scorer_odds / total if total > 0 else 0

        if coverage < min_coverage:
            return False, f"Only {coverage:.1%} players have scorer odds (need {min_coverage:.1%})"

        # Check for suspicious odds (too good to be true)
        suspicious = [
            o for o in odds_dict.values()
            if o.anytime_scorer_odds and o.anytime_scorer_odds < 1.5
        ]

        if len(suspicious) > 5:
            return False, f"{len(suspicious)} players have suspiciously low scorer odds (<1.5)"

        return True, f"Odds quality OK: {coverage:.1%} coverage ({with_scorer_odds}/{total})"
