"""
Transfer Ranker

Ranks potential transfers by expected value over multiple gameweeks.
Accounts for fixture difficulty, price changes, and ownership.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import logging

from ..simulator.monte_carlo import SimulationOutput

logger = logging.getLogger(__name__)


@dataclass
class TransferOption:
    """A potential transfer option."""
    player_in_id: int
    player_in_name: str
    player_in_team: str
    player_in_position: str
    player_in_price: float
    player_out_id: int
    player_out_name: str
    player_out_price: float
    xpts_gain_gw: float  # Single gameweek gain
    xpts_gain_horizon: float  # Multi-gameweek gain (decayed)
    fixture_rating: float  # Average fixture difficulty over horizon
    ownership: float
    is_differential: bool
    predicted_price_change: float  # Expected price change
    overall_score: float  # Combined ranking score


@dataclass
class TransferPlan:
    """Complete transfer recommendation."""
    transfers: List[TransferOption]
    total_xpts_gain: float
    hits_required: int
    net_xpts_gain: float  # After -4 per hit
    budget_after: float
    reasoning: str


class TransferRanker:
    """
    Ranks transfers by expected value.

    Features:
    - Multi-gameweek horizon with decay
    - Fixture difficulty rating
    - Price change predictions
    - Ownership differential detection
    """

    # Fixture difficulty multipliers (inverse - higher is better)
    FDR_MULTIPLIERS = {
        1: 1.3,  # Very easy fixture
        2: 1.15,  # Easy
        3: 1.0,   # Medium
        4: 0.85,  # Hard
        5: 0.7,   # Very hard
    }

    def __init__(
        self,
        horizon: int = 4,
        decay_factor: float = 0.9,
        hit_cost: int = 4,
    ):
        """
        Initialize transfer ranker.

        Args:
            horizon: Number of gameweeks to consider
            decay_factor: Decay per gameweek (0.9 = 10% less important)
            hit_cost: Cost per additional transfer
        """
        self.horizon = horizon
        self.decay_factor = decay_factor
        self.hit_cost = hit_cost

    def rank_transfers(
        self,
        current_squad: List[int],
        players_df: pd.DataFrame,
        simulations_by_gw: Dict[int, Dict[int, SimulationOutput]],  # GW -> player_id -> sim
        fixtures_df: pd.DataFrame,  # player_id, gw, opponent, fdr
        ownership_df: Optional[pd.DataFrame] = None,  # player_id, ownership
        budget: float = 0.0,
        free_transfers: int = 1,
        max_transfers: int = 3,
    ) -> TransferPlan:
        """
        Rank and recommend transfers.

        Args:
            current_squad: Current 15-player squad
            players_df: All available players
            simulations_by_gw: Simulations for each gameweek
            fixtures_df: Fixture data with difficulty ratings
            ownership_df: Player ownership percentages
            budget: Available budget for transfers
            free_transfers: Free transfers available
            max_transfers: Maximum transfers to consider

        Returns:
            TransferPlan with ranked recommendations
        """
        current_set = set(current_squad)
        current_df = players_df[players_df['player_id'].isin(current_set)].copy()

        # Get current gameweek (first key in simulations)
        current_gw = min(simulations_by_gw.keys())

        # Calculate horizon xPts for all players
        players_horizon = self._calculate_horizon_xpts(
            players_df, simulations_by_gw, fixtures_df
        )

        all_options = []

        # For each current player, find best replacement
        for _, current_player in current_df.iterrows():
            pid_out = current_player['player_id']
            pos = current_player['position']
            price_out = current_player['price']

            # Get current player's horizon value
            current_horizon = players_horizon.get(pid_out, {}).get('horizon_xpts', 0)

            # Find affordable replacements at same position
            replacements = players_df[
                (players_df['position'] == pos) &
                (~players_df['player_id'].isin(current_set)) &
                (players_df['price'] <= price_out + budget)
            ]

            for _, replacement in replacements.iterrows():
                pid_in = replacement['player_id']

                # Get replacement's horizon value
                replacement_horizon = players_horizon.get(pid_in, {}).get('horizon_xpts', 0)

                # Calculate gains
                xpts_gain_horizon = replacement_horizon - current_horizon

                # Single GW gain
                current_gw_sims = simulations_by_gw.get(current_gw, {})
                xpts_current = current_gw_sims.get(pid_out, SimulationOutput(
                    player_id=0, name='', team='', position='', price=0,
                    expected_points=0, floor_10=0, ceiling_90=0, p_haul=0, p_blank=0,
                    p_start=0, p_60_plus=0, expected_goals=0, expected_assists=0,
                    expected_clean_sheet=0, expected_bonus=0, points_distribution=np.array([])
                )).expected_points
                xpts_replacement = current_gw_sims.get(pid_in, SimulationOutput(
                    player_id=0, name='', team='', position='', price=0,
                    expected_points=0, floor_10=0, ceiling_90=0, p_haul=0, p_blank=0,
                    p_start=0, p_60_plus=0, expected_goals=0, expected_assists=0,
                    expected_clean_sheet=0, expected_bonus=0, points_distribution=np.array([])
                )).expected_points

                xpts_gain_gw = xpts_replacement - xpts_current

                # Skip if not a meaningful gain
                if xpts_gain_horizon < 0.5:
                    continue

                # Get fixture rating
                fixture_rating = players_horizon.get(pid_in, {}).get('avg_fdr', 3.0)

                # Get ownership
                ownership = 0.0
                if ownership_df is not None:
                    own_row = ownership_df[ownership_df['player_id'] == pid_in]
                    if not own_row.empty:
                        ownership = own_row.iloc[0].get('ownership', 0)

                is_differential = ownership < 10.0

                # Predicted price change (placeholder - would come from external model)
                predicted_price_change = 0.0

                # Overall score = horizon xPts gain + fixture bonus + differential bonus
                overall_score = (
                    xpts_gain_horizon +
                    (5 - fixture_rating) * 0.2 +  # Fixture bonus
                    (0.5 if is_differential else 0) +  # Differential bonus
                    predicted_price_change * 2  # Price change bonus
                )

                option = TransferOption(
                    player_in_id=pid_in,
                    player_in_name=replacement['name'],
                    player_in_team=replacement['team'],
                    player_in_position=pos,
                    player_in_price=replacement['price'],
                    player_out_id=pid_out,
                    player_out_name=current_player['name'],
                    player_out_price=price_out,
                    xpts_gain_gw=xpts_gain_gw,
                    xpts_gain_horizon=xpts_gain_horizon,
                    fixture_rating=fixture_rating,
                    ownership=ownership,
                    is_differential=is_differential,
                    predicted_price_change=predicted_price_change,
                    overall_score=overall_score,
                )

                all_options.append(option)

        # Sort by overall score
        all_options.sort(key=lambda x: x.overall_score, reverse=True)

        # Select top transfers (avoiding duplicates)
        selected = []
        used_out = set()
        used_in = set()

        for option in all_options:
            if len(selected) >= max_transfers:
                break

            # Skip if already using this player in/out
            if option.player_out_id in used_out or option.player_in_id in used_in:
                continue

            selected.append(option)
            used_out.add(option.player_out_id)
            used_in.add(option.player_in_id)

        # Calculate totals
        total_xpts_gain = sum(t.xpts_gain_horizon for t in selected)
        hits_required = max(0, len(selected) - free_transfers)
        net_xpts_gain = total_xpts_gain - (hits_required * self.hit_cost)

        budget_used = sum(t.player_in_price - t.player_out_price for t in selected)
        budget_after = budget - budget_used

        # Generate reasoning
        reasoning = self._generate_reasoning(selected, hits_required, net_xpts_gain)

        return TransferPlan(
            transfers=selected,
            total_xpts_gain=total_xpts_gain,
            hits_required=hits_required,
            net_xpts_gain=net_xpts_gain,
            budget_after=budget_after,
            reasoning=reasoning,
        )

    def _calculate_horizon_xpts(
        self,
        players_df: pd.DataFrame,
        simulations_by_gw: Dict[int, Dict[int, SimulationOutput]],
        fixtures_df: pd.DataFrame,
    ) -> Dict[int, Dict[str, float]]:
        """
        Calculate decayed horizon xPts for each player.

        Returns:
            Dict mapping player_id to {horizon_xpts, avg_fdr}
        """
        results = {}

        for _, player in players_df.iterrows():
            pid = player['player_id']
            total_xpts = 0.0
            total_fdr = 0.0
            gw_count = 0

            gws = sorted(simulations_by_gw.keys())

            for i, gw in enumerate(gws[:self.horizon]):
                gw_sims = simulations_by_gw.get(gw, {})

                if pid in gw_sims:
                    # Apply decay
                    decay = self.decay_factor ** i
                    xpts = gw_sims[pid].expected_points

                    # Get fixture difficulty
                    fdr = 3.0  # Default medium
                    player_fixtures = fixtures_df[
                        (fixtures_df['player_id'] == pid) &
                        (fixtures_df['gw'] == gw)
                    ]
                    if not player_fixtures.empty:
                        fdr = player_fixtures.iloc[0].get('fdr', 3.0)

                    # Apply FDR adjustment
                    fdr_mult = self.FDR_MULTIPLIERS.get(int(fdr), 1.0)

                    total_xpts += xpts * decay * fdr_mult
                    total_fdr += fdr
                    gw_count += 1

            if gw_count > 0:
                results[pid] = {
                    'horizon_xpts': total_xpts,
                    'avg_fdr': total_fdr / gw_count,
                }

        return results

    def _generate_reasoning(
        self,
        transfers: List[TransferOption],
        hits: int,
        net_gain: float,
    ) -> str:
        """Generate human-readable reasoning."""
        if not transfers:
            return "No worthwhile transfers found"

        reasons = []

        # Top transfer reasoning
        top = transfers[0]
        reasons.append(
            f"Top pick: {top.player_in_name} ({top.player_in_team}) "
            f"for {top.player_out_name} - {top.xpts_gain_horizon:.1f} xPts over {self.horizon} GWs"
        )

        # Fixture mention
        if top.fixture_rating <= 2.5:
            reasons.append("Great fixtures ahead")
        elif top.fixture_rating >= 4:
            reasons.append("Warning: tough fixtures")

        # Differential flag
        diffs = [t for t in transfers if t.is_differential]
        if diffs:
            reasons.append(f"{len(diffs)} differential pick(s)")

        # Hit assessment
        if hits > 0:
            if net_gain > 4:
                reasons.append(f"Worth the {hits * 4}pt hit ({net_gain:.1f} net gain)")
            else:
                reasons.append(f"Marginal with -{hits * 4}pt hit")

        return " | ".join(reasons)

    def to_dataframe(self, plan: TransferPlan) -> pd.DataFrame:
        """Convert transfer plan to DataFrame."""
        rows = []

        for i, t in enumerate(plan.transfers):
            rows.append({
                'rank': i + 1,
                'in': t.player_in_name,
                'in_team': t.player_in_team,
                'in_price': t.player_in_price,
                'out': t.player_out_name,
                'out_price': t.player_out_price,
                'xPts_gain_gw': t.xpts_gain_gw,
                'xPts_gain_horizon': t.xpts_gain_horizon,
                'fixture_rating': t.fixture_rating,
                'ownership': t.ownership,
                'differential': t.is_differential,
                'score': t.overall_score,
            })

        return pd.DataFrame(rows)
