"""
Captain Selector

Uses Monte Carlo simulations to select optimal captain and vice-captain.
Primary metric: Expected points (not win rate).
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import logging

from ..simulator.monte_carlo import SimulationOutput

logger = logging.getLogger(__name__)


@dataclass
class CaptainRecommendation:
    """Captain selection recommendation."""
    captain_id: int
    captain_name: str
    captain_team: str
    captain_xpts: float
    captain_floor: float
    captain_ceiling: float
    vice_captain_id: int
    vice_captain_name: str
    vice_captain_team: str
    vice_captain_xpts: float
    differential_captain_id: Optional[int] = None
    differential_captain_name: Optional[str] = None
    differential_captain_xpts: Optional[float] = None
    reasoning: str = ""


class CaptainSelector:
    """
    Selects optimal captain and vice-captain from squad.

    Modes:
    - EXPECTED: Maximize expected points (default, safest)
    - FLOOR: Maximize 10th percentile (ultra-conservative)
    - UPSIDE: Maximize ceiling/90th percentile (differential)
    - WIN_RATE: % of simulations as top scorer (late-season chasing)
    """

    def __init__(self, mode: str = "expected"):
        """
        Initialize captain selector.

        Args:
            mode: Selection mode - "expected", "floor", "upside", or "win_rate"
        """
        self.mode = mode.lower()
        if self.mode not in ["expected", "floor", "upside", "win_rate"]:
            raise ValueError(f"Invalid mode: {mode}")

    def select(
        self,
        starting_xi: List[int],
        simulations: Dict[int, SimulationOutput],
        ownership_data: Optional[Dict[int, float]] = None,
    ) -> CaptainRecommendation:
        """
        Select captain and vice-captain from starting XI.

        Args:
            starting_xi: List of player IDs in starting lineup
            simulations: Dict mapping player_id to SimulationOutput
            ownership_data: Optional dict mapping player_id to ownership %

        Returns:
            CaptainRecommendation with captain, VC, and optional differential
        """
        if len(starting_xi) < 2:
            raise ValueError("Need at least 2 players in starting XI")

        # Filter to players in XI with simulation data
        candidates = [
            (pid, simulations[pid])
            for pid in starting_xi
            if pid in simulations
        ]

        if len(candidates) < 2:
            raise ValueError("Need at least 2 players with simulation data")

        # Score each candidate based on mode
        scored = []
        for pid, sim in candidates:
            if self.mode == "expected":
                score = sim.expected_points
            elif self.mode == "floor":
                score = sim.floor_10
            elif self.mode == "upside":
                score = sim.ceiling_90
            elif self.mode == "win_rate":
                score = self._calculate_win_rate(pid, candidates)
            else:
                score = sim.expected_points

            scored.append((pid, sim, score))

        # Sort by score descending
        scored.sort(key=lambda x: x[2], reverse=True)

        captain_id, captain_sim, captain_score = scored[0]
        vice_id, vice_sim, vice_score = scored[1]

        # Find differential captain (high upside, lower ownership)
        diff_captain = None
        diff_name = None
        diff_xpts = None

        if ownership_data:
            # Look for high ceiling, low ownership (<15%)
            diff_candidates = [
                (pid, sim)
                for pid, sim, _ in scored
                if pid in ownership_data and ownership_data[pid] < 15.0
            ]

            if diff_candidates:
                # Sort by ceiling
                diff_candidates.sort(key=lambda x: x[1].ceiling_90, reverse=True)
                diff_pid, diff_sim = diff_candidates[0]
                if diff_sim.ceiling_90 >= captain_sim.expected_points:
                    diff_captain = diff_pid
                    diff_name = diff_sim.name
                    diff_xpts = diff_sim.expected_points

        # Generate reasoning
        reasoning = self._generate_reasoning(
            captain_sim, vice_sim, scored, ownership_data
        )

        return CaptainRecommendation(
            captain_id=captain_id,
            captain_name=captain_sim.name,
            captain_team=captain_sim.team,
            captain_xpts=captain_sim.expected_points,
            captain_floor=captain_sim.floor_10,
            captain_ceiling=captain_sim.ceiling_90,
            vice_captain_id=vice_id,
            vice_captain_name=vice_sim.name,
            vice_captain_team=vice_sim.team,
            vice_captain_xpts=vice_sim.expected_points,
            differential_captain_id=diff_captain,
            differential_captain_name=diff_name,
            differential_captain_xpts=diff_xpts,
            reasoning=reasoning,
        )

    def _calculate_win_rate(
        self,
        player_id: int,
        candidates: List[Tuple[int, SimulationOutput]],
    ) -> float:
        """
        Calculate % of simulations where player is top scorer.

        This is expensive as it requires comparing full distributions.
        """
        target_dist = None
        other_dists = []

        for pid, sim in candidates:
            if pid == player_id:
                target_dist = sim.points_distribution
            else:
                other_dists.append(sim.points_distribution)

        if target_dist is None or not other_dists:
            return 0.0

        # Stack all other distributions
        others = np.stack(other_dists, axis=0)  # (n_players-1, n_sims)

        # For each simulation, check if target beats all others
        max_others = np.max(others, axis=0)  # (n_sims,)
        wins = target_dist > max_others

        return float(np.mean(wins))

    def _generate_reasoning(
        self,
        captain: SimulationOutput,
        vice: SimulationOutput,
        scored: List[Tuple[int, SimulationOutput, float]],
        ownership: Optional[Dict[int, float]],
    ) -> str:
        """Generate human-readable reasoning for selection."""
        reasons = []

        # Expected points gap
        gap = captain.expected_points - vice.expected_points
        if gap > 1.0:
            reasons.append(f"Clear favorite: {gap:.1f} xPts gap over VC")
        elif gap < 0.3:
            reasons.append("Marginal: Consider floor/ceiling tiebreaker")

        # Floor comparison
        if captain.floor_10 >= vice.floor_10:
            reasons.append(f"Higher floor ({captain.floor_10:.1f} vs {vice.floor_10:.1f})")
        else:
            reasons.append(f"Lower floor than VC ({captain.floor_10:.1f} vs {vice.floor_10:.1f}) - risky")

        # Ceiling for haul potential
        if captain.ceiling_90 >= 12:
            reasons.append(f"Haul potential: ceiling {captain.ceiling_90:.1f}")

        # P(haul) comparison
        if captain.p_haul >= 0.20:
            reasons.append(f"Strong haul chance: {captain.p_haul:.1%}")

        # Ownership EO analysis
        if ownership and captain.player_id in ownership:
            eo = ownership[captain.player_id]
            if eo > 50:
                reasons.append(f"High EO ({eo:.1f}%) - template pick")
            elif eo < 10:
                reasons.append(f"Low EO ({eo:.1f}%) - differential")

        return " | ".join(reasons)

    def get_ranking_df(
        self,
        starting_xi: List[int],
        simulations: Dict[int, SimulationOutput],
    ) -> pd.DataFrame:
        """Get full captain ranking as DataFrame."""
        rows = []

        for pid in starting_xi:
            if pid not in simulations:
                continue
            sim = simulations[pid]

            rows.append({
                'player_id': pid,
                'name': sim.name,
                'team': sim.team,
                'position': sim.position,
                'xPts': sim.expected_points,
                'floor': sim.floor_10,
                'ceiling': sim.ceiling_90,
                'p_haul': sim.p_haul,
                'p_blank': sim.p_blank,
                '2x_xPts': sim.expected_points * 2,  # Captain points
            })

        df = pd.DataFrame(rows)
        return df.sort_values('xPts', ascending=False).reset_index(drop=True)
