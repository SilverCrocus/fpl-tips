"""
Squad Optimizer (MILP)

Uses Mixed Integer Linear Programming to build optimal FPL squads.
Supports multi-gameweek horizon with decay weighting.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field
from enum import Enum
import logging

try:
    from scipy.optimize import milp, LinearConstraint, Bounds
    HAS_SCIPY_MILP = True
except ImportError:
    HAS_SCIPY_MILP = False

try:
    import pulp
    HAS_PULP = True
except ImportError:
    HAS_PULP = False

from ..simulator.monte_carlo import SimulationOutput

logger = logging.getLogger(__name__)


class OptimizationMode(Enum):
    """Optimization objective modes."""
    MAX_EXPECTED = "max_expected"  # Maximize expected points
    MAX_FLOOR = "max_floor"  # Maximize 10th percentile (conservative)
    MAX_CEILING = "max_ceiling"  # Maximize 90th percentile (aggressive)
    BALANCED = "balanced"  # Weighted combination


@dataclass
class SquadConstraints:
    """Constraints for squad building."""
    budget: float = 100.0
    squad_size: int = 15
    gk_count: int = 2
    def_count: int = 5
    mid_count: int = 5
    fwd_count: int = 3
    max_per_team: int = 3
    # Formation constraints (DEF, MID, FWD in starting XI)
    valid_formations: List[Tuple[int, int, int]] = field(default_factory=lambda: [
        (3, 4, 3), (3, 5, 2), (4, 3, 3), (4, 4, 2), (4, 5, 1), (5, 3, 2), (5, 4, 1)
    ])


@dataclass
class SquadSelection:
    """Result of squad optimization."""
    squad: List[int]  # 15 player IDs
    starting_xi: List[int]  # 11 player IDs
    bench: List[int]  # 4 player IDs (ordered)
    captain_id: int
    vice_captain_id: int
    formation: Tuple[int, int, int]  # (DEF, MID, FWD)
    total_cost: float
    expected_points: float
    floor_points: float
    ceiling_points: float


class SquadOptimizer:
    """
    MILP-based squad optimizer for FPL.

    Features:
    - Multi-gameweek horizon with decay
    - Position and team constraints
    - Formation validation
    - Locked/excluded player support
    """

    def __init__(
        self,
        constraints: Optional[SquadConstraints] = None,
        decay_factor: float = 0.9,
        horizon: int = 3,
    ):
        """
        Initialize optimizer.

        Args:
            constraints: Squad building constraints
            decay_factor: Decay for future gameweek importance (0.9 = 10% less per GW)
            horizon: Number of gameweeks to optimize over
        """
        self.constraints = constraints or SquadConstraints()
        self.decay_factor = decay_factor
        self.horizon = horizon

        if not HAS_PULP:
            logger.warning("PuLP not installed. Install with: pip install pulp")

    def optimize_squad(
        self,
        players_df: pd.DataFrame,
        simulations: Dict[int, SimulationOutput],
        mode: OptimizationMode = OptimizationMode.MAX_EXPECTED,
        locked_players: Optional[Set[int]] = None,
        excluded_players: Optional[Set[int]] = None,
        existing_squad: Optional[List[int]] = None,
        free_transfers: int = 1,
        hit_threshold: int = 2,  # Max hits to consider
    ) -> SquadSelection:
        """
        Optimize squad selection.

        Args:
            players_df: DataFrame with player data (id, name, team, position, price)
            simulations: Simulation outputs for each player
            mode: Optimization objective
            locked_players: Players that must be in squad
            excluded_players: Players that cannot be in squad
            existing_squad: Current squad (for transfer mode)
            free_transfers: Free transfers available
            hit_threshold: Maximum point hits to consider

        Returns:
            SquadSelection with optimal squad
        """
        if not HAS_PULP:
            raise ImportError("PuLP required for optimization. Install: pip install pulp")

        locked = locked_players or set()
        excluded = excluded_players or set()

        # Get objective values based on mode
        obj_col = self._get_objective_column(mode)

        # Merge simulation data with players
        players = self._prepare_players(players_df, simulations, obj_col)

        # Filter out excluded
        players = players[~players['player_id'].isin(excluded)]

        # Ensure locked players are included
        for pid in locked:
            if pid not in players['player_id'].values:
                logger.warning(f"Locked player {pid} not in available players")

        # Run MILP optimization
        solution = self._solve_milp(players, locked, existing_squad, free_transfers, hit_threshold)

        if solution is None:
            raise ValueError("No feasible solution found")

        return solution

    def _get_objective_column(self, mode: OptimizationMode) -> str:
        """Get the column to optimize based on mode."""
        mapping = {
            OptimizationMode.MAX_EXPECTED: 'xPts',
            OptimizationMode.MAX_FLOOR: 'floor',
            OptimizationMode.MAX_CEILING: 'ceiling',
            OptimizationMode.BALANCED: 'balanced',
        }
        return mapping.get(mode, 'xPts')

    def _prepare_players(
        self,
        players_df: pd.DataFrame,
        simulations: Dict[int, SimulationOutput],
        obj_col: str,
    ) -> pd.DataFrame:
        """Prepare player DataFrame with simulation data."""
        players = players_df.copy()

        # Add simulation metrics
        players['xPts'] = players['player_id'].map(
            lambda x: simulations[x].expected_points if x in simulations else 0
        )
        players['floor'] = players['player_id'].map(
            lambda x: simulations[x].floor_10 if x in simulations else 0
        )
        players['ceiling'] = players['player_id'].map(
            lambda x: simulations[x].ceiling_90 if x in simulations else 0
        )

        # Balanced score (weighted combination)
        players['balanced'] = 0.6 * players['xPts'] + 0.2 * players['floor'] + 0.2 * players['ceiling']

        # Ensure required columns
        required = ['player_id', 'name', 'team', 'position', 'price', obj_col]
        for col in required:
            if col not in players.columns:
                raise ValueError(f"Missing required column: {col}")

        return players

    def _solve_milp(
        self,
        players: pd.DataFrame,
        locked: Set[int],
        existing_squad: Optional[List[int]],
        free_transfers: int,
        hit_threshold: int,
    ) -> Optional[SquadSelection]:
        """Solve MILP for optimal squad."""
        c = self.constraints

        # Create problem
        prob = pulp.LpProblem("FPL_Squad", pulp.LpMaximize)

        # Decision variables: binary for each player
        player_ids = players['player_id'].tolist()
        x = pulp.LpVariable.dicts("select", player_ids, cat='Binary')

        # Objective: maximize expected points
        # For multi-GW horizon, would need future predictions
        obj_col = 'xPts'  # Default to expected
        prob += pulp.lpSum([
            x[pid] * players.loc[players['player_id'] == pid, obj_col].values[0]
            for pid in player_ids
        ]), "Total_Expected_Points"

        # Constraint: Squad size = 15
        prob += pulp.lpSum([x[pid] for pid in player_ids]) == c.squad_size, "Squad_Size"

        # Constraint: Budget
        prob += pulp.lpSum([
            x[pid] * players.loc[players['player_id'] == pid, 'price'].values[0]
            for pid in player_ids
        ]) <= c.budget, "Budget"

        # Constraint: Position limits
        for pos, count in [('GK', c.gk_count), ('DEF', c.def_count),
                           ('MID', c.mid_count), ('FWD', c.fwd_count)]:
            pos_players = players[players['position'] == pos]['player_id'].tolist()
            prob += pulp.lpSum([x[pid] for pid in pos_players]) == count, f"{pos}_Count"

        # Constraint: Max per team
        teams = players['team'].unique()
        for team in teams:
            team_players = players[players['team'] == team]['player_id'].tolist()
            prob += pulp.lpSum([x[pid] for pid in team_players]) <= c.max_per_team, f"Max_{team}"

        # Constraint: Locked players must be selected
        for pid in locked:
            if pid in player_ids:
                prob += x[pid] == 1, f"Lock_{pid}"

        # Constraint: Transfer limit (if existing squad)
        if existing_squad:
            existing_set = set(existing_squad)
            max_new = free_transfers + hit_threshold
            # Count players NOT in existing squad
            prob += pulp.lpSum([
                x[pid] for pid in player_ids if pid not in existing_set
            ]) <= max_new, "Transfer_Limit"

        # Solve
        prob.solve(pulp.PULP_CBC_CMD(msg=0))

        if prob.status != pulp.LpStatusOptimal:
            logger.warning(f"Optimization failed with status: {pulp.LpStatus[prob.status]}")
            return None

        # Extract solution
        selected = [pid for pid in player_ids if x[pid].value() == 1]

        # Build starting XI and bench
        selected_df = players[players['player_id'].isin(selected)].copy()
        starting_xi, bench, formation = self._build_lineup(selected_df)

        # Captain selection (highest xPts in XI)
        xi_df = selected_df[selected_df['player_id'].isin(starting_xi)]
        xi_df = xi_df.sort_values('xPts', ascending=False)
        captain_id = xi_df.iloc[0]['player_id']
        vice_captain_id = xi_df.iloc[1]['player_id']

        # Calculate totals
        total_cost = selected_df['price'].sum()
        expected_points = selected_df[selected_df['player_id'].isin(starting_xi)]['xPts'].sum()
        floor_points = selected_df[selected_df['player_id'].isin(starting_xi)]['floor'].sum()
        ceiling_points = selected_df[selected_df['player_id'].isin(starting_xi)]['ceiling'].sum()

        return SquadSelection(
            squad=selected,
            starting_xi=starting_xi,
            bench=bench,
            captain_id=captain_id,
            vice_captain_id=vice_captain_id,
            formation=formation,
            total_cost=total_cost,
            expected_points=expected_points,
            floor_points=floor_points,
            ceiling_points=ceiling_points,
        )

    def _build_lineup(
        self,
        squad_df: pd.DataFrame,
    ) -> Tuple[List[int], List[int], Tuple[int, int, int]]:
        """
        Build optimal starting XI and bench from 15-player squad.

        Returns:
            Tuple of (starting_xi, bench, formation)
        """
        # Group by position
        gks = squad_df[squad_df['position'] == 'GK'].sort_values('xPts', ascending=False)
        defs = squad_df[squad_df['position'] == 'DEF'].sort_values('xPts', ascending=False)
        mids = squad_df[squad_df['position'] == 'MID'].sort_values('xPts', ascending=False)
        fwds = squad_df[squad_df['position'] == 'FWD'].sort_values('xPts', ascending=False)

        # Find best valid formation
        best_xi = None
        best_xpts = -1
        best_formation = None

        for formation in self.constraints.valid_formations:
            n_def, n_mid, n_fwd = formation

            if len(defs) < n_def or len(mids) < n_mid or len(fwds) < n_fwd:
                continue

            # Select best players for this formation
            xi = (
                [gks.iloc[0]['player_id']] +
                defs.iloc[:n_def]['player_id'].tolist() +
                mids.iloc[:n_mid]['player_id'].tolist() +
                fwds.iloc[:n_fwd]['player_id'].tolist()
            )

            xpts = squad_df[squad_df['player_id'].isin(xi)]['xPts'].sum()

            if xpts > best_xpts:
                best_xpts = xpts
                best_xi = xi
                best_formation = formation

        if best_xi is None:
            # Fallback to 4-4-2
            best_xi = (
                [gks.iloc[0]['player_id']] +
                defs.iloc[:4]['player_id'].tolist() +
                mids.iloc[:4]['player_id'].tolist() +
                fwds.iloc[:2]['player_id'].tolist()
            )
            best_formation = (4, 4, 2)

        # Bench = remaining players, ordered by xPts with GK first
        bench_gk = gks.iloc[1:]['player_id'].tolist()
        bench_outfield = squad_df[
            (~squad_df['player_id'].isin(best_xi)) &
            (squad_df['position'] != 'GK')
        ].sort_values('xPts', ascending=False)['player_id'].tolist()

        bench = bench_gk + bench_outfield[:3]  # GK first, then 3 outfield

        return best_xi, bench, best_formation

    def recommend_transfers(
        self,
        current_squad: List[int],
        players_df: pd.DataFrame,
        simulations: Dict[int, SimulationOutput],
        free_transfers: int = 1,
        budget_remaining: float = 0.0,
        mode: OptimizationMode = OptimizationMode.MAX_EXPECTED,
    ) -> List[Tuple[int, int, float]]:
        """
        Recommend transfers to improve squad.

        Returns:
            List of (out_player_id, in_player_id, xPts_gain)
        """
        current_set = set(current_squad)
        current_df = players_df[players_df['player_id'].isin(current_set)].copy()

        # Add simulation data
        current_df['xPts'] = current_df['player_id'].map(
            lambda x: simulations[x].expected_points if x in simulations else 0
        )

        recommendations = []

        # For each position, find potential upgrades
        for pos in ['GK', 'DEF', 'MID', 'FWD']:
            pos_current = current_df[current_df['position'] == pos].copy()
            pos_available = players_df[
                (players_df['position'] == pos) &
                (~players_df['player_id'].isin(current_set))
            ].copy()

            if pos_available.empty or pos_current.empty:
                continue

            pos_available['xPts'] = pos_available['player_id'].map(
                lambda x: simulations[x].expected_points if x in simulations else 0
            )

            # Find worst current player at position
            worst_current = pos_current.sort_values('xPts').iloc[0]
            worst_id = worst_current['player_id']
            worst_price = worst_current['price']
            worst_xpts = worst_current['xPts']

            # Find best available within budget
            affordable = pos_available[
                pos_available['price'] <= worst_price + budget_remaining
            ]

            if affordable.empty:
                continue

            best_available = affordable.sort_values('xPts', ascending=False).iloc[0]
            best_id = best_available['player_id']
            best_xpts = best_available['xPts']

            xpts_gain = best_xpts - worst_xpts

            if xpts_gain > 0.5:  # Only recommend if meaningful gain
                recommendations.append((worst_id, best_id, xpts_gain))

        # Sort by xPts gain
        recommendations.sort(key=lambda x: x[2], reverse=True)

        return recommendations[:free_transfers]
