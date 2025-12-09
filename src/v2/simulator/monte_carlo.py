"""
Monte Carlo Simulator Engine

Vectorized simulation of FPL points across 50,000 iterations.
Correlates events at match level for consistency.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import logging

from ..models.dixon_coles import DixonColesModel, MatchPrediction

logger = logging.getLogger(__name__)


# FPL Points Constants
FPL_POINTS = {
    'appearance': 1,  # 1 point for appearance
    'appearance_60': 1,  # Extra 1 point for 60+ mins (total 2)
    'goal': {
        'GK': 6,
        'DEF': 6,
        'MID': 5,
        'FWD': 4,
    },
    'assist': 3,
    'clean_sheet': {
        'GK': 4,
        'DEF': 4,
        'MID': 1,
        'FWD': 0,
    },
    'saves_3': 1,  # Per 3 saves
    'penalty_save': 5,
    'penalty_miss': -2,
    'goals_conceded_2': -1,  # Per 2 goals conceded (GK/DEF only)
    'yellow_card': -1,
    'red_card': -3,
    'own_goal': -2,
    'bonus_3': 3,
    'bonus_2': 2,
    'bonus_1': 1,
}

# BPS Event Points (for bonus calculation)
BPS_EVENTS = {
    'goal': {
        'GK': 12,
        'DEF': 12,
        'MID': 18,
        'FWD': 24,
    },
    'assist': 9,
    'clean_sheet': {
        'GK': 12,
        'DEF': 12,
        'MID': 0,
        'FWD': 0,
    },
    'save': 2,
    'penalty_save': 15,
    'penalty_miss': -6,
    'goals_conceded': {
        'GK': -4,
        'DEF': -4,
        'MID': 0,
        'FWD': 0,
    },
    'yellow_card': -3,
    'red_card': -9,
    'own_goal': -6,
    'shot_on_target': 2,
    'key_pass': 1,
}


@dataclass
class PlayerContext:
    """Player data needed for simulation."""
    player_id: int
    name: str
    team: str
    position: str
    price: float
    goal_share: float = 0.0
    assist_share: float = 0.0
    minutes_probs: np.ndarray = field(default_factory=lambda: np.array([0.1, 0.1, 0.2, 0.6]))
    penalty_order: int = 0  # 1 = first choice, 0 = not on penalties
    set_piece_taker: bool = False
    avg_bps_baseline: float = 15.0  # Average BPS from passes, tackles etc
    save_rate: float = 0.70  # GK only


@dataclass
class FixtureContext:
    """Fixture data for simulation."""
    fixture_id: int
    home_team: str
    away_team: str
    prediction: MatchPrediction
    home_xg: float
    away_xg: float
    home_sot: float  # Expected shots on target
    away_sot: float


@dataclass
class SimulationOutput:
    """Output from Monte Carlo simulation for a player."""
    player_id: int
    name: str
    team: str
    position: str
    price: float
    expected_points: float
    floor_10: float  # 10th percentile
    ceiling_90: float  # 90th percentile
    p_haul: float  # P(points >= 10)
    p_blank: float  # P(points <= 2)
    p_start: float  # P(minutes > 0)
    p_60_plus: float  # P(minutes >= 60)
    expected_goals: float
    expected_assists: float
    expected_clean_sheet: float  # GK/DEF only
    expected_bonus: float
    points_distribution: np.ndarray  # Full distribution


class MonteCarloSimulator:
    """
    Vectorized Monte Carlo simulator for FPL points.

    Simulates correlated events at match level:
    1. Sample match scores from Dixon-Coles
    2. Distribute goals to players (multinomial)
    3. Distribute assists (mask scorers)
    4. Sample minutes, cards, saves
    5. Calculate BPS and award bonus
    6. Sum FPL points
    """

    def __init__(
        self,
        n_simulations: int = 50000,
        seed: Optional[int] = None,
    ):
        """
        Initialize simulator.

        Args:
            n_simulations: Number of Monte Carlo iterations
            seed: Random seed for reproducibility
        """
        self.n_simulations = n_simulations
        self.rng = np.random.default_rng(seed)

        # Cache for computed distributions
        self._goal_samples = None
        self._assist_samples = None

    def simulate_gameweek(
        self,
        players: List[PlayerContext],
        fixtures: List[FixtureContext],
        no_assist_rate: float = 0.15,
    ) -> Dict[int, SimulationOutput]:
        """
        Run full Monte Carlo simulation for a gameweek.

        Args:
            players: List of player contexts with shares and probs
            fixtures: List of fixture contexts with Dixon-Coles predictions
            no_assist_rate: Probability that a goal has no assist (~15%)

        Returns:
            Dict mapping player_id to SimulationOutput
        """
        n = self.n_simulations
        logger.info(f"Running {n:,} simulations for {len(players)} players, {len(fixtures)} fixtures")

        # Build lookup structures
        team_to_players = self._build_team_player_map(players)
        player_idx = {p.player_id: i for i, p in enumerate(players)}
        n_players = len(players)

        # Initialize result arrays (n_players x n_simulations)
        goals = np.zeros((n_players, n), dtype=np.int8)
        assists = np.zeros((n_players, n), dtype=np.int8)
        minutes = np.zeros((n_players, n), dtype=np.int8)
        yellow_cards = np.zeros((n_players, n), dtype=np.int8)
        red_cards = np.zeros((n_players, n), dtype=np.int8)
        own_goals = np.zeros((n_players, n), dtype=np.int8)
        saves = np.zeros((n_players, n), dtype=np.int8)
        clean_sheets = np.zeros((n_players, n), dtype=np.int8)
        goals_conceded = np.zeros((n_players, n), dtype=np.int8)
        bps = np.zeros((n_players, n), dtype=np.float32)
        bonus = np.zeros((n_players, n), dtype=np.int8)

        # Step 1: Sample minutes for all players
        logger.debug("Sampling minutes...")
        minutes = self._sample_minutes_vectorized(players, n)

        # Step 2: Sample match scores and distribute events
        logger.debug("Sampling match scores and distributing events...")
        for fixture in fixtures:
            # Sample match scores from Dixon-Coles
            home_goals_sampled, away_goals_sampled = fixture.prediction.prob_matrix.shape[0], fixture.prediction.prob_matrix.shape[1]

            # Vectorized sampling from probability matrix
            probs = fixture.prediction.prob_matrix.flatten()
            indices = self.rng.choice(len(probs), size=n, p=probs)
            max_goals = fixture.prediction.prob_matrix.shape[0]
            home_goals_sim = indices // max_goals
            away_goals_sim = indices % max_goals

            # Get team players
            home_players_list = team_to_players.get(fixture.home_team, [])
            away_players_list = team_to_players.get(fixture.away_team, [])

            # Sample shots on target (Poisson)
            home_sot_sim = self.rng.poisson(fixture.home_sot, size=n)
            away_sot_sim = self.rng.poisson(fixture.away_sot, size=n)

            # Distribute home goals to players
            if home_players_list and np.any(home_goals_sim > 0):
                home_goal_shares = np.array([p.goal_share for p in home_players_list])
                home_goal_shares = home_goal_shares / (home_goal_shares.sum() + 1e-10)

                for sim_idx in range(n):
                    n_goals = home_goals_sim[sim_idx]
                    if n_goals > 0:
                        # Multinomial sampling of goal scorers
                        scorers = self.rng.choice(
                            len(home_players_list),
                            size=n_goals,
                            p=home_goal_shares,
                        )
                        for scorer_local_idx in scorers:
                            p = home_players_list[scorer_local_idx]
                            idx = player_idx[p.player_id]
                            goals[idx, sim_idx] += 1

                        # Distribute assists (mask scorers)
                        if n_goals > 0:
                            home_assist_shares = np.array([p.assist_share for p in home_players_list])
                            for goal_idx, scorer_local_idx in enumerate(scorers):
                                if self.rng.random() > no_assist_rate:
                                    # Mask scorer for assist sampling
                                    assist_probs = home_assist_shares.copy()
                                    assist_probs[scorer_local_idx] = 0
                                    if assist_probs.sum() > 0:
                                        assist_probs /= assist_probs.sum()
                                        assister_local_idx = self.rng.choice(
                                            len(home_players_list),
                                            p=assist_probs,
                                        )
                                        p = home_players_list[assister_local_idx]
                                        idx = player_idx[p.player_id]
                                        assists[idx, sim_idx] += 1

            # Distribute away goals to players (same logic)
            if away_players_list and np.any(away_goals_sim > 0):
                away_goal_shares = np.array([p.goal_share for p in away_players_list])
                away_goal_shares = away_goal_shares / (away_goal_shares.sum() + 1e-10)

                for sim_idx in range(n):
                    n_goals = away_goals_sim[sim_idx]
                    if n_goals > 0:
                        scorers = self.rng.choice(
                            len(away_players_list),
                            size=n_goals,
                            p=away_goal_shares,
                        )
                        for scorer_local_idx in scorers:
                            p = away_players_list[scorer_local_idx]
                            idx = player_idx[p.player_id]
                            goals[idx, sim_idx] += 1

                        away_assist_shares = np.array([p.assist_share for p in away_players_list])
                        for goal_idx, scorer_local_idx in enumerate(scorers):
                            if self.rng.random() > no_assist_rate:
                                assist_probs = away_assist_shares.copy()
                                assist_probs[scorer_local_idx] = 0
                                if assist_probs.sum() > 0:
                                    assist_probs /= assist_probs.sum()
                                    assister_local_idx = self.rng.choice(
                                        len(away_players_list),
                                        p=assist_probs,
                                    )
                                    p = away_players_list[assister_local_idx]
                                    idx = player_idx[p.player_id]
                                    assists[idx, sim_idx] += 1

            # Clean sheets and goals conceded
            for p in home_players_list:
                idx = player_idx[p.player_id]
                # Clean sheet if opponent scored 0 AND player played 60+
                clean_sheets[idx, :] = ((away_goals_sim == 0) & (minutes[idx, :] >= 60)).astype(np.int8)
                # Goals conceded for GK/DEF
                if p.position in ['GK', 'DEF']:
                    goals_conceded[idx, :] = np.where(minutes[idx, :] >= 60, away_goals_sim, 0)

            for p in away_players_list:
                idx = player_idx[p.player_id]
                clean_sheets[idx, :] = ((home_goals_sim == 0) & (minutes[idx, :] >= 60)).astype(np.int8)
                if p.position in ['GK', 'DEF']:
                    goals_conceded[idx, :] = np.where(minutes[idx, :] >= 60, home_goals_sim, 0)

            # Saves for GKs
            home_gks = [p for p in home_players_list if p.position == 'GK']
            away_gks = [p for p in away_players_list if p.position == 'GK']

            for gk in home_gks:
                idx = player_idx[gk.player_id]
                # Saves = opponent SoT - goals conceded (when playing)
                playing_mask = minutes[idx, :] > 0
                expected_saves = np.maximum(0, away_sot_sim - away_goals_sim)
                saves[idx, :] = np.where(playing_mask, expected_saves, 0).astype(np.int8)

            for gk in away_gks:
                idx = player_idx[gk.player_id]
                playing_mask = minutes[idx, :] > 0
                expected_saves = np.maximum(0, home_sot_sim - home_goals_sim)
                saves[idx, :] = np.where(playing_mask, expected_saves, 0).astype(np.int8)

        # Step 3: Sample cards (position-based rates)
        logger.debug("Sampling cards...")
        for i, p in enumerate(players):
            card_rate = self._get_card_rate(p.position) * (minutes[i, :] / 90)
            yellow_cards[i, :] = self.rng.poisson(card_rate).astype(np.int8)
            # Red card is ~5% of yellow card rate
            red_cards[i, :] = self.rng.poisson(card_rate * 0.05).astype(np.int8)
            # Cap at 1 per game
            yellow_cards[i, :] = np.minimum(yellow_cards[i, :], 1)
            red_cards[i, :] = np.minimum(red_cards[i, :], 1)
            # If red card, reduce minutes
            red_mask = red_cards[i, :] > 0
            minutes[i, red_mask] = np.minimum(minutes[i, red_mask], 89)

        # Step 4: Calculate BPS
        logger.debug("Calculating BPS...")
        for i, p in enumerate(players):
            pos = p.position
            playing_mask = minutes[i, :] > 0

            # Baseline BPS (passes, tackles, etc) with noise
            baseline = np.where(
                playing_mask,
                p.avg_bps_baseline + self.rng.normal(0, 3, size=n),
                0
            )

            # Event-based BPS
            bps[i, :] = baseline
            bps[i, :] += goals[i, :] * BPS_EVENTS['goal'][pos]
            bps[i, :] += assists[i, :] * BPS_EVENTS['assist']
            bps[i, :] += clean_sheets[i, :] * BPS_EVENTS['clean_sheet'][pos]
            bps[i, :] += saves[i, :] * BPS_EVENTS['save']
            bps[i, :] += yellow_cards[i, :] * BPS_EVENTS['yellow_card']
            bps[i, :] += red_cards[i, :] * BPS_EVENTS['red_card']
            bps[i, :] += own_goals[i, :] * BPS_EVENTS['own_goal']

            # Goals conceded penalty for GK/DEF
            if pos in ['GK', 'DEF']:
                bps[i, :] += goals_conceded[i, :] * BPS_EVENTS['goals_conceded'][pos]

        # Step 5: Award bonus points (3/2/1 to top 3 BPS per fixture)
        logger.debug("Awarding bonus points...")
        for fixture in fixtures:
            home_players_list = team_to_players.get(fixture.home_team, [])
            away_players_list = team_to_players.get(fixture.away_team, [])
            all_fixture_players = home_players_list + away_players_list

            if not all_fixture_players:
                continue

            fixture_player_indices = [player_idx[p.player_id] for p in all_fixture_players]

            for sim_idx in range(n):
                # Get BPS for all players in this fixture for this sim
                fixture_bps = [(idx, bps[idx, sim_idx]) for idx in fixture_player_indices]
                # Sort by BPS descending
                fixture_bps.sort(key=lambda x: x[1], reverse=True)

                # Award 3/2/1 to top 3 (handle ties by giving same bonus)
                if len(fixture_bps) >= 1:
                    bonus[fixture_bps[0][0], sim_idx] = 3
                if len(fixture_bps) >= 2:
                    if fixture_bps[1][1] == fixture_bps[0][1]:
                        bonus[fixture_bps[1][0], sim_idx] = 3  # Tie with 1st
                    else:
                        bonus[fixture_bps[1][0], sim_idx] = 2
                if len(fixture_bps) >= 3:
                    if fixture_bps[2][1] == fixture_bps[0][1]:
                        bonus[fixture_bps[2][0], sim_idx] = 3  # Tie with 1st
                    elif fixture_bps[2][1] == fixture_bps[1][1]:
                        bonus[fixture_bps[2][0], sim_idx] = bonus[fixture_bps[1][0], sim_idx]  # Tie with 2nd
                    else:
                        bonus[fixture_bps[2][0], sim_idx] = 1

        # Step 6: Calculate FPL points
        logger.debug("Calculating FPL points...")
        points = np.zeros((n_players, n), dtype=np.float32)

        for i, p in enumerate(players):
            pos = p.position

            # Appearance points
            points[i, :] += np.where(minutes[i, :] > 0, FPL_POINTS['appearance'], 0)
            points[i, :] += np.where(minutes[i, :] >= 60, FPL_POINTS['appearance_60'], 0)

            # Goals
            points[i, :] += goals[i, :] * FPL_POINTS['goal'][pos]

            # Assists
            points[i, :] += assists[i, :] * FPL_POINTS['assist']

            # Clean sheets (already accounts for 60+ mins)
            points[i, :] += clean_sheets[i, :] * FPL_POINTS['clean_sheet'][pos]

            # Goals conceded (per 2)
            if pos in ['GK', 'DEF']:
                points[i, :] -= (goals_conceded[i, :] // 2) * abs(FPL_POINTS['goals_conceded_2'])

            # Saves (per 3)
            if pos == 'GK':
                points[i, :] += (saves[i, :] // 3) * FPL_POINTS['saves_3']

            # Cards
            points[i, :] += yellow_cards[i, :] * FPL_POINTS['yellow_card']
            points[i, :] += red_cards[i, :] * FPL_POINTS['red_card']

            # Own goals
            points[i, :] += own_goals[i, :] * FPL_POINTS['own_goal']

            # Bonus
            points[i, :] += bonus[i, :]

        # Step 7: Build output
        logger.info("Building simulation outputs...")
        outputs = {}

        for i, p in enumerate(players):
            player_points = points[i, :]

            outputs[p.player_id] = SimulationOutput(
                player_id=p.player_id,
                name=p.name,
                team=p.team,
                position=p.position,
                price=p.price,
                expected_points=float(np.mean(player_points)),
                floor_10=float(np.percentile(player_points, 10)),
                ceiling_90=float(np.percentile(player_points, 90)),
                p_haul=float(np.mean(player_points >= 10)),
                p_blank=float(np.mean(player_points <= 2)),
                p_start=float(np.mean(minutes[i, :] > 0)),
                p_60_plus=float(np.mean(minutes[i, :] >= 60)),
                expected_goals=float(np.mean(goals[i, :])),
                expected_assists=float(np.mean(assists[i, :])),
                expected_clean_sheet=float(np.mean(clean_sheets[i, :])),
                expected_bonus=float(np.mean(bonus[i, :])),
                points_distribution=player_points,
            )

        logger.info(f"Simulation complete. Top expected: {max(outputs.values(), key=lambda x: x.expected_points).name}")

        return outputs

    def _build_team_player_map(self, players: List[PlayerContext]) -> Dict[str, List[PlayerContext]]:
        """Build mapping from team name to list of players."""
        team_map = {}
        for p in players:
            if p.team not in team_map:
                team_map[p.team] = []
            team_map[p.team].append(p)
        return team_map

    def _sample_minutes_vectorized(
        self,
        players: List[PlayerContext],
        n: int,
    ) -> np.ndarray:
        """
        Sample minutes for all players across all simulations.

        Returns:
            Array of shape (n_players, n_simulations) with minute values
        """
        n_players = len(players)
        minutes = np.zeros((n_players, n), dtype=np.int8)

        # Minute midpoints for categories: [0, 1-59, 60-89, 90]
        minute_values = np.array([0, 30, 75, 90])

        for i, p in enumerate(players):
            # Sample from multinomial based on minute probabilities
            probs = p.minutes_probs
            probs = probs / probs.sum()  # Ensure normalized

            categories = self.rng.choice(4, size=n, p=probs)
            minutes[i, :] = minute_values[categories]

        return minutes

    def _get_card_rate(self, position: str) -> float:
        """Get base card rate per 90 minutes by position."""
        rates = {
            'GK': 0.02,
            'DEF': 0.12,
            'MID': 0.10,
            'FWD': 0.08,
        }
        return rates.get(position, 0.1)

    def get_captain_rankings(
        self,
        outputs: Dict[int, SimulationOutput],
        squad_player_ids: List[int],
        mode: str = 'expected',
    ) -> List[Tuple[int, str, float]]:
        """
        Rank players for captain selection.

        Args:
            outputs: Simulation outputs
            squad_player_ids: Player IDs in starting XI
            mode: 'expected' (default) or 'upside' (win rate)

        Returns:
            List of (player_id, name, score) sorted descending
        """
        rankings = []

        for pid in squad_player_ids:
            if pid not in outputs:
                continue
            out = outputs[pid]

            if mode == 'expected':
                score = out.expected_points
            elif mode == 'upside':
                # Win rate: % of sims where this player scores highest
                # Would need full distribution comparison - use ceiling as proxy
                score = out.ceiling_90
            elif mode == 'floor':
                score = out.floor_10
            else:
                score = out.expected_points

            rankings.append((pid, out.name, score))

        rankings.sort(key=lambda x: x[2], reverse=True)
        return rankings

    def to_dataframe(self, outputs: Dict[int, SimulationOutput]) -> pd.DataFrame:
        """Convert simulation outputs to DataFrame for analysis."""
        records = []
        for out in outputs.values():
            records.append({
                'player_id': out.player_id,
                'name': out.name,
                'team': out.team,
                'position': out.position,
                'price': out.price,
                'xPts': out.expected_points,
                'floor': out.floor_10,
                'ceiling': out.ceiling_90,
                'p_haul': out.p_haul,
                'p_blank': out.p_blank,
                'p_start': out.p_start,
                'p_60+': out.p_60_plus,
                'xG': out.expected_goals,
                'xA': out.expected_assists,
                'xCS': out.expected_clean_sheet,
                'xBonus': out.expected_bonus,
                'value': out.expected_points / out.price if out.price > 0 else 0,
            })

        df = pd.DataFrame(records)
        return df.sort_values('xPts', ascending=False).reset_index(drop=True)
