"""
FPL Tips v2 Orchestrator

Main entry point that coordinates all v2 components:
1. Data loading and caching
2. Dixon-Coles match model fitting
3. Event probability models
4. Monte Carlo simulation
5. Odds integration
6. Output generation (captain, squad, transfers)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import logging
from pathlib import Path

from .data import DataLoader, CacheManager
from .models.dixon_coles import DixonColesModel, MatchPrediction
from .models.event_models import GoalShareModel, AssistShareModel, MinutesModel
from .simulator.monte_carlo import MonteCarloSimulator, PlayerContext, FixtureContext, SimulationOutput
from .odds import OddsIntegrator, OddsData
from .optimizer import CaptainSelector, SquadOptimizer, TransferRanker, OptimizationMode

logger = logging.getLogger(__name__)


@dataclass
class GameweekAnalysis:
    """Complete analysis for a gameweek."""
    gameweek: int
    simulations: Dict[int, SimulationOutput]
    captain_recommendation: dict
    transfer_recommendations: list
    top_picks: pd.DataFrame
    differentials: pd.DataFrame


class FPLOrchestrator:
    """
    Main orchestrator for FPL Tips v2.

    Coordinates the full prediction pipeline:
    Data → Models → Simulation → Optimization → Recommendations
    """

    def __init__(
        self,
        cache_dir: Optional[str] = None,
        n_simulations: int = 50000,
        model_dir: Optional[str] = None,
    ):
        """
        Initialize orchestrator.

        Args:
            cache_dir: Directory for cache storage
            n_simulations: Number of Monte Carlo simulations
            model_dir: Directory for saved models
        """
        self.n_simulations = n_simulations
        self.model_dir = Path(model_dir or "models/v2")
        self.model_dir.mkdir(parents=True, exist_ok=True)

        # Initialize components
        self.cache = CacheManager(cache_dir=cache_dir)
        self.data_loader = DataLoader(cache=self.cache)

        # Models (initialized lazily)
        self.dixon_coles: Optional[DixonColesModel] = None
        self.goal_share_model: Optional[GoalShareModel] = None
        self.assist_share_model: Optional[AssistShareModel] = None
        self.minutes_model: Optional[MinutesModel] = None

        # Simulator and optimizer
        self.simulator = MonteCarloSimulator(n_simulations=n_simulations)
        self.odds_integrator = OddsIntegrator()
        self.captain_selector = CaptainSelector()
        self.squad_optimizer = SquadOptimizer()
        self.transfer_ranker = TransferRanker()

        # State
        self._models_fitted = False

    def initialize(self, force_refresh: bool = False) -> None:
        """
        Initialize all data and models.

        Args:
            force_refresh: If True, refresh data from APIs
        """
        logger.info("Initializing FPL Tips v2...")

        # Load data
        self.data_loader.load_all(force_refresh=force_refresh)

        # Fit models if not already fitted
        if not self._models_fitted:
            self._fit_models()

        logger.info("Initialization complete")

    def _fit_models(self) -> None:
        """Fit all prediction models."""
        logger.info("Fitting prediction models...")

        # Get historical match data for Dixon-Coles
        historical = self.data_loader.get_historical_matches()

        if len(historical) >= 50:
            self.dixon_coles = DixonColesModel()
            self.dixon_coles.fit(historical)
            logger.info("Dixon-Coles model fitted")
        else:
            logger.warning(f"Insufficient historical data ({len(historical)} matches), using default Dixon-Coles")
            self.dixon_coles = DixonColesModel()

        # Initialize event models (simplified - would need historical player data)
        self.goal_share_model = GoalShareModel()
        self.assist_share_model = AssistShareModel()
        self.minutes_model = MinutesModel()

        self._models_fitted = True

    def analyze_gameweek(
        self,
        gameweek: Optional[int] = None,
        current_squad: Optional[List[int]] = None,
        odds_data: Optional[Dict[int, OddsData]] = None,
    ) -> GameweekAnalysis:
        """
        Run full analysis for a gameweek.

        Args:
            gameweek: Gameweek to analyze (default: current)
            current_squad: Player IDs in current squad (for transfers)
            odds_data: Betting odds data

        Returns:
            GameweekAnalysis with all recommendations
        """
        if not self._models_fitted:
            self.initialize()

        gw = gameweek or self.data_loader.current_gameweek
        logger.info(f"Analyzing gameweek {gw}...")

        # Get fixtures for this gameweek
        fixtures_df = self.data_loader.get_fixtures_df(gameweek=gw)
        players_df = self.data_loader.get_players_df()

        if fixtures_df.empty:
            raise ValueError(f"No fixtures found for gameweek {gw}")

        # Build fixture contexts with Dixon-Coles predictions
        fixture_contexts = self._build_fixture_contexts(fixtures_df)

        # Build player contexts with event probabilities
        player_contexts = self._build_player_contexts(players_df, fixtures_df, odds_data)

        # Run Monte Carlo simulation
        logger.info(f"Running {self.n_simulations:,} simulations...")
        simulations = self.simulator.simulate_gameweek(
            players=player_contexts,
            fixtures=fixture_contexts,
        )

        # Convert to DataFrame for analysis
        results_df = self.simulator.to_dataframe(simulations)

        # Captain recommendation
        captain_rec = None
        if current_squad:
            starting_xi = self._select_starting_xi(current_squad, simulations)
            captain = self.captain_selector.select(starting_xi, simulations)
            captain_rec = {
                'captain': captain.captain_name,
                'captain_xpts': captain.captain_xpts,
                'vice_captain': captain.vice_captain_name,
                'reasoning': captain.reasoning,
            }

        # Transfer recommendations
        transfer_recs = []
        if current_squad:
            # Simplified - would need multi-GW simulations for proper horizon
            recs = self.squad_optimizer.recommend_transfers(
                current_squad=current_squad,
                players_df=players_df,
                simulations=simulations,
            )
            transfer_recs = [
                {'out': self.data_loader.get_player(out).name if self.data_loader.get_player(out) else out,
                 'in': self.data_loader.get_player(inp).name if self.data_loader.get_player(inp) else inp,
                 'gain': gain}
                for out, inp, gain in recs
            ]

        # Top picks by position
        top_picks = results_df.head(20)

        # Differentials (high upside, low ownership)
        differentials = results_df[
            (results_df['p_haul'] >= 0.15) &
            (players_df.set_index('player_id')['selected_by_percent'].reindex(results_df['player_id']).values < 10)
        ].head(10)

        return GameweekAnalysis(
            gameweek=gw,
            simulations=simulations,
            captain_recommendation=captain_rec,
            transfer_recommendations=transfer_recs,
            top_picks=top_picks,
            differentials=differentials,
        )

    def _build_fixture_contexts(
        self,
        fixtures_df: pd.DataFrame,
    ) -> List[FixtureContext]:
        """Build fixture contexts with Dixon-Coles predictions."""
        contexts = []

        for _, fixture in fixtures_df.iterrows():
            home_team = fixture['home_team']
            away_team = fixture['away_team']

            # Get Dixon-Coles prediction
            if self.dixon_coles and self.dixon_coles.is_fitted:
                prediction = self.dixon_coles.predict_match(home_team, away_team)
            else:
                # Fallback: create simple prediction
                prediction = self._create_fallback_prediction(home_team, away_team)

            # Estimate shots on target from expected goals
            home_sot = prediction.home_expected_goals * 3.5  # ~3.5 SoT per goal
            away_sot = prediction.away_expected_goals * 3.5

            contexts.append(FixtureContext(
                fixture_id=fixture['fixture_id'],
                home_team=home_team,
                away_team=away_team,
                prediction=prediction,
                home_xg=prediction.home_expected_goals,
                away_xg=prediction.away_expected_goals,
                home_sot=home_sot,
                away_sot=away_sot,
            ))

        return contexts

    def _build_player_contexts(
        self,
        players_df: pd.DataFrame,
        fixtures_df: pd.DataFrame,
        odds_data: Optional[Dict[int, OddsData]],
    ) -> List[PlayerContext]:
        """Build player contexts with event probabilities."""
        contexts = []

        # Get teams playing this gameweek
        playing_teams = set(fixtures_df['home_team']) | set(fixtures_df['away_team'])

        for _, player in players_df.iterrows():
            if player['team'] not in playing_teams:
                continue

            # Estimate goal share based on xG
            team_players = players_df[players_df['team'] == player['team']]
            team_xg = team_players['xg'].sum()
            goal_share = player['xg'] / (team_xg + 0.1) if team_xg > 0 else 0.1

            # Estimate assist share based on xA
            team_xa = team_players['xa'].sum()
            assist_share = player['xa'] / (team_xa + 0.1) if team_xa > 0 else 0.1

            # Minutes probabilities based on form and chance of playing
            minutes_probs = self._estimate_minutes_probs(player)

            # Apply odds adjustment if available
            if odds_data and player['player_id'] in odds_data:
                odds = odds_data[player['player_id']]
                blended = self.odds_integrator.integrate_player_odds(
                    player_id=player['player_id'],
                    team=player['team'],
                    position=player['position'],
                    p_goal_stats=goal_share * 1.5,  # Rough P(goal)
                    p_assist_stats=assist_share * 0.85,  # Rough P(assist)
                    p_clean_sheet_stats=0.35,  # Would come from Dixon-Coles
                    expected_minutes=60,  # Would come from minutes model
                    odds=odds,
                )
                goal_share = blended.p_goal_blended / 1.5

            contexts.append(PlayerContext(
                player_id=player['player_id'],
                name=player['web_name'],
                team=player['team'],
                position=player['position'],
                price=player['price'],
                goal_share=goal_share,
                assist_share=assist_share,
                minutes_probs=minutes_probs,
                avg_bps_baseline=player['bps'] / max(player['minutes'] / 90, 1) if player['minutes'] > 0 else 15,
            ))

        return contexts

    def _estimate_minutes_probs(self, player: pd.Series) -> np.ndarray:
        """Estimate minutes probability distribution."""
        chance = player.get('chance_of_playing', 100) or 100

        if chance == 0:
            return np.array([0.95, 0.04, 0.01, 0.0])
        elif chance == 25:
            return np.array([0.70, 0.20, 0.08, 0.02])
        elif chance == 50:
            return np.array([0.45, 0.25, 0.20, 0.10])
        elif chance == 75:
            return np.array([0.20, 0.25, 0.30, 0.25])
        else:
            # Use minutes history as guide
            avg_mins = player['minutes'] / max(self.data_loader.current_gameweek - 1, 1)
            if avg_mins >= 85:
                return np.array([0.05, 0.05, 0.15, 0.75])
            elif avg_mins >= 60:
                return np.array([0.10, 0.15, 0.35, 0.40])
            elif avg_mins >= 30:
                return np.array([0.25, 0.35, 0.25, 0.15])
            else:
                return np.array([0.50, 0.30, 0.15, 0.05])

    def _create_fallback_prediction(
        self,
        home_team: str,
        away_team: str,
    ) -> MatchPrediction:
        """Create fallback prediction when Dixon-Coles not fitted."""
        # Simple Poisson with league average
        lambda_h = 1.5  # Average home goals
        lambda_a = 1.1  # Average away goals

        from scipy.stats import poisson

        max_goals = 10
        prob_matrix = np.zeros((max_goals + 1, max_goals + 1))

        for i in range(max_goals + 1):
            for j in range(max_goals + 1):
                prob_matrix[i, j] = poisson.pmf(i, lambda_h) * poisson.pmf(j, lambda_a)

        prob_matrix /= prob_matrix.sum()

        return MatchPrediction(
            home_team=home_team,
            away_team=away_team,
            home_expected_goals=lambda_h,
            away_expected_goals=lambda_a,
            prob_matrix=prob_matrix,
            home_win_prob=0.45,
            draw_prob=0.25,
            away_win_prob=0.30,
        )

    def _select_starting_xi(
        self,
        squad: List[int],
        simulations: Dict[int, SimulationOutput],
    ) -> List[int]:
        """Select best starting XI from 15-player squad."""
        # Sort by expected points
        squad_sims = [(pid, simulations[pid]) for pid in squad if pid in simulations]
        squad_sims.sort(key=lambda x: x[1].expected_points, reverse=True)

        # Simple selection: 1 GK + 10 best outfield
        gks = [pid for pid, sim in squad_sims if sim.position == 'GK']
        outfield = [pid for pid, sim in squad_sims if sim.position != 'GK']

        xi = gks[:1] + outfield[:10]
        return xi

    def get_player_details(self, player_id: int) -> Optional[dict]:
        """Get detailed player information."""
        player = self.data_loader.get_player(player_id)
        if not player:
            return None

        return {
            'id': player.player_id,
            'name': player.name,
            'team': player.team,
            'position': player.position,
            'price': player.price,
            'form': player.form,
            'total_points': player.total_points,
            'xg': player.xg,
            'xa': player.xa,
            'selected_by': player.selected_by_percent,
            'news': player.news,
        }

    def print_summary(self, analysis: GameweekAnalysis) -> None:
        """Print analysis summary to console."""
        print(f"\n{'='*60}")
        print(f"FPL Tips v2 - Gameweek {analysis.gameweek} Analysis")
        print(f"{'='*60}\n")

        print("📊 TOP PICKS")
        print(analysis.top_picks[['name', 'team', 'position', 'price', 'xPts', 'floor', 'ceiling', 'p_haul']].to_string(index=False))

        if analysis.captain_recommendation:
            print(f"\n🎯 CAPTAIN PICK")
            rec = analysis.captain_recommendation
            print(f"   Captain: {rec['captain']} ({rec['captain_xpts']:.2f} xPts)")
            print(f"   Vice: {rec['vice_captain']}")
            print(f"   Reasoning: {rec['reasoning']}")

        if analysis.transfer_recommendations:
            print(f"\n🔄 TRANSFER SUGGESTIONS")
            for t in analysis.transfer_recommendations:
                print(f"   {t['out']} → {t['in']} (+{t['gain']:.2f} xPts)")

        if not analysis.differentials.empty:
            print(f"\n💎 DIFFERENTIALS")
            print(analysis.differentials[['name', 'team', 'xPts', 'p_haul', 'ceiling']].to_string(index=False))

        print(f"\n{'='*60}\n")
