"""
Walk-Forward Backtesting Framework

Validates v2 model performance using proper temporal validation.
Only walk-forward is valid for time-series - no k-fold!
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from pathlib import Path
import logging
from datetime import datetime

from ..data import CacheManager
from ..data.historical_data import FPLHistoricalFetcher
from ..models.dixon_coles import DixonColesModel
from ..simulator.monte_carlo import MonteCarloSimulator, PlayerContext, FixtureContext
from ..optimizer import CaptainSelector

logger = logging.getLogger(__name__)


@dataclass
class GameweekResult:
    """Results for a single gameweek backtest."""
    gameweek: int
    season: str
    # Captain performance
    captain_id: int
    captain_name: str
    captain_actual_points: int
    captain_predicted_xpts: float
    optimal_captain_points: int  # Best possible captain choice
    captain_rank: int  # Where our pick ranked among options
    # Model calibration
    top_10_predicted_xpts: float
    top_10_actual_points: float
    # Overall
    mae: float  # Mean absolute error
    correlation: float  # Spearman correlation


@dataclass
class BacktestResults:
    """Complete backtest results."""
    season: str
    gameweeks: List[GameweekResult]
    # Aggregated metrics
    captain_hit_rate: float  # % of GWs where captain got 10+ points
    captain_avg_points: float
    optimal_captain_avg: float
    captain_efficiency: float  # actual / optimal
    avg_mae: float
    avg_correlation: float
    # Position-specific
    position_mae: Dict[str, float]


class WalkForwardBacktester:
    """
    Walk-forward backtesting for v2 models.

    Key principle: Only use data available at prediction time.
    Train on GW1-N, predict GW N+1, then train on GW1-N+1, predict GW N+2, etc.
    """

    def __init__(
        self,
        n_simulations: int = 10000,  # Fewer for speed in backtesting
        cache: Optional[CacheManager] = None,
    ):
        """
        Initialize backtester.

        Args:
            n_simulations: Monte Carlo simulations per gameweek
            cache: CacheManager for caching
        """
        self.n_simulations = n_simulations
        self.cache = cache or CacheManager()
        self.fpl_fetcher = FPLHistoricalFetcher(cache=self.cache)

    def run_backtest(
        self,
        season: str = "2023-24",
        start_gw: int = 5,  # Need some data to train
        end_gw: Optional[int] = None,
        squad_ids: Optional[List[int]] = None,
    ) -> BacktestResults:
        """
        Run walk-forward backtest for a season.

        Args:
            season: Season to backtest (e.g., "2023-24")
            start_gw: First gameweek to predict (need prior data for training)
            end_gw: Last gameweek to predict (None = all)
            squad_ids: Optional fixed squad to evaluate captain picks

        Returns:
            BacktestResults with all metrics
        """
        logger.info(f"Running walk-forward backtest for {season}, GW{start_gw}+")

        # Fetch all data for season
        df = self.fpl_fetcher.fetch_player_gameweek_data(season)

        if df.empty:
            raise ValueError(f"No data available for {season}")

        # Determine gameweeks to predict
        max_gw = df['GW'].max() if 'GW' in df.columns else 38
        end_gw = end_gw or max_gw

        gw_results = []

        for predict_gw in range(start_gw, end_gw + 1):
            logger.info(f"Backtesting GW{predict_gw}...")

            try:
                result = self._backtest_gameweek(
                    df=df,
                    season=season,
                    predict_gw=predict_gw,
                    squad_ids=squad_ids,
                )
                gw_results.append(result)

            except Exception as e:
                logger.warning(f"Error in GW{predict_gw}: {e}")
                continue

        # Aggregate results
        return self._aggregate_results(season, gw_results)

    def _backtest_gameweek(
        self,
        df: pd.DataFrame,
        season: str,
        predict_gw: int,
        squad_ids: Optional[List[int]] = None,
    ) -> GameweekResult:
        """
        Backtest a single gameweek.

        Args:
            df: Full season data
            season: Season string
            predict_gw: Gameweek to predict
            squad_ids: Optional squad to evaluate

        Returns:
            GameweekResult
        """
        # Split data: train on previous GWs only
        train_df = df[df['GW'] < predict_gw].copy()
        actual_df = df[df['GW'] == predict_gw].copy()

        if train_df.empty or actual_df.empty:
            raise ValueError(f"Insufficient data for GW{predict_gw}")

        # Build player contexts from training data
        player_contexts = self._build_player_contexts(train_df, actual_df)

        # Run simulation (simplified without fixtures for backtest)
        # In real backtest, would need to rebuild Dixon-Coles each GW
        simulator = MonteCarloSimulator(n_simulations=self.n_simulations, seed=predict_gw)

        # Create dummy fixtures
        fixtures = self._create_dummy_fixtures(actual_df)

        # Run simulation
        outputs = simulator.simulate_gameweek(player_contexts, fixtures)

        # Get predictions DataFrame
        predictions = simulator.to_dataframe(outputs)

        # Merge with actuals
        actual_points = actual_df.set_index('element')['total_points'].to_dict()

        # Captain selection
        captain_selector = CaptainSelector(mode='expected')

        # Determine squad (top 15 by form if not provided)
        if squad_ids is None:
            top_players = predictions.nlargest(15, 'xPts')['player_id'].tolist()
            squad_ids = top_players

        # Get players in squad with simulation data
        squad_with_data = [pid for pid in squad_ids if pid in outputs]

        if len(squad_with_data) >= 2:
            captain_rec = captain_selector.select(squad_with_data, outputs)
            captain_id = captain_rec.captain_id
            captain_name = captain_rec.captain_name
            captain_xpts = captain_rec.captain_xpts
        else:
            # Fallback to highest xPts
            captain_id = predictions.iloc[0]['player_id']
            captain_name = predictions.iloc[0]['name']
            captain_xpts = predictions.iloc[0]['xPts']

        # Get actual captain points
        captain_actual = actual_points.get(captain_id, 0)

        # Find optimal captain (hindsight)
        squad_actual_points = {pid: actual_points.get(pid, 0) for pid in squad_with_data}
        if squad_actual_points:
            optimal_captain_id = max(squad_actual_points, key=squad_actual_points.get)
            optimal_points = squad_actual_points[optimal_captain_id]
        else:
            optimal_points = captain_actual

        # Captain rank
        sorted_actual = sorted(squad_actual_points.values(), reverse=True)
        captain_rank = sorted_actual.index(captain_actual) + 1 if captain_actual in sorted_actual else len(sorted_actual)

        # Calculate MAE and correlation
        common_ids = set(predictions['player_id']) & set(actual_points.keys())
        if common_ids:
            pred_vals = [outputs[pid].expected_points for pid in common_ids]
            actual_vals = [actual_points[pid] for pid in common_ids]

            mae = np.mean(np.abs(np.array(pred_vals) - np.array(actual_vals)))

            from scipy.stats import spearmanr
            corr, _ = spearmanr(pred_vals, actual_vals)
        else:
            mae = 0
            corr = 0

        # Top 10 performance
        top_10 = predictions.nlargest(10, 'xPts')
        top_10_xpts = top_10['xPts'].mean()
        top_10_actual = np.mean([actual_points.get(pid, 0) for pid in top_10['player_id']])

        return GameweekResult(
            gameweek=predict_gw,
            season=season,
            captain_id=captain_id,
            captain_name=captain_name,
            captain_actual_points=captain_actual,
            captain_predicted_xpts=captain_xpts,
            optimal_captain_points=optimal_points,
            captain_rank=captain_rank,
            top_10_predicted_xpts=top_10_xpts,
            top_10_actual_points=top_10_actual,
            mae=mae,
            correlation=corr if not np.isnan(corr) else 0,
        )

    def _build_player_contexts(
        self,
        train_df: pd.DataFrame,
        actual_df: pd.DataFrame,
    ) -> List[PlayerContext]:
        """Build player contexts from historical data."""
        contexts = []

        # Get latest stats for each player
        player_stats = train_df.groupby('element').agg({
            'minutes': 'mean',
            'goals_scored': 'sum',
            'assists': 'sum',
            'total_points': 'mean',
        }).reset_index()

        # Position mapping
        pos_map = {1: 'GK', 2: 'DEF', 3: 'MID', 4: 'FWD'}

        # Get player info from actual_df
        for _, row in actual_df.iterrows():
            player_id = row['element']
            stats = player_stats[player_stats['element'] == player_id]

            if stats.empty:
                continue

            stats = stats.iloc[0]

            # Estimate goal/assist shares
            total_goals = train_df['goals_scored'].sum()
            goal_share = stats['goals_scored'] / (total_goals + 1) if total_goals > 0 else 0.05

            total_assists = train_df['assists'].sum()
            assist_share = stats['assists'] / (total_assists + 1) if total_assists > 0 else 0.05

            # Minutes probability
            avg_mins = stats['minutes']
            if avg_mins >= 80:
                mins_probs = np.array([0.05, 0.1, 0.15, 0.7])
            elif avg_mins >= 50:
                mins_probs = np.array([0.15, 0.2, 0.35, 0.3])
            elif avg_mins >= 20:
                mins_probs = np.array([0.35, 0.35, 0.2, 0.1])
            else:
                mins_probs = np.array([0.6, 0.25, 0.1, 0.05])

            contexts.append(PlayerContext(
                player_id=player_id,
                name=row.get('name', row.get('web_name', f'Player{player_id}')),
                team=str(row.get('team', 'Unknown')),
                position=pos_map.get(row.get('element_type', 3), 'MID'),
                price=row.get('value', 50) / 10,
                goal_share=goal_share,
                assist_share=assist_share,
                minutes_probs=mins_probs,
            ))

        return contexts

    def _create_dummy_fixtures(self, df: pd.DataFrame) -> List[FixtureContext]:
        """Create dummy fixtures for simulation."""
        from ..models.dixon_coles import MatchPrediction

        # Get unique teams
        teams = df['team'].unique() if 'team' in df.columns else [1, 2, 3, 4]

        fixtures = []

        # Create simple fixtures
        prob_matrix = np.ones((11, 11)) / 121  # Uniform

        for i in range(0, len(teams) - 1, 2):
            pred = MatchPrediction(
                home_team=str(teams[i]),
                away_team=str(teams[i + 1]) if i + 1 < len(teams) else str(teams[0]),
                home_expected_goals=1.5,
                away_expected_goals=1.3,
                prob_matrix=prob_matrix,
                home_win_prob=0.4,
                draw_prob=0.25,
                away_win_prob=0.35,
            )

            fixtures.append(FixtureContext(
                fixture_id=i,
                home_team=str(teams[i]),
                away_team=str(teams[i + 1]) if i + 1 < len(teams) else str(teams[0]),
                prediction=pred,
                home_xg=1.5,
                away_xg=1.3,
                home_sot=5,
                away_sot=4,
            ))

        return fixtures

    def _aggregate_results(
        self,
        season: str,
        results: List[GameweekResult],
    ) -> BacktestResults:
        """Aggregate gameweek results into overall metrics."""
        if not results:
            return BacktestResults(
                season=season,
                gameweeks=[],
                captain_hit_rate=0,
                captain_avg_points=0,
                optimal_captain_avg=0,
                captain_efficiency=0,
                avg_mae=0,
                avg_correlation=0,
                position_mae={},
            )

        # Captain metrics
        captain_points = [r.captain_actual_points for r in results]
        optimal_points = [r.optimal_captain_points for r in results]

        captain_hit_rate = sum(1 for p in captain_points if p >= 10) / len(captain_points)
        captain_avg = np.mean(captain_points)
        optimal_avg = np.mean(optimal_points)
        efficiency = captain_avg / optimal_avg if optimal_avg > 0 else 0

        # Model metrics
        avg_mae = np.mean([r.mae for r in results])
        avg_corr = np.mean([r.correlation for r in results])

        return BacktestResults(
            season=season,
            gameweeks=results,
            captain_hit_rate=captain_hit_rate,
            captain_avg_points=captain_avg,
            optimal_captain_avg=optimal_avg,
            captain_efficiency=efficiency,
            avg_mae=avg_mae,
            avg_correlation=avg_corr,
            position_mae={},  # Would need position data
        )

    def print_report(self, results: BacktestResults):
        """Print backtest report."""
        print(f"\n{'='*60}")
        print(f"V2 BACKTEST REPORT - {results.season}")
        print(f"{'='*60}\n")

        print("CAPTAIN PERFORMANCE")
        print(f"  Hit rate (10+ pts): {results.captain_hit_rate:.1%}")
        print(f"  Avg points: {results.captain_avg_points:.1f}")
        print(f"  Optimal avg: {results.optimal_captain_avg:.1f}")
        print(f"  Efficiency: {results.captain_efficiency:.1%}")

        print("\nMODEL CALIBRATION")
        print(f"  Avg MAE: {results.avg_mae:.2f}")
        print(f"  Avg Correlation: {results.avg_correlation:.3f}")

        print("\nGAMEWEEK DETAILS")
        for gw in results.gameweeks[-5:]:  # Last 5 GWs
            print(f"  GW{gw.gameweek}: Captain {gw.captain_name} = {gw.captain_actual_points} pts (rank {gw.captain_rank})")

        print(f"\n{'='*60}\n")


def backtest_cli():
    """CLI entry point for backtesting."""
    import argparse

    parser = argparse.ArgumentParser(description='Run v2 backtest')
    parser.add_argument('--season', type=str, default='2023-24', help='Season to backtest')
    parser.add_argument('--start-gw', type=int, default=5, help='Start gameweek')
    parser.add_argument('--end-gw', type=int, default=None, help='End gameweek')
    parser.add_argument('--sims', type=int, default=10000, help='Simulations per GW')

    args = parser.parse_args()

    backtester = WalkForwardBacktester(n_simulations=args.sims)
    results = backtester.run_backtest(
        season=args.season,
        start_gw=args.start_gw,
        end_gw=args.end_gw,
    )
    backtester.print_report(results)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    backtest_cli()
