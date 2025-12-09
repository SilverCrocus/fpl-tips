"""
Model Training Pipeline

Trains all v2 models:
- Dixon-Coles match model
- Goal share model
- Assist share model
- Minutes model
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, Any
import logging
import joblib

from ..data import CacheManager
from ..data.historical_data import HistoricalDataFetcher, FPLHistoricalFetcher
from ..models.dixon_coles import DixonColesModel
from ..models.event_models import GoalShareModel, AssistShareModel, MinutesModel, CardsModel

logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Trains all v2 prediction models.

    Training data sources:
    - football-data.co.uk for match results (Dixon-Coles)
    - vaastav's FPL dataset for player-level stats (event models)
    """

    def __init__(
        self,
        model_dir: Optional[str] = None,
        cache: Optional[CacheManager] = None,
    ):
        """
        Initialize trainer.

        Args:
            model_dir: Directory to save trained models
            cache: CacheManager for caching downloaded data
        """
        self.model_dir = Path(model_dir or "models/v2")
        self.model_dir.mkdir(parents=True, exist_ok=True)

        self.cache = cache or CacheManager()
        self.historical_fetcher = HistoricalDataFetcher(cache=self.cache)
        self.fpl_fetcher = FPLHistoricalFetcher(cache=self.cache)

        # Trained models
        self.dixon_coles: Optional[DixonColesModel] = None
        self.goal_share_model: Optional[GoalShareModel] = None
        self.assist_share_model: Optional[AssistShareModel] = None
        self.minutes_model: Optional[MinutesModel] = None
        self.cards_model: Optional[CardsModel] = None

    def train_all(
        self,
        n_seasons: int = 3,
        save: bool = True,
    ) -> Dict[str, Any]:
        """
        Train all models.

        Args:
            n_seasons: Number of seasons of historical data to use
            save: Whether to save models to disk

        Returns:
            Dict with training metrics
        """
        logger.info("Starting full model training pipeline...")

        metrics = {}

        # 1. Train Dixon-Coles
        logger.info("Training Dixon-Coles match model...")
        dc_metrics = self.train_dixon_coles(n_seasons=n_seasons, save=save)
        metrics['dixon_coles'] = dc_metrics

        # 2. Train event models
        logger.info("Training event models...")
        event_metrics = self.train_event_models(n_seasons=min(n_seasons, 2), save=save)
        metrics['event_models'] = event_metrics

        logger.info("Training pipeline complete!")
        return metrics

    def train_dixon_coles(
        self,
        n_seasons: int = 3,
        save: bool = True,
    ) -> Dict[str, Any]:
        """
        Train Dixon-Coles match model.

        Args:
            n_seasons: Number of seasons to train on
            save: Whether to save model

        Returns:
            Training metrics
        """
        # Fetch historical match data
        df = self.historical_fetcher.get_training_data(n_seasons=n_seasons)

        if df.empty:
            logger.error("No historical data available for Dixon-Coles training")
            return {'error': 'No data'}

        logger.info(f"Training Dixon-Coles on {len(df)} matches")

        # Initialize and fit model
        self.dixon_coles = DixonColesModel(
            time_decay_days=365.0,  # 1 year half-life
            home_advantage=0.25,
        )
        self.dixon_coles.fit(df)

        # Calculate metrics
        metrics = {
            'n_matches': len(df),
            'n_teams': len(self.dixon_coles.team_strengths),
            'home_advantage': self.dixon_coles.home_advantage,
            'rho': self.dixon_coles.rho,
        }

        # Calculate in-sample accuracy
        correct = 0
        total = 0
        for _, row in df.tail(100).iterrows():  # Last 100 matches
            pred = self.dixon_coles.predict_match(row['home_team'], row['away_team'])

            actual_result = 'home' if row['home_goals'] > row['away_goals'] else \
                           ('away' if row['home_goals'] < row['away_goals'] else 'draw')

            pred_result = 'home' if pred.home_win_prob > max(pred.draw_prob, pred.away_win_prob) else \
                         ('away' if pred.away_win_prob > pred.draw_prob else 'draw')

            if actual_result == pred_result:
                correct += 1
            total += 1

        metrics['in_sample_accuracy'] = correct / total if total > 0 else 0

        # Get top/bottom teams
        rankings = self.dixon_coles.get_team_ranking()
        metrics['top_teams'] = rankings.head(5)['team'].tolist()
        metrics['bottom_teams'] = rankings.tail(5)['team'].tolist()

        if save:
            self.dixon_coles.save(str(self.model_dir / "dixon_coles.pkl"))
            logger.info(f"Saved Dixon-Coles model to {self.model_dir / 'dixon_coles.pkl'}")

        logger.info(f"Dixon-Coles training complete. Accuracy: {metrics['in_sample_accuracy']:.1%}")
        return metrics

    def train_event_models(
        self,
        n_seasons: int = 2,
        save: bool = True,
    ) -> Dict[str, Any]:
        """
        Train player event models (goals, assists, minutes).

        Args:
            n_seasons: Number of seasons to train on
            save: Whether to save models

        Returns:
            Training metrics
        """
        # Fetch FPL historical data
        seasons = ["2023-24", "2022-23"][:n_seasons]
        df = self.fpl_fetcher.prepare_training_data(seasons)

        if df.empty:
            logger.warning("No FPL historical data available")
            return {'error': 'No data'}

        logger.info(f"Training event models on {len(df)} player-gameweek records")

        metrics = {'n_records': len(df)}

        # Prepare data for goal share model
        if 'goals_scored' in df.columns and 'team' in df.columns:
            goal_data = self._prepare_goal_share_data(df)
            if not goal_data.empty:
                self.goal_share_model = GoalShareModel()
                self.goal_share_model.fit(goal_data)
                metrics['goal_share'] = {'n_samples': len(goal_data)}

        # Prepare data for assist share model
        if 'assists' in df.columns:
            assist_data = self._prepare_assist_data(df)
            if not assist_data.empty:
                self.assist_share_model = AssistShareModel()
                self.assist_share_model.fit(assist_data)
                metrics['assist_share'] = {'n_samples': len(assist_data)}

        # Prepare data for minutes model
        if 'minutes' in df.columns:
            minutes_data = self._prepare_minutes_data(df)
            if not minutes_data.empty:
                self.minutes_model = MinutesModel()
                self.minutes_model.fit(minutes_data)
                metrics['minutes'] = {'n_samples': len(minutes_data)}

        # Train cards model
        if 'yellow_cards' in df.columns:
            self.cards_model = CardsModel()
            self.cards_model.fit(df)
            metrics['cards'] = {'fitted': True}

        if save:
            self._save_event_models()

        return metrics

    def _prepare_goal_share_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare data for goal share model training."""
        # Calculate team goals per gameweek
        team_goals = df.groupby(['team', 'GW'])['goals_scored'].sum().reset_index()
        team_goals.columns = ['team', 'GW', 'team_goals']

        # Merge back
        result = df.merge(team_goals, on=['team', 'GW'])

        # Need position column
        if 'position' not in result.columns and 'element_type' in result.columns:
            pos_map = {1: 'GK', 2: 'DEF', 3: 'MID', 4: 'FWD'}
            result['position'] = result['element_type'].map(pos_map)

        # Filter to relevant columns
        keep_cols = ['player_id', 'team', 'position', 'goals_scored', 'team_goals',
                     'minutes', 'GW']
        available = [c for c in keep_cols if c in result.columns]

        return result[available]

    def _prepare_assist_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare data for assist share model training."""
        # Similar to goal share
        team_goals = df.groupby(['team', 'GW'])['goals_scored'].sum().reset_index()
        team_goals.columns = ['team', 'GW', 'team_goals']

        result = df.merge(team_goals, on=['team', 'GW'])

        if 'position' not in result.columns and 'element_type' in result.columns:
            pos_map = {1: 'GK', 2: 'DEF', 3: 'MID', 4: 'FWD'}
            result['position'] = result['element_type'].map(pos_map)

        return result

    def _prepare_minutes_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare data for minutes model training."""
        result = df.copy()

        # Calculate rolling averages
        if 'player_id' in result.columns:
            result = result.sort_values(['player_id', 'GW'])
            result['avg_minutes_last_5'] = result.groupby('player_id')['minutes'].transform(
                lambda x: x.rolling(5, min_periods=1).mean().shift(1)
            )
            result['minutes_std_last_5'] = result.groupby('player_id')['minutes'].transform(
                lambda x: x.rolling(5, min_periods=1).std().shift(1)
            )
            result['started_last_game'] = result.groupby('player_id')['minutes'].transform(
                lambda x: (x.shift(1) >= 60).astype(int)
            )

        result['days_since_last_game'] = 7  # Default weekly
        result['chance_of_playing'] = 100
        result['is_injured'] = 0

        return result.fillna(0)

    def _save_event_models(self):
        """Save event models to disk."""
        if self.goal_share_model and self.goal_share_model.is_fitted:
            self.goal_share_model.save(str(self.model_dir / "goal_share.pkl"))

        if self.minutes_model and self.minutes_model.is_fitted:
            joblib.dump(self.minutes_model, self.model_dir / "minutes.pkl")

        if self.cards_model:
            joblib.dump(self.cards_model, self.model_dir / "cards.pkl")

        logger.info(f"Saved event models to {self.model_dir}")

    def load_models(self) -> bool:
        """
        Load trained models from disk.

        Returns:
            True if all models loaded successfully
        """
        try:
            # Load Dixon-Coles
            dc_path = self.model_dir / "dixon_coles.pkl"
            if dc_path.exists():
                self.dixon_coles = DixonColesModel()
                self.dixon_coles.load(str(dc_path))
                logger.info("Loaded Dixon-Coles model")

            # Load goal share
            gs_path = self.model_dir / "goal_share.pkl"
            if gs_path.exists():
                self.goal_share_model = GoalShareModel()
                self.goal_share_model.load(str(gs_path))
                logger.info("Loaded goal share model")

            # Load minutes
            min_path = self.model_dir / "minutes.pkl"
            if min_path.exists():
                self.minutes_model = joblib.load(min_path)
                logger.info("Loaded minutes model")

            # Load cards
            cards_path = self.model_dir / "cards.pkl"
            if cards_path.exists():
                self.cards_model = joblib.load(cards_path)
                logger.info("Loaded cards model")

            return True

        except Exception as e:
            logger.error(f"Error loading models: {e}")
            return False


def train_cli():
    """CLI entry point for training."""
    import argparse

    parser = argparse.ArgumentParser(description='Train v2 models')
    parser.add_argument('--seasons', type=int, default=3, help='Number of seasons')
    parser.add_argument('--model-dir', type=str, default='models/v2', help='Model directory')

    args = parser.parse_args()

    trainer = ModelTrainer(model_dir=args.model_dir)
    metrics = trainer.train_all(n_seasons=args.seasons, save=True)

    print("\nTraining Metrics:")
    print("=" * 50)
    for model_name, model_metrics in metrics.items():
        print(f"\n{model_name}:")
        for k, v in model_metrics.items():
            print(f"  {k}: {v}")


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    train_cli()
