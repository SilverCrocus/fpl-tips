"""
Event Probability Models

Hierarchical models for predicting player-level events:
- GoalShareModel: P(player scored | team scored)
- AssistShareModel: P(player assisted | goal scored)
- MinutesModel: Multi-class prediction of playing time
- CardsModel: Poisson model for yellow/red cards
- SavesModel: Tiered Poisson for goalkeeper saves
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import logging
from pathlib import Path

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False
    lgb = None

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import joblib

logger = logging.getLogger(__name__)


@dataclass
class PlayerGoalShare:
    """Goal share prediction for a single player."""
    player_id: int
    player_name: str
    team: str
    position: str
    goal_share: float  # Share of team goals this player is expected to score
    xg_per_90: float
    set_piece_bonus: float


@dataclass
class MinutesPrediction:
    """Minutes prediction for a single player."""
    player_id: int
    player_name: str
    p_zero: float  # P(0 minutes)
    p_sub: float   # P(1-59 minutes)
    p_sixty_plus: float  # P(60-89 minutes)
    p_full: float  # P(90 minutes)
    expected_minutes: float


class GoalShareModel:
    """
    Hierarchical goal share model.

    Instead of predicting P(goal) directly, we predict:
    1. Team goals (from Dixon-Coles)
    2. Player's share of team goals (this model)

    This ensures player predictions sum to team total.
    """

    def __init__(self, model_type: str = "lightgbm"):
        """
        Initialize goal share model.

        Args:
            model_type: "lightgbm" or "logistic"
        """
        self.model_type = model_type
        self.models: Dict[str, object] = {}  # Position-specific models
        self.is_fitted = False

        # Feature columns used for prediction
        self.feature_cols = [
            'xg_per_90',
            'shots_per_90',
            'xg_per_shot',
            'minutes_share',
            'set_piece_taker',
            'penalty_taker',
            'is_forward',
            'is_midfielder',
            'form_goals_last_5',
            'home_game',
        ]

    def _create_features(self, player_data: pd.DataFrame) -> pd.DataFrame:
        """Create feature matrix for goal share prediction."""
        features = pd.DataFrame()

        # xG features
        features['xg_per_90'] = player_data.get('xg_per_90', 0)
        features['shots_per_90'] = player_data.get('shots_per_90', 0)
        features['xg_per_shot'] = player_data['xg_per_90'] / (player_data['shots_per_90'] + 0.1)

        # Minutes share within team
        features['minutes_share'] = player_data.get('minutes_share', 0)

        # Set piece flags
        features['set_piece_taker'] = player_data.get('set_piece_taker', 0)
        features['penalty_taker'] = player_data.get('penalty_taker', 0)

        # Position flags
        features['is_forward'] = (player_data['position'] == 'FWD').astype(int)
        features['is_midfielder'] = (player_data['position'] == 'MID').astype(int)

        # Recent form
        features['form_goals_last_5'] = player_data.get('goals_last_5', 0)

        # Home/away
        features['home_game'] = player_data.get('is_home', 0.5)

        return features.fillna(0)

    def fit(self, historical_data: pd.DataFrame) -> "GoalShareModel":
        """
        Fit goal share models using historical data.

        Args:
            historical_data: DataFrame with player-gameweek data including:
                - player_id, team, position
                - goals_scored (target)
                - team_goals (total goals by team that GW)
                - xg_per_90, shots_per_90, etc.

        Returns:
            Self for chaining
        """
        logger.info(f"Fitting GoalShareModel on {len(historical_data)} records")

        # Calculate goal share (target)
        historical_data = historical_data.copy()
        historical_data['goal_share'] = historical_data['goals_scored'] / (
            historical_data['team_goals'].clip(lower=1)
        )

        # Create features
        X = self._create_features(historical_data)

        # Train separate models for attackers and others
        for position_group in ['attacker', 'other']:
            if position_group == 'attacker':
                mask = historical_data['position'].isin(['FWD', 'MID'])
            else:
                mask = historical_data['position'].isin(['DEF', 'GK'])

            X_group = X[mask]
            y_group = historical_data.loc[mask, 'goal_share'].values

            if len(X_group) < 100:
                logger.warning(f"Insufficient data for {position_group}, skipping")
                continue

            if self.model_type == "lightgbm" and HAS_LIGHTGBM:
                model = lgb.LGBMRegressor(
                    n_estimators=100,
                    max_depth=5,
                    learning_rate=0.1,
                    min_child_samples=50,
                    verbose=-1,
                )
            else:
                # Fallback to simple model
                from sklearn.ensemble import GradientBoostingRegressor
                model = GradientBoostingRegressor(
                    n_estimators=100,
                    max_depth=5,
                    learning_rate=0.1,
                )

            model.fit(X_group, y_group)
            self.models[position_group] = model

            logger.info(f"Trained {position_group} model on {len(X_group)} samples")

        self.is_fitted = True
        return self

    def predict_shares(
        self,
        players: pd.DataFrame,
        team: str,
    ) -> Dict[int, float]:
        """
        Predict goal shares for players on a team.

        Args:
            players: DataFrame with player features
            team: Team name to predict for

        Returns:
            Dict mapping player_id to goal share
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")

        team_players = players[players['team'] == team].copy()

        if len(team_players) == 0:
            return {}

        X = self._create_features(team_players)
        shares = {}

        for idx, row in team_players.iterrows():
            position = row['position']
            group = 'attacker' if position in ['FWD', 'MID'] else 'other'

            if group in self.models:
                share = self.models[group].predict(X.loc[[idx]])[0]
            else:
                # Fallback: use xG-based estimate
                share = row.get('xg_per_90', 0.1) / 2.0

            shares[row['player_id']] = max(0, share)

        # Normalize to sum to 1 (approximately)
        total = sum(shares.values())
        if total > 0:
            shares = {k: v / total for k, v in shares.items()}

        return shares

    def save(self, path: str):
        """Save model to disk."""
        joblib.dump({
            'models': self.models,
            'feature_cols': self.feature_cols,
            'model_type': self.model_type,
        }, path)

    def load(self, path: str) -> "GoalShareModel":
        """Load model from disk."""
        data = joblib.load(path)
        self.models = data['models']
        self.feature_cols = data['feature_cols']
        self.model_type = data['model_type']
        self.is_fitted = True
        return self


class AssistShareModel:
    """
    Model for predicting assist shares.

    Similar to GoalShareModel but for assists.
    Key difference: ~15% of goals have no assist.
    """

    def __init__(self):
        self.model = None
        self.is_fitted = False
        self.no_assist_rate = 0.15  # ~15% of goals have no assist

    def fit(self, historical_data: pd.DataFrame) -> "AssistShareModel":
        """Fit assist share model."""
        logger.info(f"Fitting AssistShareModel on {len(historical_data)} records")

        # Similar structure to GoalShareModel
        historical_data = historical_data.copy()
        historical_data['assist_share'] = historical_data['assists'] / (
            historical_data['team_goals'].clip(lower=1) * (1 - self.no_assist_rate)
        )

        # Simple model: use xA-based share
        self.is_fitted = True
        return self

    def predict_shares(
        self,
        players: pd.DataFrame,
        team: str,
        goal_scorer_id: Optional[int] = None,
    ) -> Dict[int, float]:
        """
        Predict assist shares for a team.

        Args:
            players: Player features
            team: Team name
            goal_scorer_id: If provided, exclude this player (can't assist yourself)

        Returns:
            Dict mapping player_id to assist probability
        """
        team_players = players[players['team'] == team].copy()

        if len(team_players) == 0:
            return {}

        shares = {}
        for _, row in team_players.iterrows():
            player_id = row['player_id']

            # Can't assist yourself
            if player_id == goal_scorer_id:
                shares[player_id] = 0
                continue

            # Use xA as primary signal
            xa = row.get('xa_per_90', row.get('expected_assists_per_90', 0.1))
            creativity = row.get('creativity', 50) / 100
            set_piece = row.get('set_piece_taker', 0)

            share = xa + (creativity * 0.1) + (set_piece * 0.05)
            shares[player_id] = max(0, share)

        # Normalize
        total = sum(shares.values())
        if total > 0:
            shares = {k: v / total for k, v in shares.items()}

        return shares


class MinutesModel:
    """
    Multi-class model for predicting playing time.

    Classes:
    - 0: No minutes (benched/unused sub)
    - 1: 1-59 minutes (sub appearance)
    - 2: 60-89 minutes (starter, subbed off)
    - 3: 90 minutes (full game)

    The 60-minute threshold is critical for FPL (CS + appearance points).
    """

    # Manager rotation coefficients
    MANAGER_ROTATION = {
        'Guardiola': 0.85,  # Heavy rotation
        'Arteta': 0.95,
        'Slot': 1.0,
        'Maresca': 0.92,
        'Postecoglou': 0.95,
        'Howe': 1.0,
        'Dyche': 1.05,  # Very predictable
        'default': 1.0,
    }

    def __init__(self):
        self.model = None
        self.is_fitted = False
        self.label_encoder = LabelEncoder()

    def _get_manager_coef(self, manager: str) -> float:
        """Get rotation coefficient for manager."""
        for name, coef in self.MANAGER_ROTATION.items():
            if name.lower() in manager.lower():
                return coef
        return self.MANAGER_ROTATION['default']

    def _categorize_minutes(self, minutes: int) -> int:
        """Convert minutes to category."""
        if minutes == 0:
            return 0
        elif minutes < 60:
            return 1
        elif minutes < 90:
            return 2
        else:
            return 3

    def fit(self, historical_data: pd.DataFrame) -> "MinutesModel":
        """
        Fit minutes prediction model.

        Args:
            historical_data: DataFrame with player-gameweek data
        """
        logger.info(f"Fitting MinutesModel on {len(historical_data)} records")

        historical_data = historical_data.copy()
        historical_data['minutes_category'] = historical_data['minutes'].apply(
            self._categorize_minutes
        )

        # Features
        feature_cols = [
            'avg_minutes_last_5',
            'minutes_std_last_5',
            'started_last_game',
            'days_since_last_game',
            'chance_of_playing',
            'is_injured',
        ]

        # Simple model for now - can upgrade to LightGBM
        X = historical_data[feature_cols].fillna(0)
        y = historical_data['minutes_category']

        self.model = LogisticRegression(
            multi_class='multinomial',
            max_iter=500,
        )
        self.model.fit(X, y)

        self.feature_cols = feature_cols
        self.is_fitted = True

        return self

    def predict(
        self,
        player_data: pd.DataFrame,
        manager: str = "default",
    ) -> List[MinutesPrediction]:
        """
        Predict minutes for players.

        Args:
            player_data: Player features
            manager: Manager name for rotation adjustment

        Returns:
            List of MinutesPrediction objects
        """
        predictions = []
        rotation_coef = self._get_manager_coef(manager)

        for _, row in player_data.iterrows():
            # Get base probabilities from model or heuristics
            if self.is_fitted and self.model is not None:
                features = row[self.feature_cols].values.reshape(1, -1)
                probs = self.model.predict_proba(features)[0]
            else:
                # Fallback heuristic based on recent minutes
                avg_mins = row.get('avg_minutes_last_5', 60)
                if avg_mins >= 85:
                    probs = [0.05, 0.05, 0.15, 0.75]
                elif avg_mins >= 60:
                    probs = [0.1, 0.15, 0.35, 0.4]
                elif avg_mins >= 30:
                    probs = [0.3, 0.35, 0.25, 0.1]
                else:
                    probs = [0.6, 0.25, 0.1, 0.05]

            # Apply rotation coefficient (shifts probability toward lower minutes)
            if rotation_coef < 1:
                # More rotation: increase p_zero and p_sub
                shift = 1 - rotation_coef
                probs[0] += shift * 0.1
                probs[1] += shift * 0.05
                probs[2] -= shift * 0.05
                probs[3] -= shift * 0.1
            elif rotation_coef > 1:
                # Less rotation: increase p_full
                shift = rotation_coef - 1
                probs[3] += shift * 0.1
                probs[2] += shift * 0.05
                probs[1] -= shift * 0.05
                probs[0] -= shift * 0.1

            # Normalize
            probs = np.clip(probs, 0, 1)
            probs = probs / probs.sum()

            # Calculate expected minutes
            # Using midpoints: 0, 30, 75, 90
            expected = probs[0] * 0 + probs[1] * 30 + probs[2] * 75 + probs[3] * 90

            predictions.append(MinutesPrediction(
                player_id=row.get('player_id', 0),
                player_name=row.get('player_name', row.get('web_name', 'Unknown')),
                p_zero=probs[0],
                p_sub=probs[1],
                p_sixty_plus=probs[2],
                p_full=probs[3],
                expected_minutes=expected,
            ))

        return predictions


class CardsModel:
    """
    Poisson model for predicting yellow/red cards.

    Key insight: Can get 2 yellows = red, so model as count not binary.
    """

    def __init__(self):
        self.player_card_rates: Dict[int, float] = {}
        self.position_rates = {
            'GK': 0.02,
            'DEF': 0.12,
            'MID': 0.10,
            'FWD': 0.08,
        }
        self.referee_multipliers: Dict[str, float] = {}

    def fit(self, historical_data: pd.DataFrame) -> "CardsModel":
        """Fit card rates from historical data."""
        # Calculate per-player card rates
        player_stats = historical_data.groupby('player_id').agg({
            'yellow_cards': 'sum',
            'red_cards': 'sum',
            'minutes': 'sum',
        })

        player_stats['card_rate_per_90'] = (
            (player_stats['yellow_cards'] + player_stats['red_cards'] * 2) /
            (player_stats['minutes'] / 90 + 0.1)
        )

        self.player_card_rates = player_stats['card_rate_per_90'].to_dict()

        return self

    def predict_cards(
        self,
        player_id: int,
        position: str,
        minutes: float,
        referee: Optional[str] = None,
    ) -> Tuple[float, float]:
        """
        Predict probability of yellow and red cards.

        Returns:
            Tuple of (p_yellow, p_red)
        """
        # Get base rate
        if player_id in self.player_card_rates:
            base_rate = self.player_card_rates[player_id]
        else:
            base_rate = self.position_rates.get(position, 0.1)

        # Adjust for minutes
        rate = base_rate * (minutes / 90)

        # Adjust for referee
        if referee and referee in self.referee_multipliers:
            rate *= self.referee_multipliers[referee]

        # Poisson probability of at least 1 card
        p_yellow = 1 - np.exp(-rate)
        p_red = 1 - np.exp(-rate * 0.05)  # Reds are ~5% of yellows

        return p_yellow, p_red


class SavesModel:
    """
    Tiered Poisson model for goalkeeper saves.

    FPL awards 1 point per 3 saves, so we need:
    - P(saves >= 3)
    - P(saves >= 6)
    - P(saves >= 9)
    """

    def __init__(self):
        self.is_fitted = False

    def predict_saves(
        self,
        opponent_xg: float,
        opponent_shots: float,
        gk_save_percentage: float = 0.70,
    ) -> Dict[str, float]:
        """
        Predict save probabilities.

        Args:
            opponent_xg: Expected goals from opponent
            opponent_shots: Expected shots on target from opponent
            gk_save_percentage: Goalkeeper's historical save rate

        Returns:
            Dict with save threshold probabilities
        """
        # Expected saves = shots on target that don't become goals
        # SoT ≈ shots * 0.35, Saves ≈ SoT - goals
        expected_sot = opponent_shots * 0.35 if opponent_shots > 0 else opponent_xg * 3
        expected_saves = expected_sot * gk_save_percentage

        # Poisson probabilities for save thresholds
        from scipy.stats import poisson

        return {
            'expected_saves': expected_saves,
            'p_3_plus': 1 - poisson.cdf(2, expected_saves),
            'p_6_plus': 1 - poisson.cdf(5, expected_saves),
            'p_9_plus': 1 - poisson.cdf(8, expected_saves),
        }
