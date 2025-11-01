"""XGBoost-based scorer for FPL player predictions."""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Optional

from src.models.rule_based_scorer import RuleBasedScorer, ScoringWeights
from src.models.xgboost_predictor import XGBoostPredictor
from src.data.xgboost_features import XGBoostFeatureBuilder

logger = logging.getLogger(__name__)


class XGBoostScorer:
    """XGBoost-based scorer that integrates with the FPL scoring system."""

    def __init__(
        self,
        weights: ScoringWeights,
        model_path: str = "models/xgboost",
        blend_weight: float = 0.4
    ):
        """
        Initialize XGBoost scorer.

        Args:
            weights: Scoring weights for rule-based component
            model_path: Path to trained XGBoost models
            blend_weight: Weight for XGBoost predictions (vs rule-based)
        """
        self.weights = weights
        self.model_path = Path(model_path)
        self.blend_weight = blend_weight
        self.rule_scorer = RuleBasedScorer(weights)

        # Initialize components
        self.predictor = XGBoostPredictor()
        self.feature_builder = XGBoostFeatureBuilder()

        # Load models if available
        if self.model_path.exists():
            try:
                self.predictor.load_models(str(self.model_path))
                logger.info(f"Loaded XGBoost models from {self.model_path}")
            except Exception as e:
                logger.warning(f"Could not load XGBoost models: {e}")
                logger.warning("Will fall back to rule-based scoring")
        else:
            logger.warning(f"XGBoost model path {self.model_path} does not exist")
            logger.warning("Will fall back to rule-based scoring")

    def enhance_players_with_xgboost(self, players_df: pd.DataFrame) -> pd.DataFrame:
        """
        Enhance player dataframe with XGBoost predictions.

        Args:
            players_df: DataFrame with player data

        Returns:
            Enhanced DataFrame with XGBoost predictions
        """
        if not self.predictor.models:
            logger.warning("No XGBoost models loaded, returning original data")
            return players_df

        try:
            # Prepare data for XGBoost
            players_sorted = players_df.sort_values(['player_id', 'gameweek']).copy()

            # Create features
            features, _ = self.feature_builder.transform(players_sorted)

            # Get feature columns (exclude metadata)
            feature_cols = [col for col in features.columns
                          if col not in ['player_id', 'gameweek', 'season', 'position']]

            # Prepare feature matrix with alignment to training features
            # CRITICAL: Handle missing features that might be in live data but not training
            # or vice versa to prevent feature mismatch errors
            if self.predictor.feature_columns:
                # Get expected features from training
                expected_features = [f for f in self.predictor.feature_columns
                                    if f not in ['player_id', 'gameweek', 'season', 'position']]

                # Check for unexpected features in live data
                live_features = set(feature_cols)
                expected_features_set = set(expected_features)
                unexpected_features = live_features - expected_features_set

                if unexpected_features:
                    logger.warning(
                        f"Live data contains {len(unexpected_features)} features not in training: "
                        f"{list(unexpected_features)[:5]}... "
                        f"These will be ignored."
                    )

                # Add missing features with default values
                missing_features = []
                for feat in expected_features:
                    if feat not in features.columns:
                        missing_features.append(feat)
                        # Add reasonable defaults for missing features
                        if 'was_home' in feat:
                            features[feat] = 0.5  # Neutral home/away
                        elif 'ownership' in feat or 'differential' in feat:
                            features[feat] = 0.0  # No ownership data
                        elif 'fixture_difficulty' in feat:
                            features[feat] = 0.0  # Neutral difficulty
                        else:
                            features[feat] = 0.0  # Default to 0

                if missing_features:
                    logger.warning(
                        f"Added {len(missing_features)} missing features with defaults: "
                        f"{missing_features[:5]}..."
                    )

                # Use only the features that were present during training (in correct order)
                feature_cols = expected_features

            X = features[feature_cols].fillna(0)

            # Add predictions for each position
            players_df = players_df.copy()
            players_df['xgb_return_prob'] = 0.0
            players_df['xgb_score_prob'] = 0.0
            players_df['xgb_expected_points'] = 0.0

            for position in players_df['position'].unique():
                pos_mask = players_df['position'] == position

                # Get features for this position
                pos_features_mask = features['position'] == position
                X_pos = X[pos_features_mask]

                if len(X_pos) == 0:
                    continue

                # Predict probabilities for different targets
                predictions = {}

                # Has return (5+ points)
                if f"{position}_has_return" in self.predictor.models:
                    predictions['return'] = self.predictor.predict_proba(
                        X_pos, position, 'has_return'
                    )

                # Will score (for MID/FWD)
                if f"{position}_will_score" in self.predictor.models:
                    predictions['score'] = self.predictor.predict_proba(
                        X_pos, position, 'will_score'
                    )

                # Is haul (10+ points)
                if f"{position}_is_haul" in self.predictor.models:
                    predictions['haul'] = self.predictor.predict_proba(
                        X_pos, position, 'is_haul'
                    )

                # Clean sheet (for DEF/GK)
                if f"{position}_clean_sheet" in self.predictor.models:
                    predictions['clean_sheet'] = self.predictor.predict_proba(
                        X_pos, position, 'clean_sheet'
                    )

                # Calculate expected points based on predictions
                expected_points = self._calculate_expected_points(
                    predictions, position
                )

                # CRITICAL: Assign predictions back to original dataframe with proper index alignment
                # pos_mask is from players_df, pos_features_mask is from features (after filtering)
                # These may not align if features had rows dropped
                pos_indices = players_df[pos_mask].index
                feature_indices = features[pos_features_mask].index

                # Verify indices match
                if len(pos_indices) != len(feature_indices):
                    logger.error(
                        f"Index mismatch for {position}: {len(pos_indices)} players but "
                        f"{len(feature_indices)} feature rows. Cannot align predictions."
                    )
                    continue

                # Map predictions using feature_indices (which match X_pos row order)
                for i, feat_idx in enumerate(feature_indices):
                    # Find the player_df index that corresponds to this feature row
                    # Use player_id as the join key for safety
                    if i < len(expected_points):
                        players_df.loc[feat_idx, 'xgb_expected_points'] = expected_points[i]
                        if 'return' in predictions and i < len(predictions['return']):
                            players_df.loc[feat_idx, 'xgb_return_prob'] = predictions['return'][i]
                        if 'score' in predictions and i < len(predictions['score']):
                            players_df.loc[feat_idx, 'xgb_score_prob'] = predictions['score'][i]

            logger.info(f"Enhanced {len(players_df)} players with XGBoost predictions")

        except Exception as e:
            logger.error(f"Error enhancing with XGBoost: {e}")
            # Add default values if prediction fails
            players_df['xgb_return_prob'] = 0.0
            players_df['xgb_score_prob'] = 0.0
            players_df['xgb_expected_points'] = 0.0

        return players_df

    def _calculate_expected_points(
        self,
        predictions: dict,
        position: str
    ) -> np.ndarray:
        """
        Calculate expected points from predictions.

        Args:
            predictions: Dictionary of prediction probabilities
            position: Player position

        Returns:
            Array of expected points
        """
        # Base expected points calculation
        if 'return' in predictions:
            prob_return = predictions['return']
            prob_blank = 1 - prob_return

            # Start with basic return expectation
            expected = prob_blank * 2.0 + prob_return * 7.0

            # Adjust for hauls if available
            if 'haul' in predictions:
                prob_haul = predictions['haul']
                prob_normal_return = prob_return - prob_haul
                expected = (
                    prob_blank * 2.0 +
                    prob_normal_return * 7.0 +
                    prob_haul * 15.0
                )

            # Position-specific adjustments
            if position in ['DEF', 'GK'] and 'clean_sheet' in predictions:
                # Add clean sheet bonus
                cs_points = 4 if position == 'DEF' else 4
                expected += predictions['clean_sheet'] * cs_points

            elif position in ['MID', 'FWD'] and 'score' in predictions:
                # Add goal-scoring bonus
                goal_points = 5 if position == 'MID' else 4
                expected += predictions['score'] * goal_points

            return expected
        else:
            # Fallback to zero if no predictions
            return np.zeros(len(next(iter(predictions.values()))) if predictions else 0)

    def score_all_players(
        self,
        players_df: pd.DataFrame,
        next_gw: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Score all players using XGBoost predictions blended with rule-based scoring.

        Args:
            players_df: DataFrame with player data
            next_gw: Next gameweek number (optional)

        Returns:
            DataFrame with model_score column added
        """
        # Enhance with XGBoost predictions
        players_df = self.enhance_players_with_xgboost(players_df)

        # Check if we have XGBoost predictions
        has_xgb = 'xgb_expected_points' in players_df.columns and \
                  players_df['xgb_expected_points'].sum() > 0

        # Apply rule-based scoring (without feature-level blending to avoid double-counting)
        players_df = self.rule_scorer.score_all_players(players_df)

        if has_xgb:
            # Blend final scores only (removed feature-level blending to fix double-counting bug)
            # Previously: XGBoost was blended at feature level AND score level (~64% effective weight)
            # Now: Only score-level blending (true 40% weight as intended)
            rule_score = players_df['model_score'].copy()
            xgb_score = players_df['xgb_expected_points']

            players_df['model_score'] = (
                rule_score * (1 - self.blend_weight) +
                xgb_score * self.blend_weight
            )

            logger.info(f"Applied XGBoost blend with weight {self.blend_weight}")

        # Recalculate ranks
        players_df = self._calculate_ranks(players_df)

        # Final safety check: ensure unavailable players have zero score
        # (in case blending or other operations overwrote the zero from rule scorer)
        if "status" in players_df.columns and "model_score" in players_df.columns:
            unavailable_mask = players_df["status"].isin(['s', 'i', 'u'])
            if unavailable_mask.any():
                players_df.loc[unavailable_mask, 'model_score'] = 0.0

        return players_df

    def _calculate_ranks(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate position and overall ranks.

        Args:
            df: DataFrame with model_score column

        Returns:
            DataFrame with rank columns added
        """
        # Position rank
        df['position_rank'] = df.groupby('position')['model_score'].rank(
            ascending=False,
            method='min'
        ).astype(int)

        # Overall rank
        df['overall_rank'] = df['model_score'].rank(
            ascending=False,
            method='min'
        ).astype(int)

        return df


class HybridScorer:
    """Ensemble scorer combining multiple scoring methods including XGBoost."""

    def __init__(
        self,
        weights: ScoringWeights,
        ensemble_weights: Optional[dict] = None,
        model_paths: Optional[dict] = None
    ):
        """
        Initialize hybrid scorer.

        Args:
            weights: Scoring weights
            ensemble_weights: Weights for ensemble components
            model_paths: Paths to models
        """
        self.weights = weights

        # Default ensemble weights
        if ensemble_weights is None:
            ensemble_weights = {
                'xgboost': 0.4,
                'lstm': 0.3,
                'rule_based': 0.3
            }
        self.ensemble_weights = ensemble_weights

        # Initialize scorers
        self.scorers = {}

        # Rule-based scorer (always available)
        self.scorers['rule_based'] = RuleBasedScorer(weights)

        # XGBoost scorer
        if 'xgboost' in ensemble_weights and ensemble_weights['xgboost'] > 0:
            xgb_path = model_paths.get('xgboost', 'models/xgboost') if model_paths else 'models/xgboost'
            self.scorers['xgboost'] = XGBoostScorer(weights, model_path=xgb_path)

        # LSTM scorer (if available)
        if 'lstm' in ensemble_weights and ensemble_weights['lstm'] > 0:
            try:
                from src.models.lstm_scorer import LSTMScorer
                lstm_path = model_paths.get('lstm', 'models/lstm') if model_paths else 'models/lstm'
                self.scorers['lstm'] = LSTMScorer(weights, model_path=lstm_path)
            except ImportError:
                logger.warning("LSTM scorer not available")
                # Adjust weights
                self.ensemble_weights['lstm'] = 0
                total = sum(v for k, v in self.ensemble_weights.items() if k != 'lstm')
                for k in self.ensemble_weights:
                    if k != 'lstm':
                        self.ensemble_weights[k] /= total

    def score_all_players(
        self,
        players_df: pd.DataFrame,
        next_gw: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Score players using ensemble of methods.

        Args:
            players_df: DataFrame with player data
            next_gw: Next gameweek number

        Returns:
            DataFrame with ensemble model_score
        """
        scores = {}

        # Get scores from each component
        for name, scorer in self.scorers.items():
            if self.ensemble_weights.get(name, 0) > 0:
                df_scored = scorer.score_all_players(players_df.copy(), next_gw)
                scores[name] = df_scored['model_score']
                logger.info(f"Got scores from {name} scorer")

        # Combine scores
        players_df = players_df.copy()
        players_df['model_score'] = 0

        for name, score_series in scores.items():
            weight = self.ensemble_weights.get(name, 0)
            players_df['model_score'] += score_series * weight

        # Recalculate ranks
        players_df['position_rank'] = players_df.groupby('position')['model_score'].rank(
            ascending=False,
            method='min'
        ).astype(int)

        players_df['overall_rank'] = players_df['model_score'].rank(
            ascending=False,
            method='min'
        ).astype(int)

        logger.info(f"Applied ensemble with weights: {self.ensemble_weights}")

        return players_df