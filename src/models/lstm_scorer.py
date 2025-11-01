"""
LSTM Scorer Interface
Integrates LSTM component predictions with the existing RuleBasedScorer
"""

import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict
import torch

from src.models.lstm_predictor import LSTMPredictor, ComponentLSTM, PositionSpecificLSTM
from src.models.rule_based_scorer import RuleBasedScorer, ScoringWeights
from src.data.sequence_builder import FPLSequenceBuilder
from src.data.name_matcher import PlayerNameMatcher

logger = logging.getLogger(__name__)


class LSTMScorer:
    """
    LSTM-based scorer that predicts components and uses RuleBasedScorer for final scores.
    """

    def __init__(
        self,
        weights: ScoringWeights,
        lstm_model_path: Optional[str] = None,
        use_position_specific: bool = True,
        sequence_length: int = 5,
        device: str = 'cpu'
    ):
        """
        Initialize LSTM scorer.

        Args:
            weights: Scoring weights for rule-based scorer
            lstm_model_path: Path to trained LSTM model(s)
            use_position_specific: Whether to use position-specific models
            sequence_length: Length of sequences for LSTM
            device: Device to run model on
        """
        self.rule_scorer = RuleBasedScorer(weights)
        self.sequence_builder = FPLSequenceBuilder(sequence_length=sequence_length)
        self.sequence_length = sequence_length
        self.device = device
        self.use_position_specific = use_position_specific

        # Load LSTM model(s)
        if lstm_model_path:
            self.load_models(lstm_model_path)
        else:
            logger.warning("No LSTM model path provided, using random initialization")
            if use_position_specific:
                self.lstm_models = PositionSpecificLSTM(device=device)
            else:
                self.lstm_predictor = LSTMPredictor(device=device)

    def load_models(self, model_path: str):
        """Load trained LSTM models."""
        model_path = Path(model_path)

        if self.use_position_specific:
            # Load position-specific models
            self.lstm_models = PositionSpecificLSTM(device=self.device)

            for position in ['GK', 'DEF', 'MID', 'FWD']:
                pos_model_path = model_path / f"lstm_{position.lower()}.pt"
                if pos_model_path.exists():
                    predictor = LSTMPredictor(device=self.device)
                    predictor.load_model(str(pos_model_path))
                    self.lstm_models.models[position] = predictor
                    logger.info(f"Loaded {position} model from {pos_model_path}")
                else:
                    logger.warning(f"No model found for {position} at {pos_model_path}")
        else:
            # Load single model
            single_model_path = model_path / "lstm_single.pt"
            if single_model_path.exists():
                self.lstm_predictor = LSTMPredictor(device=self.device)
                self.lstm_predictor.load_model(str(single_model_path))
                logger.info(f"Loaded single model from {single_model_path}")
            else:
                logger.warning(f"No model found at {single_model_path}")

    def get_player_sequence(
        self,
        player_name: str,
        historical_df: pd.DataFrame
    ) -> Optional[np.ndarray]:
        """
        Get the most recent sequence for a player.

        Args:
            player_name: Name of the player
            historical_df: Historical data DataFrame

        Returns:
            Sequence array or None if not enough history
        """
        # Try exact match first
        player_data = historical_df[historical_df['name'] == player_name]

        # If no exact match, try mapped name
        if player_data.empty and hasattr(self, 'name_mapping'):
            historical_name = self.name_mapping.get(player_name)
            if historical_name:
                player_data = historical_df[historical_df['name'] == historical_name]
                if not player_data.empty:
                    logger.debug(f"Matched '{player_name}' to '{historical_name}'")

        if len(player_data) < self.sequence_length:
            return None

        # Get the most recent sequence
        player_data = player_data.sort_values(['season_numeric', 'gameweek'])
        recent_data = player_data.tail(self.sequence_length)

        # Add time features
        recent_data = self.sequence_builder.calculate_time_features(recent_data)
        recent_data = self.sequence_builder.handle_missing_data(recent_data)

        # Get position encoding
        position = recent_data['position'].iloc[0]
        position_encoded = self.sequence_builder.position_map.get(position, 0)

        # Build sequence features
        sequence = []
        for _, row in recent_data.iterrows():
            features = [
                row['goals_scored'],
                row['assists'],
                row['points'],
                row['bonus'],
                row['creativity'],
                row['influence'],
                row['threat'],
                row['ict_index'],
                row['minutes_played'] / 90.0,
                row['clean_sheets'],
                row['value'],
                row['selected'] / 1000000,
                row['was_home'],
                row['player_status'] / 3.0,
                row['weeks_since_play'] / 10.0,
                row['played'],
                position_encoded / 3.0
            ]
            sequence.append(features)

        return np.array(sequence, dtype=np.float32)

    def create_name_mapping(
        self,
        current_players_df: pd.DataFrame,
        historical_df: pd.DataFrame
    ) -> Dict[str, str]:
        """
        Create mapping between current FPL names and historical names.

        Args:
            current_players_df: Current player data
            historical_df: Historical data

        Returns:
            Dictionary mapping current names to historical names
        """
        matcher = PlayerNameMatcher()
        name_mapping = {}
        historical_names = historical_df['name'].unique()

        for current_name in current_players_df['player_name'].unique():
            # Skip if already have exact match
            if current_name in historical_names:
                name_mapping[current_name] = current_name
                continue

            best_match = None
            best_score = 0

            # Try to match based on last name and fuzzy matching
            current_norm = matcher.normalize_name(current_name)

            for hist_name in historical_names:
                # Quick check: if current name is likely a shortened version
                if ' ' in hist_name:
                    # Check if last name matches
                    hist_parts = hist_name.split()
                    last_name = hist_parts[-1]

                    # Check various patterns
                    # Pattern 1: "Haaland" matches "Erling Haaland"
                    if current_name.lower() == last_name.lower():
                        best_match = hist_name
                        best_score = 1.0
                        break

                    # Pattern 2: "M.Salah" matches "Mohamed Salah"
                    if '.' in current_name:
                        current_parts = current_name.split('.')
                        if len(current_parts) == 2:
                            initial = current_parts[0]
                            surname = current_parts[1]
                            if (hist_parts[0].lower().startswith(initial.lower()) and
                                surname.lower() == last_name.lower()):
                                best_match = hist_name
                                best_score = 1.0
                                break

                # Fuzzy matching as fallback
                hist_norm = matcher.normalize_name(hist_name)
                score = matcher.calculate_similarity(current_norm, hist_norm)

                if score > best_score:
                    best_score = score
                    best_match = hist_name

            # Accept match if confidence is high enough
            if best_score >= 0.7:
                name_mapping[current_name] = best_match
                logger.debug(f"Mapped '{current_name}' to '{best_match}' (score: {best_score:.2f})")

        return name_mapping

    def predict_components(
        self,
        players_df: pd.DataFrame,
        historical_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Predict components for all players using LSTM.

        Args:
            players_df: Current player data
            historical_df: Historical data for sequences

        Returns:
            DataFrame with LSTM predictions added
        """
        players_df = players_df.copy()

        # Create name mapping if not exists
        if not hasattr(self, 'name_mapping'):
            self.name_mapping = self.create_name_mapping(players_df, historical_df)
            logger.info(f"Created name mapping for {len(self.name_mapping)} players")

        # Initialize prediction columns
        players_df['lstm_xG'] = 0.0
        players_df['lstm_xA'] = 0.0
        players_df['lstm_xCS'] = 0.0
        players_df['lstm_minutes'] = 0.0
        players_df['has_lstm_prediction'] = False

        for idx, row in players_df.iterrows():
            player_name = row['player_name']

            # Get sequence for this player
            sequence = self.get_player_sequence(player_name, historical_df)

            if sequence is None:
                logger.debug(f"No sequence available for {player_name}")
                continue

            # Make prediction
            try:
                if self.use_position_specific:
                    position = row['position']
                    if position in self.lstm_models.models:
                        predictions = self.lstm_models.models[position].predict(
                            sequence.reshape(1, *sequence.shape)
                        )[0]
                    else:
                        continue
                else:
                    predictions = self.lstm_predictor.predict(
                        sequence.reshape(1, *sequence.shape)
                    )[0]

                # Store predictions
                players_df.at[idx, 'lstm_xG'] = predictions[0]
                players_df.at[idx, 'lstm_xA'] = predictions[1]
                players_df.at[idx, 'lstm_xCS'] = predictions[2]
                players_df.at[idx, 'lstm_minutes'] = predictions[3] * 90  # Denormalize
                players_df.at[idx, 'has_lstm_prediction'] = True

            except Exception as e:
                logger.warning(f"Failed to predict for {player_name}: {e}")

        # Log prediction statistics
        n_predicted = players_df['has_lstm_prediction'].sum()
        logger.info(f"Generated LSTM predictions for {n_predicted}/{len(players_df)} players")

        return players_df

    def enhance_players_with_lstm(
        self,
        players_df: pd.DataFrame,
        historical_df: pd.DataFrame,
        blend_weight: float = 0.5
    ) -> pd.DataFrame:
        """
        Enhance player DataFrame with LSTM predictions.

        Args:
            players_df: Current player data
            historical_df: Historical data for sequences
            blend_weight: Weight for LSTM predictions (0=rule-based only, 1=LSTM only)

        Returns:
            Enhanced DataFrame
        """
        # Get LSTM predictions
        players_df = self.predict_components(players_df, historical_df)

        # Blend LSTM predictions with existing features
        for idx, row in players_df.iterrows():
            if row['has_lstm_prediction']:
                # For expected goals: Use per-90 version or convert season total to per-game
                if 'expected_goals_per_90' in players_df.columns:
                    # Use per-90 version for consistent scaling
                    original_xg_per_90 = row.get('expected_goals_per_90', 0)
                    players_df.at[idx, 'expected_goals_per_90'] = (
                        blend_weight * row['lstm_xG'] +
                        (1 - blend_weight) * original_xg_per_90
                    )
                elif 'expected_goals' in players_df.columns:
                    # Convert season total to per-game before blending
                    minutes = row.get('minutes', 0)
                    games_played = max(1, minutes / 90) if minutes > 0 else 1
                    original_xg_per_game = row.get('expected_goals', 0) / games_played
                    # Blend per-game values
                    blended_per_game = (
                        blend_weight * row['lstm_xG'] +
                        (1 - blend_weight) * original_xg_per_game
                    )
                    # Store as per-90 for scoring consistency
                    players_df.at[idx, 'expected_goals_per_90'] = blended_per_game
                    # Keep season total for reference but don't use in scoring
                    players_df.at[idx, 'expected_goals'] = row.get('expected_goals', 0)
                else:
                    players_df.at[idx, 'expected_goals_per_90'] = row['lstm_xG']

                # For expected assists: Use per-90 version or convert season total to per-game
                if 'expected_assists_per_90' in players_df.columns:
                    # Use per-90 version for consistent scaling
                    original_xa_per_90 = row.get('expected_assists_per_90', 0)
                    players_df.at[idx, 'expected_assists_per_90'] = (
                        blend_weight * row['lstm_xA'] +
                        (1 - blend_weight) * original_xa_per_90
                    )
                elif 'expected_assists' in players_df.columns:
                    # Convert season total to per-game before blending
                    minutes = row.get('minutes', 0)
                    games_played = max(1, minutes / 90) if minutes > 0 else 1
                    original_xa_per_game = row.get('expected_assists', 0) / games_played
                    # Blend per-game values
                    blended_per_game = (
                        blend_weight * row['lstm_xA'] +
                        (1 - blend_weight) * original_xa_per_game
                    )
                    # Store as per-90 for scoring consistency
                    players_df.at[idx, 'expected_assists_per_90'] = blended_per_game
                    # Keep season total for reference but don't use in scoring
                    players_df.at[idx, 'expected_assists'] = row.get('expected_assists', 0)
                else:
                    players_df.at[idx, 'expected_assists_per_90'] = row['lstm_xA']

                # Add clean sheet probability for defenders/GK
                if row['position'] in ['GK', 'DEF']:
                    if 'prob_clean_sheet' in players_df.columns:
                        original_cs = row.get('prob_clean_sheet', 0)
                        players_df.at[idx, 'prob_clean_sheet'] = (
                            blend_weight * row['lstm_xCS'] +
                            (1 - blend_weight) * original_cs
                        )
                    else:
                        players_df.at[idx, 'prob_clean_sheet'] = row['lstm_xCS']

                # Update playing probability based on predicted minutes
                predicted_play_prob = min(row['lstm_minutes'] / 60, 1.0)  # 60+ mins = likely to play
                if 'chance_of_playing_next_round' in players_df.columns:
                    original_prob = row.get('chance_of_playing_next_round')
                    if original_prob is not None:
                        original_prob = original_prob / 100
                    else:
                        original_prob = 1.0  # Default to 100% if not specified
                    players_df.at[idx, 'chance_of_playing_next_round'] = (
                        blend_weight * predicted_play_prob * 100 +
                        (1 - blend_weight) * original_prob * 100
                    )

        return players_df

    def score_all_players(
        self,
        players_df: pd.DataFrame,
        historical_df: Optional[pd.DataFrame] = None,
        blend_weight: float = 0.5
    ) -> pd.DataFrame:
        """
        Score all players using LSTM predictions fed through rule-based scorer.

        Args:
            players_df: Current player data
            historical_df: Historical data for sequences
            blend_weight: Weight for LSTM predictions

        Returns:
            DataFrame with model_score column added
        """
        # Load historical data if not provided
        if historical_df is None:
            csv_path = "data/FPL Player Stats(2016-2024).csv"
            if Path(csv_path).exists():
                logger.info("Loading historical data for LSTM predictions...")
                historical_df = self.sequence_builder.load_historical_data(csv_path)
            else:
                logger.warning(f"Historical data not found at {csv_path}, using rule-based only")
                return self.rule_scorer.score_all_players(players_df)

        # Enhance with LSTM predictions
        enhanced_df = self.enhance_players_with_lstm(
            players_df, historical_df, blend_weight
        )

        # Use rule-based scorer with enhanced features
        scored_df = self.rule_scorer.score_all_players(enhanced_df)

        # Add LSTM metadata
        if 'has_lstm_prediction' in enhanced_df.columns:
            scored_df['has_lstm_prediction'] = enhanced_df['has_lstm_prediction']

        return scored_df


class HybridScorer:
    """
    Hybrid scorer that combines LSTM, XGBoost (if available), and rule-based scoring.
    """

    def __init__(
        self,
        weights: ScoringWeights,
        lstm_model_path: Optional[str] = None,
        ensemble_weights: Optional[Dict[str, float]] = None
    ):
        """
        Initialize hybrid scorer.

        Args:
            weights: Scoring weights for rule-based scorer
            lstm_model_path: Path to trained LSTM models
            ensemble_weights: Weights for ensemble (lstm, xgboost, rule_based)
        """
        self.rule_scorer = RuleBasedScorer(weights)
        self.lstm_scorer = LSTMScorer(weights, lstm_model_path) if lstm_model_path else None

        # Default ensemble weights
        self.ensemble_weights = ensemble_weights or {
            'lstm': 0.4,
            'rule_based': 0.6
        }

        if not self.lstm_scorer:
            logger.warning("No LSTM model available, using rule-based only")
            self.ensemble_weights = {'rule_based': 1.0}

    def score_all_players(
        self,
        players_df: pd.DataFrame,
        historical_df: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Score players using ensemble of models.

        Args:
            players_df: Current player data
            historical_df: Historical data for LSTM

        Returns:
            DataFrame with ensemble model_score
        """
        # Get rule-based scores
        rule_df = self.rule_scorer.score_all_players(players_df.copy())
        rule_scores = rule_df['model_score'].values

        # Initialize ensemble scores
        ensemble_scores = self.ensemble_weights.get('rule_based', 0) * rule_scores

        # Add LSTM scores if available
        if self.lstm_scorer and self.ensemble_weights.get('lstm', 0) > 0:
            lstm_df = self.lstm_scorer.score_all_players(
                players_df.copy(),
                historical_df
            )
            lstm_scores = lstm_df['model_score'].values
            ensemble_scores += self.ensemble_weights['lstm'] * lstm_scores

            # Copy LSTM metadata
            if 'has_lstm_prediction' in lstm_df.columns:
                rule_df['has_lstm_prediction'] = lstm_df['has_lstm_prediction']

        # Update scores
        rule_df['model_score'] = ensemble_scores

        # Recalculate ranks
        rule_df['position_rank'] = rule_df.groupby('position')['model_score'].rank(
            ascending=False, method='dense'
        )
        rule_df['overall_rank'] = rule_df['model_score'].rank(
            ascending=False, method='dense'
        )

        # Sort by score
        rule_df = rule_df.sort_values('model_score', ascending=False)

        logger.info(f"Scored {len(rule_df)} players using hybrid ensemble")

        return rule_df