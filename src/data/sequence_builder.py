"""
Build sequences for LSTM from historical FPL data.
Handles missing data properly: zero-fill performance metrics, forward-fill static features.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class FPLSequenceBuilder:
    """Build player sequences for LSTM prediction."""

    def __init__(self, sequence_length: int = 5, min_games_threshold: int = 10):
        """
        Initialize sequence builder.

        Args:
            sequence_length: Number of gameweeks to use in each sequence
            min_games_threshold: Minimum games required to include a player
        """
        self.sequence_length = sequence_length
        self.min_games_threshold = min_games_threshold
        self.mask_value = -999  # For missing contextual features

        # Define feature groups
        self.performance_features = [
            'goals_scored', 'assists', 'points', 'bonus',
            'creativity', 'influence', 'threat', 'ict_index',
            'bps', 'penalties_missed', 'own_goals'
        ]

        self.static_features = [
            'value', 'selected'  # Price and ownership
        ]

        self.contextual_features = [
            'was_home', 'clean_sheets', 'goals_conceded',
            'saves', 'yellow_cards', 'red_cards'
        ]

        # Position encoding
        self.position_map = {'GK': 0, 'DEF': 1, 'MID': 2, 'FWD': 3}

    def load_historical_data(self, csv_path: str) -> pd.DataFrame:
        """Load and preprocess historical FPL data."""
        logger.info(f"Loading historical data from {csv_path}")
        df = pd.read_csv(csv_path)

        # Convert season to numeric for sorting
        df['season_numeric'] = df['season'].apply(
            lambda x: int(x.split('/')[0])
        )

        # Sort by player, season, and gameweek
        df = df.sort_values(['name', 'season_numeric', 'gameweek'])

        logger.info(f"Loaded {len(df)} records for {df['name'].nunique()} players")
        return df

    def get_player_status(self, row: pd.Series) -> int:
        """
        Determine player status for a gameweek.

        Returns:
            0: played_full (60+ minutes)
            1: played_partial (1-59 minutes)
            2: benched (0 minutes but selected > 0)
            3: not_in_squad (0 minutes and low selection)
        """
        minutes = row['minutes_played']

        if minutes >= 60:
            return 0  # played_full
        elif minutes > 0:
            return 1  # played_partial
        elif row['selected'] > 1000:  # Likely benched if owned by many
            return 2  # benched
        else:
            return 3  # not_in_squad (injured/suspended/not selected)

    def calculate_time_features(self, player_df: pd.DataFrame) -> pd.DataFrame:
        """Add time-related features to player data."""
        player_df = player_df.copy()

        # Add player status
        player_df['player_status'] = player_df.apply(
            self.get_player_status, axis=1
        )

        # Calculate weeks since last game
        played_mask = player_df['minutes_played'] > 0
        player_df['weeks_since_play'] = 0

        last_play_idx = None
        for idx, played in zip(player_df.index, played_mask):
            if played:
                last_play_idx = idx
            elif last_play_idx is not None:
                # Calculate gameweek difference
                current_gw = player_df.loc[idx, 'gameweek']
                last_gw = player_df.loc[last_play_idx, 'gameweek']

                # Account for season changes
                if player_df.loc[idx, 'season'] != player_df.loc[last_play_idx, 'season']:
                    # Reset counter for new season
                    player_df.loc[idx, 'weeks_since_play'] = 40
                else:
                    player_df.loc[idx, 'weeks_since_play'] = current_gw - last_gw

        # Binary indicator for played/not played
        player_df['played'] = (player_df['minutes_played'] > 0).astype(int)

        return player_df

    def handle_missing_data(self, player_df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing data according to feature type.

        - Performance features: Zero when not playing
        - Static features: Forward fill
        - Contextual features: Mask when not playing
        """
        player_df = player_df.copy()

        # Mask for when player didn't play
        not_played_mask = player_df['minutes_played'] == 0

        # Zero-fill performance metrics when not playing
        for feat in self.performance_features:
            if feat in player_df.columns:
                player_df.loc[not_played_mask, feat] = 0

        # Forward-fill static features
        for feat in self.static_features:
            if feat in player_df.columns:
                player_df[feat] = player_df[feat].fillna(method='ffill')
                # Fill any remaining NaN at start with column mean
                player_df[feat] = player_df[feat].fillna(player_df[feat].mean())

        # Mask contextual features when not playing
        for feat in self.contextual_features:
            if feat in player_df.columns:
                # Special handling for goalkeeper-specific features
                if feat in ['saves', 'goals_conceded'] and player_df['position'].iloc[0] != 'GK':
                    player_df[feat] = 0
                else:
                    player_df.loc[not_played_mask, feat] = self.mask_value

        return player_df

    def create_sequences(
        self,
        df: pd.DataFrame,
        target_season: Optional[str] = None
    ) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
        """
        Create sequences for all players.

        Args:
            df: Full historical dataframe
            target_season: If specified, only create sequences for this season

        Returns:
            X: Input sequences (n_samples, sequence_length, n_features)
            y: Target values (n_samples, 4) - [xG, xA, xCS_prob, minutes]
            metadata: List of dicts with player info for each sequence
        """
        sequences = []
        targets = []
        metadata = []

        # Get unique players
        players = df['name'].unique()

        for player in players:
            player_df = df[df['name'] == player].copy()

            # Skip players with too few games
            if len(player_df) < self.min_games_threshold:
                continue

            # Add time features
            player_df = self.calculate_time_features(player_df)

            # Handle missing data
            player_df = self.handle_missing_data(player_df)

            # Get position encoding
            position = player_df['position'].iloc[0]
            position_encoded = self.position_map.get(position, 0)

            # Create sequences for this player
            for i in range(len(player_df) - self.sequence_length):
                # Skip if target season specified and doesn't match
                if target_season:
                    target_idx = i + self.sequence_length
                    if player_df.iloc[target_idx]['season'] != target_season:
                        continue

                # Extract sequence
                sequence_data = []
                for j in range(self.sequence_length):
                    idx = i + j

                    # Collect features
                    features = [
                        player_df.iloc[idx]['goals_scored'],
                        player_df.iloc[idx]['assists'],
                        player_df.iloc[idx]['points'],
                        player_df.iloc[idx]['bonus'],
                        player_df.iloc[idx]['creativity'],
                        player_df.iloc[idx]['influence'],
                        player_df.iloc[idx]['threat'],
                        player_df.iloc[idx]['ict_index'],
                        player_df.iloc[idx]['minutes_played'] / 90.0,  # Normalize
                        player_df.iloc[idx]['clean_sheets'],
                        player_df.iloc[idx]['value'],
                        player_df.iloc[idx]['selected'] / 1000000,  # Normalize ownership
                        player_df.iloc[idx]['was_home'],
                        player_df.iloc[idx]['player_status'] / 3.0,  # Normalize
                        player_df.iloc[idx]['weeks_since_play'] / 10.0,  # Normalize
                        player_df.iloc[idx]['played'],
                        position_encoded / 3.0  # Normalize position
                    ]

                    sequence_data.append(features)

                # Extract target (next gameweek)
                target_idx = i + self.sequence_length

                # Create CLEAN targets without data leakage
                # CRITICAL FIX: Do NOT use ICT metrics (threat/creativity) from target gameweek
                # These are calculated AFTER the match and include the outcomes we're predicting!

                # Binary targets based on actual outcomes only
                goals = player_df.iloc[target_idx]['goals_scored']
                assists = player_df.iloc[target_idx]['assists']

                # Option 1: Binary classification (recommended for sparse events)
                xG = float(goals > 0)  # Did player score? (0 or 1)
                xA = float(assists > 0)  # Did player assist? (0 or 1)

                # Option 2 (if you need continuous targets): Use historical rates
                # Note: This uses ONLY past data, no current gameweek ICT
                # historical_goal_rate = player_df.iloc[:target_idx]['goals_scored'].mean()
                # xG = min(historical_goal_rate * 1.5, 1.0)  # Scale by expected variance

                # Clean sheet probability - FIXED to handle contamination
                if position in ['GK', 'DEF']:
                    cs_value = player_df.iloc[target_idx]['clean_sheets']
                    # Only use valid clean sheet values (0 or 1)
                    # -999 mask value indicates player didn't play
                    if cs_value in [0, 1]:
                        xCS = float(cs_value)
                    else:
                        # Player didn't play or invalid value - use 0
                        xCS = 0.0
                else:
                    xCS = 0.0

                # Minutes normalized to [0, 1]
                minutes_played = player_df.iloc[target_idx]['minutes_played']
                # Handle potential -999 or negative values
                if minutes_played >= 0:
                    minutes_norm = min(minutes_played / 90.0, 1.0)
                else:
                    minutes_norm = 0.0

                # ALL targets now in [0, 1] range
                target = [xG, xA, xCS, minutes_norm]

                # Validate target values to prevent contamination
                assert 0 <= xG <= 1.0, f"xG out of range: {xG} for {player}"
                assert 0 <= xA <= 1.0, f"xA out of range: {xA} for {player}"
                assert 0 <= xCS <= 1.0, f"xCS out of range: {xCS} for {player}"
                assert 0 <= minutes_norm <= 1.0, f"minutes out of range: {minutes_norm} for {player}"

                # Store sequence, target, and metadata
                sequences.append(sequence_data)
                targets.append(target)
                metadata.append({
                    'player': player,
                    'season': player_df.iloc[target_idx]['season'],
                    'gameweek': player_df.iloc[target_idx]['gameweek'],
                    'position': position,
                    'actual_points': player_df.iloc[target_idx]['points']
                })

        if not sequences:
            logger.warning("No sequences created")
            return np.array([]), np.array([]), []

        X = np.array(sequences, dtype=np.float32)
        y = np.array(targets, dtype=np.float32)

        logger.info(f"Created {len(X)} sequences with shape {X.shape}")

        return X, y, metadata

    def prepare_training_data(
        self,
        csv_path: str,
        train_seasons: List[str],
        val_season: str,
        test_season: str
    ) -> Dict:
        """
        Prepare training, validation, and test sets.

        Args:
            csv_path: Path to historical CSV
            train_seasons: List of seasons for training
            val_season: Season for validation
            test_season: Season for testing

        Returns:
            Dictionary with train/val/test splits
        """
        # Load data
        df = self.load_historical_data(csv_path)

        # Create sequences for each split
        logger.info("Creating training sequences...")
        X_train_list = []
        y_train_list = []
        meta_train = []

        for season in train_seasons:
            X, y, meta = self.create_sequences(df, target_season=season)
            if len(X) > 0:
                X_train_list.append(X)
                y_train_list.append(y)
                meta_train.extend(meta)

        X_train = np.concatenate(X_train_list) if X_train_list else np.array([])
        y_train = np.concatenate(y_train_list) if y_train_list else np.array([])

        logger.info("Creating validation sequences...")
        X_val, y_val, meta_val = self.create_sequences(df, target_season=val_season)

        logger.info("Creating test sequences...")
        X_test, y_test, meta_test = self.create_sequences(df, target_season=test_season)

        # Log statistics
        logger.info(f"Training set: {len(X_train)} sequences")
        logger.info(f"Validation set: {len(X_val)} sequences")
        logger.info(f"Test set: {len(X_test)} sequences")

        return {
            'X_train': X_train,
            'y_train': y_train,
            'meta_train': meta_train,
            'X_val': X_val,
            'y_val': y_val,
            'meta_val': meta_val,
            'X_test': X_test,
            'y_test': y_test,
            'meta_test': meta_test
        }