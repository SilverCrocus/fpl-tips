import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

from .data_requirements import calculate_elo_diff

logger = logging.getLogger(__name__)


class XGBoostFeatureBuilder:
    """Transform FPL data into XGBoost-compatible feature vectors with rolling statistics."""

    def __init__(self, window_sizes: List[int] = [3, 5, 10]):
        """
        Initialize feature builder.

        Args:
            window_sizes: List of window sizes for rolling statistics
        """
        self.window_sizes = window_sizes
        self.feature_columns = []

    def create_rolling_features(self, df: pd.DataFrame, columns: List[str], window: int) -> pd.DataFrame:
        """
        Create rolling statistics for specified columns.

        Args:
            df: Input dataframe sorted by player and gameweek
            columns: Columns to calculate rolling stats for
            window: Window size for rolling calculations

        Returns:
            DataFrame with new rolling feature columns
        """
        features = pd.DataFrame(index=df.index)

        # CRITICAL FIX: Sparse stats (goals, assists, clean sheets) are mostly 0
        # _min features are always 0 (noise)
        # _std features are meaningless for binary/sparse events
        # Only keep _min/_std for continuous stats like points, minutes, bps
        sparse_columns = {
            'goals_scored', 'assists', 'clean_sheets', 'goals_conceded',
            'saves', 'penalties_saved', 'penalties_missed', 'yellow_cards',
            'red_cards', 'own_goals'
        }

        for col in columns:
            if col not in df.columns:
                continue

            # Group by player for rolling calculations
            grouped = df.groupby('player_id')[col]
            is_sparse = col in sparse_columns

            # Rolling mean (shifted to exclude current gameweek)
            features[f'{col}_mean_{window}'] = grouped.rolling(
                window=window, min_periods=1
            ).mean().shift(1).reset_index(level=0, drop=True)

            # Rolling max (shifted to exclude current)
            features[f'{col}_max_{window}'] = grouped.rolling(
                window=window, min_periods=1
            ).max().shift(1).reset_index(level=0, drop=True)

            # REMOVED: _std and _min for sparse columns (mostly noise)
            if not is_sparse:
                # Rolling std (measure of consistency, only for continuous stats)
                features[f'{col}_std_{window}'] = grouped.rolling(
                    window=window, min_periods=2
                ).std().shift(1).reset_index(level=0, drop=True).fillna(0)

                # Rolling min (only for continuous stats)
                features[f'{col}_min_{window}'] = grouped.rolling(
                    window=window, min_periods=1
                ).min().shift(1).reset_index(level=0, drop=True)

        return features

    def create_form_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create form and momentum features.

        Args:
            df: Input dataframe

        Returns:
            DataFrame with form features
        """
        features = pd.DataFrame(index=df.index)

        # Recent form (last 5 games weighted average - shifted to exclude current)
        if 'total_points' in df.columns:
            grouped = df.groupby('player_id')['total_points']

            # REMOVED: form_sma_5 (duplicate of total_points_mean_5 from rolling features)

            # Exponentially weighted moving average (shifted to exclude current)
            features['form_ewma_5'] = grouped.ewm(
                span=5, adjust=False
            ).mean().shift(1).reset_index(level=0, drop=True)

            # Form trend (previous game vs rolling average)
            # Using total_points_mean_5 instead of form_sma_5 (same calculation)
            prev_points = grouped.shift(1)
            total_points_mean_5 = grouped.rolling(
                window=5, min_periods=1
            ).mean().shift(1).reset_index(level=0, drop=True)
            features['form_trend'] = prev_points - total_points_mean_5

            # Games with returns (>= 5 points) in last 5 (shifted)
            features['returns_last_5'] = grouped.rolling(
                window=5, min_periods=1
            ).apply(lambda x: (x >= 5).sum()).shift(1).reset_index(level=0, drop=True)

            # Games with hauls (>= 10 points) in last 5 (shifted)
            features['hauls_last_5'] = grouped.rolling(
                window=5, min_periods=1
            ).apply(lambda x: (x >= 10).sum()).shift(1).reset_index(level=0, drop=True)

            # ULTRA-RECENT FORM: Last 2 games average (captures hot streaks)
            features['points_last_2'] = grouped.rolling(
                window=2, min_periods=1
            ).mean().shift(1).reset_index(level=0, drop=True)

            # Momentum score: weighted recent form (1.5×game-1 + 1×game-2 + 0.5×game-3)
            # REDUCED from 2× to 1.5× to prevent 1-GW wonders dominating predictions
            def momentum_weighted(x):
                if len(x) >= 3:
                    return (1.5 * x.iloc[-1] + 1 * x.iloc[-2] + 0.5 * x.iloc[-3]) / 3.0
                elif len(x) == 2:
                    return (1.5 * x.iloc[-1] + 1 * x.iloc[-2]) / 2.5
                elif len(x) == 1:
                    return x.iloc[-1]
                return 0

            features['momentum_score'] = grouped.rolling(
                window=3, min_periods=1
            ).apply(momentum_weighted, raw=False).shift(1).reset_index(level=0, drop=True)

        # Ultra-recent goals and assists (last 2 games)
        if 'goals_scored' in df.columns:
            grouped_goals = df.groupby('player_id')['goals_scored']
            features['goals_last_2'] = grouped_goals.rolling(
                window=2, min_periods=1
            ).sum().shift(1).reset_index(level=0, drop=True)

        if 'assists' in df.columns:
            grouped_assists = df.groupby('player_id')['assists']
            features['assists_last_2'] = grouped_assists.rolling(
                window=2, min_periods=1
            ).sum().shift(1).reset_index(level=0, drop=True)

        return features

    def create_fixture_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create fixture difficulty and opponent strength features.

        Args:
            df: Input dataframe

        Returns:
            DataFrame with fixture features
        """
        features = pd.DataFrame(index=df.index)

        # Basic fixture features
        if 'was_home' in df.columns:
            features['was_home'] = df['was_home'].astype(float)

        if 'opponent_team' in df.columns and 'team_elo' in df.columns and 'opponent_elo' in df.columns:
            # ELO difference (positive = stronger team)
            # Use shared ELO capping function
            features['elo_diff'] = calculate_elo_diff(df['team_elo'], df['opponent_elo'])

            # Normalized ELO ratings
            features['team_elo_norm'] = (df['team_elo'] - 1300) / 200  # Normalize around typical range
            features['opponent_elo_norm'] = (df['opponent_elo'] - 1300) / 200

        # Fixture difficulty rating
        if 'fixture_difficulty' in df.columns:
            features['fixture_difficulty'] = df['fixture_difficulty']

        return features

    def create_position_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create position-specific features.

        Args:
            df: Input dataframe

        Returns:
            DataFrame with position features
        """
        features = pd.DataFrame(index=df.index)

        # One-hot encode positions
        if 'position' in df.columns:
            features['is_gk'] = (df['position'] == 'GK').astype(float)
            features['is_def'] = (df['position'] == 'DEF').astype(float)
            features['is_mid'] = (df['position'] == 'MID').astype(float)
            features['is_fwd'] = (df['position'] == 'FWD').astype(float)

        # Position-specific metrics
        # REMOVED: points_vs_pos_avg - causes data leakage by using current gameweek's total_points
        # if 'position' in df.columns and 'total_points' in df.columns:
        #     pos_avg = df.groupby(['position', 'gameweek'])['total_points'].transform('mean')
        #     features['points_vs_pos_avg'] = df['total_points'] - pos_avg

        return features

    def create_betting_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create features from betting odds.

        Args:
            df: Input dataframe

        Returns:
            DataFrame with betting features
        """
        features = pd.DataFrame(index=df.index)

        # Goal scoring probabilities
        odds_columns = ['anytime_goal_prob', 'first_goal_prob', 'two_plus_goals_prob']
        for col in odds_columns:
            if col in df.columns:
                features[col] = df[col].fillna(0)

        # Assist probability (if available)
        if 'assist_prob' in df.columns:
            features['assist_prob'] = df['assist_prob'].fillna(0)

        # Clean sheet probability
        if 'clean_sheet_prob' in df.columns:
            features['clean_sheet_prob'] = df['clean_sheet_prob'].fillna(0)

        # Expected involvement (goals + assists)
        if 'anytime_goal_prob' in df.columns:
            features['expected_involvement'] = df['anytime_goal_prob'].fillna(0)
            if 'assist_prob' in df.columns:
                features['expected_involvement'] += df['assist_prob'].fillna(0)

        return features

    def create_advanced_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create advanced engineered features.

        Args:
            df: Input dataframe

        Returns:
            DataFrame with advanced features
        """
        features = pd.DataFrame(index=df.index)

        # ICT Index components - MUST use lagged values to prevent leakage
        # CRITICAL FIX: ICT metrics are calculated AFTER matches complete
        # Using current gameweek's ICT to predict that gameweek is data leakage!
        ict_columns = ['influence', 'creativity', 'threat', 'ict_index']
        for col in ict_columns:
            if col in df.columns:
                # Use PREVIOUS gameweek's ICT values (lagged by 1)
                features[f'{col}_prev'] = df.groupby('player_id')[col].shift(1)

                # Rolling averages of PAST games only (excluding current)
                features[f'{col}_mean_3'] = (
                    df.groupby('player_id')[col]
                    .rolling(window=3, min_periods=1)
                    .mean()
                    .shift(1)  # Critical: shift to exclude current gameweek
                    .reset_index(level=0, drop=True)
                )

                features[f'{col}_mean_5'] = (
                    df.groupby('player_id')[col]
                    .rolling(window=5, min_periods=1)
                    .mean()
                    .shift(1)  # Critical: shift to exclude current gameweek
                    .reset_index(level=0, drop=True)
                )

                # DO NOT include current gameweek's ICT values!

        # Per 90 metrics - MUST use historical data only to prevent leakage
        # Calculate from rolling averages, not current game
        if 'goals_scored_mean_10' in features.columns and 'minutes_mean_10' in features.columns:
            # Use historical averages to calculate per_90 metrics
            hist_minutes_90 = features['minutes_mean_10'] / 90.0
            hist_minutes_90 = hist_minutes_90.replace(0, 0.001)  # Avoid division by zero

            # Goals per 90 from last 10 games average
            if 'goals_scored_mean_10' in features.columns:
                features['goals_scored_per_90'] = features['goals_scored_mean_10'] / hist_minutes_90

            # Assists per 90 from last 10 games average
            if 'assists_mean_10' in features.columns:
                features['assists_per_90'] = features['assists_mean_10'] / hist_minutes_90

        # Value metrics
        # REMOVED: points_per_million - causes data leakage by using current gameweek's total_points
        # if 'value' in df.columns and 'total_points' in df.columns:
        #     features['points_per_million'] = df['total_points'] / (df['value'] / 10.0)

        # Ownership and differential
        if 'selected' in df.columns:
            features['ownership_pct'] = df['selected'] / 1000000.0  # Convert to percentage
            features['is_differential'] = (features['ownership_pct'] < 0.1).astype(float)

        return features

    def create_position_specific_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create features specifically relevant to GK and DEF positions.

        Args:
            df: Input dataframe with position column

        Returns:
            DataFrame with position-specific features
        """
        features = pd.DataFrame(index=df.index)

        # GK-specific features (saves are crucial for GK points)
        # CRITICAL FIX: Only calculate saves features for GK position
        if 'saves' in df.columns and 'position' in df.columns:
            # Initialize with zeros for all players
            features['saves_mean_3'] = 0.0
            features['saves_mean_5'] = 0.0

            # Only calculate for GK position
            is_gk = df['position'] == 'GK'
            if is_gk.any():
                df_gk = df[is_gk].copy()
                grouped = df_gk.groupby('player_id')['saves']

                # Recent save form - only meaningful for GK
                saves_mean_3 = (
                    grouped.rolling(window=3, min_periods=1)
                    .mean()
                    .shift(1)
                    .reset_index(level=0, drop=True)
                )
                saves_mean_5 = (
                    grouped.rolling(window=5, min_periods=1)
                    .mean()
                    .shift(1)
                    .reset_index(level=0, drop=True)
                )

                # Map back to GK players only
                features.loc[saves_mean_3.index, 'saves_mean_3'] = saves_mean_3
                features.loc[saves_mean_5.index, 'saves_mean_5'] = saves_mean_5

        # CRITICAL: Add features that actually predict clean sheets
        # Clean sheet rate ONLY for GK/DEF - meaningless for MID/FWD
        if 'clean_sheets' in df.columns and 'minutes' in df.columns and 'position' in df.columns:
            # Initialize with zeros for all players
            features['player_cs_rate_5'] = 0.0
            features['player_cs_rate_10'] = 0.0

            # Only calculate for GK and DEF positions
            is_defensive = df['position'].isin(['GK', 'DEF'])
            if is_defensive.any():
                df_defensive = df[is_defensive].copy()

                # Only consider games where player played significant minutes
                played_mask = df_defensive['minutes'] >= 60
                df_defensive_played = df_defensive[played_mask]

                if len(df_defensive_played) > 0:
                    # Player's personal clean sheet rate when playing
                    grouped = df_defensive_played.groupby('player_id')['clean_sheets']

                    cs_rate_5 = (
                        grouped.rolling(window=5, min_periods=1)
                        .mean()
                        .shift(1)
                        .reset_index(level=0, drop=True)
                    ).fillna(0)

                    cs_rate_10 = (
                        grouped.rolling(window=10, min_periods=1)
                        .mean()
                        .shift(1)
                        .reset_index(level=0, drop=True)
                    ).fillna(0)

                    # Map back to defensive players only
                    features.loc[cs_rate_5.index, 'player_cs_rate_5'] = cs_rate_5
                    features.loc[cs_rate_10.index, 'player_cs_rate_10'] = cs_rate_10

        # Goals conceded as inverse predictor for clean sheets
        if 'goals_conceded' in df.columns:
            # REMOVED: goals_conceded_avg_5 (duplicate of goals_conceded_mean_5 from rolling features)

            # Inverse feature - games without conceding (unique feature)
            grouped = df.groupby('player_id')['goals_conceded']
            features['no_goals_conceded_rate_5'] = (
                grouped.rolling(window=5, min_periods=1)
                .apply(lambda x: (x == 0).mean())
                .shift(1)
                .reset_index(level=0, drop=True)
            )

        # DEF-specific features (defensive actions)
        defensive_stats = ['tackles', 'blocks', 'clearances', 'recoveries']
        for stat in defensive_stats:
            if stat in df.columns:
                grouped = df.groupby('player_id')[stat]
                features[f'{stat}_mean_5'] = (
                    grouped.rolling(window=5, min_periods=1)
                    .mean()
                    .shift(1)
                    .reset_index(level=0, drop=True)
                )

        # Team defensive metrics (important for both GK and DEF)
        if 'team' in df.columns and 'clean_sheets' in df.columns:
            # CRITICAL FIX: Calculate team-level clean sheet rate with proper temporal alignment
            # Must use shift(1) to prevent data leakage (don't include current gameweek)

            # First, get team-level CS rate per gameweek
            team_cs_by_gw = df.groupby(['team', 'gameweek'])['clean_sheets'].mean().reset_index()
            team_cs_by_gw = team_cs_by_gw.sort_values(['team', 'gameweek'])

            # Calculate rolling mean with shift
            team_cs_by_gw['team_cs_rate_shifted'] = (
                team_cs_by_gw.groupby('team')['clean_sheets']
                .rolling(window=5, min_periods=1)
                .mean()
                .shift(1)  # CRITICAL: Shift to prevent data leakage
                .reset_index(level=0, drop=True)
            )

            # Create lookup dictionary
            team_cs_dict = dict(
                zip(
                    zip(team_cs_by_gw['team'], team_cs_by_gw['gameweek']),
                    team_cs_by_gw['team_cs_rate_shifted']
                )
            )

            # Map back to players
            features['team_cs_rate'] = df.apply(
                lambda x: team_cs_dict.get((x['team'], x['gameweek']), 0.0),
                axis=1
            )

        # Clean sheet probability from BTTS odds (if available)
        if 'btts_no_prob' in df.columns:
            # BTTS No probability indicates likelihood of at least one clean sheet
            features['clean_sheet_prob'] = df['btts_no_prob']
            # Adjust based on team strength
            if 'team_elo' in df.columns and 'opponent_elo' in df.columns:
                elo_diff = df['team_elo'] - df['opponent_elo']
                # Higher elo difference means more likely to keep clean sheet
                features['adjusted_cs_prob'] = features['clean_sheet_prob'] * (1 + elo_diff / 1000)
                features['adjusted_cs_prob'] = features['adjusted_cs_prob'].clip(0, 1)

        # Opposition attacking threat (inverse indicator for clean sheets)
        opp_attack_cols = ['opponent_goals_last_5', 'opponent_xG_last_5']
        for col in opp_attack_cols:
            if col in df.columns:
                # Normalize to 0-1 scale (inverse - higher attack = lower CS chance)
                features[f'{col}_threat'] = 1 - (df[col] / df[col].max()).fillna(0)

        return features

    def create_target_variables(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """
        Create binary and multi-class target variables.

        Args:
            df: Input dataframe

        Returns:
            Dictionary of target variables
        """
        targets = {}

        if 'total_points' in df.columns:
            # Binary targets
            targets['has_return'] = (df['total_points'] >= 5).astype(int)
            targets['is_haul'] = (df['total_points'] >= 10).astype(int)
            targets['is_blank'] = (df['total_points'] <= 2).astype(int)

            # Multi-class target
            points_categories = pd.cut(
                df['total_points'],
                bins=[-np.inf, 2, 5, 10, 15, np.inf],
                labels=[0, 1, 2, 3, 4]  # Blank, Below Avg, Average, Good, Excellent
            )
            targets['points_category'] = points_categories.astype(int)

        if 'goals_scored' in df.columns:
            # Goal-based targets
            targets['will_score'] = (df['goals_scored'] > 0).astype(int)
            targets['multi_goals'] = (df['goals_scored'] >= 2).astype(int)

        if 'assists' in df.columns:
            # Assist-based targets
            targets['will_assist'] = (df['assists'] > 0).astype(int)

        if 'clean_sheets' in df.columns:
            # Clean sheet target (for defenders/GK)
            targets['clean_sheet'] = df['clean_sheets'].astype(int)

        return targets

    def transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, pd.Series]]:
        """
        Transform raw FPL data into XGBoost features and targets.

        Args:
            df: Raw FPL data sorted by player_id and gameweek

        Returns:
            Tuple of (features DataFrame, targets dictionary)
        """
        logger.info(f"Creating XGBoost features from {len(df)} rows")

        # Ensure data is sorted
        df = df.sort_values(['player_id', 'season', 'gameweek']).copy()

        # Initialize features list
        all_features = []

        # Create rolling features for key metrics
        rolling_columns = [
            'total_points', 'goals_scored', 'assists', 'minutes',
            'bonus', 'bps', 'clean_sheets', 'goals_conceded'
        ]

        for window in self.window_sizes:
            rolling_features = self.create_rolling_features(df, rolling_columns, window)
            all_features.append(rolling_features)

        # Create other feature groups
        all_features.append(self.create_form_features(df))
        all_features.append(self.create_fixture_features(df))
        all_features.append(self.create_position_features(df))
        all_features.append(self.create_betting_features(df))
        all_features.append(self.create_advanced_features(df))
        all_features.append(self.create_position_specific_features(df))

        # Combine all features
        features = pd.concat(all_features, axis=1)

        # Store feature columns for later use
        self.feature_columns = features.columns.tolist()

        # Create target variables
        targets = self.create_target_variables(df)

        # Add metadata columns for filtering/grouping
        features['player_id'] = df['player_id']
        features['gameweek'] = df['gameweek']
        features['season'] = df['season']
        features['position'] = df['position']

        logger.info(f"Created {len(features.columns)} features and {len(targets)} targets")

        return features, targets

    def get_feature_names(self) -> List[str]:
        """Get list of feature column names."""
        return self.feature_columns