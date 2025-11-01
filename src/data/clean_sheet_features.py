"""Clean sheet specific feature engineering for GK and DEF positions."""

import pandas as pd
import numpy as np
from typing import Dict, Tuple
import logging

logger = logging.getLogger(__name__)


def create_team_defensive_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create team-level defensive features that are predictive of clean sheets.

    Args:
        df: DataFrame with player data including team, opponent info

    Returns:
        DataFrame with team defensive features
    """
    features = pd.DataFrame(index=df.index)

    # Sort to ensure chronological order
    df = df.sort_values(['team', 'season', 'gameweek'])

    # Calculate team-level clean sheet rate (rolling)
    if 'team' in df.columns and 'clean_sheets' in df.columns:
        # Group by team and gameweek to get team clean sheet for that game
        team_cs = df.groupby(['team', 'season', 'gameweek'])['clean_sheets'].max()

        # Calculate rolling team clean sheet rate
        team_cs_rate = team_cs.groupby(['team', 'season']).rolling(
            window=5, min_periods=1
        ).mean().shift(1)  # Shift to avoid leakage

        # Reset index to match original dataframe
        team_cs_rate = team_cs_rate.reset_index(name='team_cs_rate_5')

        # Merge back to player data
        features = features.merge(
            team_cs_rate,
            left_on=['team', 'season', 'gameweek'],
            right_on=['team', 'season', 'gameweek'],
            how='left'
        )

        # Also calculate longer window
        team_cs_rate_10 = team_cs.groupby(['team', 'season']).rolling(
            window=10, min_periods=3
        ).mean().shift(1)
        team_cs_rate_10 = team_cs_rate_10.reset_index(name='team_cs_rate_10')

        features = features.merge(
            team_cs_rate_10,
            left_on=['team', 'season', 'gameweek'],
            right_on=['team', 'season', 'gameweek'],
            how='left'
        )

    # Calculate team defensive strength from goals conceded
    if 'goals_conceded' in df.columns:
        # Team average goals conceded (lower is better for clean sheets)
        team_gc = df.groupby(['team', 'season', 'gameweek'])['goals_conceded'].mean()

        # Rolling average (inverted - lower goals = higher score)
        team_def_strength = 2.0 - team_gc.groupby(['team', 'season']).rolling(
            window=5, min_periods=1
        ).mean().shift(1).clip(upper=2.0)

        team_def_strength = team_def_strength.reset_index(name='team_def_strength_5')

        features = features.merge(
            team_def_strength,
            left_on=['team', 'season', 'gameweek'],
            right_on=['team', 'season', 'gameweek'],
            how='left'
        )

    # Opponent attacking strength (inverse predictor of clean sheets)
    if 'opponent' in df.columns and 'goals_scored' in df.columns:
        # Get opponent's recent scoring form
        opp_scoring = df.groupby(['team', 'season', 'gameweek'])['goals_scored'].mean()

        # Map to opponent
        opp_attack = opp_scoring.groupby(['team', 'season']).rolling(
            window=5, min_periods=1
        ).mean().shift(1)

        opp_attack = opp_attack.reset_index(name='opponent_attack_strength')

        # This needs special handling to map opponent data
        # For now, we'll use a simpler approach with fixture difficulty

    return features


def create_clean_sheet_specific_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create features specifically designed to predict clean sheets.

    Args:
        df: DataFrame with player gameweek data

    Returns:
        DataFrame with clean sheet prediction features
    """
    features = pd.DataFrame(index=df.index)

    # Home/away impact on clean sheets
    if 'was_home' in df.columns:
        features['is_home'] = df['was_home'].astype(float)

    # Fixture difficulty (lower = easier = more likely clean sheet)
    if 'fixture_difficulty' in df.columns:
        features['fixture_ease'] = 5.0 - df['fixture_difficulty']  # Invert scale
        features['is_easy_fixture'] = (df['fixture_difficulty'] <= 2).astype(float)
        features['is_hard_fixture'] = (df['fixture_difficulty'] >= 4).astype(float)

    # ELO-based clean sheet probability
    if 'team_elo' in df.columns and 'opponent_elo' in df.columns:
        elo_diff = df['team_elo'] - df['opponent_elo']

        # Convert ELO difference to clean sheet probability
        # Higher ELO difference = more likely to keep clean sheet
        # Use sigmoid function to map to 0-1 probability
        features['elo_cs_prob'] = 1 / (1 + np.exp(-elo_diff / 200))

        # Categorize ELO advantage
        features['strong_elo_advantage'] = (elo_diff > 200).astype(float)
        features['moderate_elo_advantage'] = ((elo_diff > 50) & (elo_diff <= 200)).astype(float)

    # Recent clean sheet form (player-specific)
    if 'clean_sheets' in df.columns:
        grouped = df.groupby('player_id')['clean_sheets']

        # Binary: had clean sheet in last game
        features['cs_last_game'] = grouped.shift(1).fillna(0)

        # Count of clean sheets in recent games
        features['cs_count_3'] = grouped.rolling(
            window=3, min_periods=1
        ).sum().shift(1).fillna(0)

        features['cs_count_5'] = grouped.rolling(
            window=5, min_periods=1
        ).sum().shift(1).fillna(0)

        # Clean sheet streak
        def calculate_streak(series):
            """Calculate current clean sheet streak."""
            streak = 0
            for val in reversed(series.values):
                if val == 1:
                    streak += 1
                else:
                    break
            return streak

        features['cs_streak'] = grouped.rolling(
            window=10, min_periods=1
        ).apply(calculate_streak).shift(1).fillna(0)

    # Minutes played consistency (important for GK/DEF)
    if 'minutes' in df.columns:
        grouped = df.groupby('player_id')['minutes']

        # Regular starter indicator
        features['is_regular_starter'] = (
            grouped.rolling(window=3, min_periods=1)
            .mean()
            .shift(1) >= 80
        ).astype(float)

        # Started last game
        features['started_last'] = (grouped.shift(1) >= 60).astype(float)

    # Goals conceded patterns
    if 'goals_conceded' in df.columns:
        grouped = df.groupby('player_id')['goals_conceded']

        # Recent defensive form
        features['gc_mean_3'] = grouped.rolling(
            window=3, min_periods=1
        ).mean().shift(1).fillna(1.5)

        features['gc_mean_5'] = grouped.rolling(
            window=5, min_periods=1
        ).mean().shift(1).fillna(1.5)

        # No goals conceded recently
        features['no_gc_last'] = (grouped.shift(1) == 0).astype(float)
        features['no_gc_count_3'] = (
            grouped.rolling(window=3, min_periods=1)
            .apply(lambda x: (x == 0).sum())
            .shift(1)
            .fillna(0)
        )

    # Position-specific indicators
    if 'position' in df.columns:
        features['is_goalkeeper'] = (df['position'] == 'GK').astype(float)
        features['is_defender'] = (df['position'] == 'DEF').astype(float)

    # Betting odds for clean sheets (if available)
    if 'btts_no_prob' in df.columns:
        # BTTS No indicates at least one team keeps clean sheet
        features['btts_no_prob'] = df['btts_no_prob'].fillna(0.3)

        # Adjust for team strength to estimate team-specific CS probability
        if 'team_elo' in df.columns and 'opponent_elo' in df.columns:
            elo_ratio = df['team_elo'] / (df['team_elo'] + df['opponent_elo'])
            features['estimated_cs_prob'] = features['btts_no_prob'] * elo_ratio * 1.5
            features['estimated_cs_prob'] = features['estimated_cs_prob'].clip(0, 1)

    # Saves (for GK)
    if 'saves' in df.columns:
        grouped = df.groupby('player_id')['saves']
        features['saves_mean_3'] = grouped.rolling(
            window=3, min_periods=1
        ).mean().shift(1).fillna(0)

    return features


def enhance_clean_sheet_prediction(
    df: pd.DataFrame,
    features: pd.DataFrame
) -> pd.DataFrame:
    """
    Enhance existing features with clean sheet specific features.

    Args:
        df: Original data
        features: Existing features from XGBoostFeatureBuilder

    Returns:
        Enhanced feature DataFrame
    """
    # Create clean sheet specific features
    cs_features = create_clean_sheet_specific_features(df)

    # Create team-level defensive features
    team_features = create_team_defensive_features(df)

    # Combine with existing features
    enhanced = pd.concat([features, cs_features, team_features], axis=1)

    # Drop duplicate columns if any
    enhanced = enhanced.loc[:, ~enhanced.columns.duplicated()]

    logger.info(f"Enhanced features from {len(features.columns)} to {len(enhanced.columns)} columns")

    return enhanced