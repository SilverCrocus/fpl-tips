"""
Historical Feature Engineering for FPL Scorer

This module provides historical performance features to balance recency bias
in player scoring. These features ensure proven performers (e.g., João Pedro 37 pts)
rank higher than one-game wonders (e.g., Šeško 14 pts).

Key Features:
- points_per_game: Season average with sample size adjustment
- season_value: Points per million (total_points / price)
- consistency_score: Variance-based reliability metric
"""

import numpy as np
import pandas as pd
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)

# Sample size thresholds
MIN_GAMES_THRESHOLD = 6      # Below this: unreliable
CONFIDENCE_THRESHOLD = 15    # Above this: high confidence


def calculate_points_per_game(player: pd.Series, min_games: int = MIN_GAMES_THRESHOLD) -> float:
    """
    Calculate points per game with sample size adjustment.

    Players with fewer games get their PPG reduced to reflect uncertainty.
    This prevents one-game wonders from ranking too high.

    Args:
        player: Player data series with 'total_points' and 'minutes' or 'games_played'
        min_games: Minimum games for full confidence (default 6)

    Returns:
        Adjusted points per game (0.0 if insufficient data)

    Examples:
        >>> # João Pedro: 37 pts in 8 games = 4.625 PPG * 1.0 (sample factor) = 4.625
        >>> # Šeško: 14 pts in 3 games = 4.67 PPG * 0.5 (sample factor) = 2.33
    """
    try:
        total_points = player.get('total_points', 0)

        # Determine games played from available data
        if 'games_played' in player.index:
            games = player['games_played']
        elif 'minutes' in player.index:
            games = player['minutes'] / 90.0  # Estimate from minutes
        else:
            # Fallback: use total_points as proxy (rough estimate)
            games = max(1, total_points / 3)  # Assume ~3 pts/game average

        if games < 1:
            return 0.0

        # Base PPG
        ppg = total_points / games

        # Sample size adjustment factor
        # <6 games: linear penalty
        # 6-15 games: gradual confidence gain
        # 15+ games: full confidence
        if games < min_games:
            sample_factor = games / min_games
        elif games < CONFIDENCE_THRESHOLD:
            # Smooth transition from min_games to full confidence
            sample_factor = 0.7 + 0.3 * ((games - min_games) / (CONFIDENCE_THRESHOLD - min_games))
        else:
            sample_factor = 1.0

        adjusted_ppg = ppg * sample_factor

        logger.debug(f"Player PPG: {ppg:.2f}, Games: {games:.1f}, Factor: {sample_factor:.2f}, Adjusted: {adjusted_ppg:.2f}")

        return adjusted_ppg

    except Exception as e:
        logger.error(f"Error calculating PPG: {e}")
        return 0.0


def calculate_season_value(player: pd.Series) -> float:
    """
    Calculate points per million (season value).

    This metric rewards players who deliver high points relative to their price.

    Args:
        player: Player data series with 'total_points' and 'price'

    Returns:
        Points per million (0.0 if price missing)

    Examples:
        >>> # João Pedro: 37 pts / £6.0m = 6.17 pts/£m
        >>> # Šeško: 14 pts / £5.6m = 2.50 pts/£m
    """
    try:
        total_points = player.get('total_points', 0)
        price = player.get('price', 0)

        if price <= 0:
            return 0.0

        value = total_points / price

        logger.debug(f"Player value: {total_points} pts / £{price}m = {value:.2f} pts/£m")

        return value

    except Exception as e:
        logger.error(f"Error calculating season value: {e}")
        return 0.0


def calculate_consistency_score(player: pd.Series, recent_games: int = 6) -> float:
    """
    Calculate consistency score based on recent performance variance.

    Lower variance = more consistent = higher score.
    Uses coefficient of variation (CV) inverted to reward consistency.

    Args:
        player: Player data series (may include recent_points array if available)
        recent_games: Number of recent games to analyze (default 6)

    Returns:
        Consistency score 0-1 (1 = perfectly consistent, 0 = highly volatile)

    Examples:
        >>> # Consistent player: [6,5,6,5,6,5] -> low CV -> high consistency
        >>> # Spike player: [0,0,0,0,0,20] -> high CV -> low consistency
    """
    try:
        # Try to get recent points array
        if 'recent_points' in player.index and isinstance(player['recent_points'], (list, np.ndarray)):
            recent_points = player['recent_points'][-recent_games:]
        else:
            # Fallback: estimate from form and total_points
            form = player.get('form', 0)
            total_points = player.get('total_points', 0)

            if total_points < 10:
                # Insufficient data
                return 0.5  # Neutral consistency

            # Rough estimate: if form matches season average, player is consistent
            ppg = calculate_points_per_game(player, min_games=1)
            if ppg == 0:
                return 0.5

            consistency_ratio = min(1.0, form / ppg) if ppg > 0 else 0.5
            return consistency_ratio

        if len(recent_points) < 3:
            return 0.5  # Insufficient data

        # Calculate coefficient of variation (CV)
        mean_points = np.mean(recent_points)
        std_points = np.std(recent_points)

        if mean_points == 0:
            return 0.0  # No points = no consistency

        cv = std_points / mean_points

        # Invert CV to get consistency score (lower CV = higher consistency)
        # Cap CV at 2.0 for normalization
        consistency = max(0.0, 1.0 - (cv / 2.0))

        logger.debug(f"Consistency: mean={mean_points:.1f}, std={std_points:.1f}, CV={cv:.2f}, score={consistency:.2f}")

        return consistency

    except Exception as e:
        logger.error(f"Error calculating consistency: {e}")
        return 0.5  # Default to neutral


def add_historical_features(players_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add all historical features to player dataframe.

    This is the main entry point for adding historical features to the scoring pipeline.

    Args:
        players_df: DataFrame with player data

    Returns:
        DataFrame with added columns: points_per_game, season_value, consistency_score
    """
    try:
        logger.info("Adding historical features to player data...")

        # Calculate features for each player
        players_df['points_per_game'] = players_df.apply(calculate_points_per_game, axis=1)
        players_df['season_value'] = players_df.apply(calculate_season_value, axis=1)
        players_df['consistency_score'] = players_df.apply(calculate_consistency_score, axis=1)

        # Log summary statistics
        logger.info(f"PPG: mean={players_df['points_per_game'].mean():.2f}, "
                   f"median={players_df['points_per_game'].median():.2f}")
        logger.info(f"Season Value: mean={players_df['season_value'].mean():.2f}, "
                   f"median={players_df['season_value'].median():.2f}")
        logger.info(f"Consistency: mean={players_df['consistency_score'].mean():.2f}, "
                   f"median={players_df['consistency_score'].median():.2f}")

        return players_df

    except Exception as e:
        logger.error(f"Error adding historical features: {e}")
        # Return original dataframe with zero-filled feature columns
        players_df['points_per_game'] = 0.0
        players_df['season_value'] = 0.0
        players_df['consistency_score'] = 0.5
        return players_df


def get_feature_weights(position: str) -> Dict[str, float]:
    """
    Get recommended feature weights for historical features by position.

    Args:
        position: Player position (GK, DEF, MID, FWD)

    Returns:
        Dictionary of feature weights
    """
    # Base weights (can be overridden by config)
    base_weights = {
        'points_per_game': 0.8,
        'season_value': 0.25,
        'consistency_score': 0.15
    }

    # Position-specific adjustments
    if position == 'FWD':
        # Forwards: emphasize season value (goals are expensive)
        base_weights['season_value'] = 0.3
    elif position == 'GK':
        # Keepers: emphasize consistency (clean sheets matter)
        base_weights['consistency_score'] = 0.25
    elif position == 'DEF':
        # Defenders: balanced approach
        pass
    elif position == 'MID':
        # Midfielders: emphasize PPG (versatile scoring)
        base_weights['points_per_game'] = 1.0

    return base_weights
