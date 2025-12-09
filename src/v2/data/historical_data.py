"""
Historical Data Fetcher

Fetches historical match and player data for model training.
Sources:
- FPL API historical endpoints
- football-data.co.uk for match results
"""

import pandas as pd
import requests
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from datetime import datetime
import logging
import time

from .cache_manager import CacheManager

logger = logging.getLogger(__name__)


# football-data.co.uk URLs for EPL historical data
FOOTBALL_DATA_BASE = "https://www.football-data.co.uk/mmz4281"
SEASONS = {
    '2324': '2324',
    '2223': '2223',
    '2122': '2122',
    '2021': '2021',
    '1920': '1920',
    '1819': '1819',
}


class HistoricalDataFetcher:
    """
    Fetches historical match data for Dixon-Coles training.

    Uses football-data.co.uk which provides free historical EPL data.
    """

    def __init__(
        self,
        cache: Optional[CacheManager] = None,
        data_dir: Optional[str] = None,
    ):
        """
        Initialize fetcher.

        Args:
            cache: CacheManager for caching
            data_dir: Directory to store downloaded data
        """
        self.cache = cache or CacheManager()
        self.data_dir = Path(data_dir or "data/historical")
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def fetch_season_matches(self, season: str = '2324') -> pd.DataFrame:
        """
        Fetch match results for a season from football-data.co.uk.

        Args:
            season: Season code (e.g., '2324' for 2023-24)

        Returns:
            DataFrame with columns: date, home_team, away_team, home_goals, away_goals
        """
        cache_key = f"matches_{season}"
        cached = self.cache.get('historical', cache_key)

        if cached is not None:
            logger.info(f"Using cached data for season {season}")
            return pd.DataFrame(cached)

        url = f"{FOOTBALL_DATA_BASE}/{season}/E0.csv"
        logger.info(f"Fetching historical data from {url}")

        try:
            df = pd.read_csv(url)

            # Standardize column names
            result = pd.DataFrame({
                'date': pd.to_datetime(df['Date'], format='%d/%m/%Y', errors='coerce'),
                'home_team': df['HomeTeam'],
                'away_team': df['AwayTeam'],
                'home_goals': df['FTHG'].astype(int),  # Full Time Home Goals
                'away_goals': df['FTAG'].astype(int),  # Full Time Away Goals
                'home_shots': df.get('HS', 0),
                'away_shots': df.get('AS', 0),
                'home_shots_on_target': df.get('HST', 0),
                'away_shots_on_target': df.get('AST', 0),
            })

            # Cache the result
            self.cache.set('historical', cache_key, result.to_dict('records'))

            logger.info(f"Fetched {len(result)} matches for season {season}")
            return result

        except Exception as e:
            logger.error(f"Failed to fetch season {season}: {e}")
            return pd.DataFrame()

    def fetch_multiple_seasons(
        self,
        seasons: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Fetch match data for multiple seasons.

        Args:
            seasons: List of season codes (default: last 3 seasons)

        Returns:
            Combined DataFrame
        """
        if seasons is None:
            seasons = ['2324', '2223', '2122']

        all_data = []

        for season in seasons:
            df = self.fetch_season_matches(season)
            if not df.empty:
                df['season'] = season
                all_data.append(df)
            time.sleep(0.5)  # Be nice to the server

        if not all_data:
            return pd.DataFrame()

        combined = pd.concat(all_data, ignore_index=True)
        combined = combined.dropna(subset=['date'])
        combined = combined.sort_values('date')

        logger.info(f"Total historical matches: {len(combined)}")
        return combined

    def standardize_team_names(
        self,
        df: pd.DataFrame,
        fpl_teams: Optional[Dict[str, str]] = None,
    ) -> pd.DataFrame:
        """
        Standardize team names to match FPL API names.

        Args:
            df: DataFrame with home_team, away_team columns
            fpl_teams: Mapping from football-data names to FPL names
        """
        # Default mapping (football-data.co.uk -> FPL API)
        default_mapping = {
            'Man United': 'Man Utd',
            'Man City': 'Man City',
            'Tottenham': 'Spurs',
            'Nott\'m Forest': 'Nott\'m Forest',
            'Nottingham Forest': 'Nott\'m Forest',
            'Newcastle': 'Newcastle',
            'Wolves': 'Wolves',
            'Brighton': 'Brighton',
            'West Ham': 'West Ham',
            'Sheffield United': 'Sheffield Utd',
            'Luton': 'Luton',
            # Add more as needed
        }

        mapping = fpl_teams or default_mapping

        df = df.copy()
        df['home_team'] = df['home_team'].replace(mapping)
        df['away_team'] = df['away_team'].replace(mapping)

        return df

    def get_training_data(
        self,
        n_seasons: int = 3,
        min_matches: int = 50,
    ) -> pd.DataFrame:
        """
        Get prepared training data for Dixon-Coles.

        Args:
            n_seasons: Number of seasons to include
            min_matches: Minimum matches for a team to be included

        Returns:
            Cleaned DataFrame ready for model training
        """
        season_codes = list(SEASONS.keys())[:n_seasons]
        df = self.fetch_multiple_seasons(season_codes)

        if df.empty:
            logger.warning("No historical data available")
            return df

        # Standardize names
        df = self.standardize_team_names(df)

        # Calculate days ago from most recent match
        max_date = df['date'].max()
        df['days_ago'] = (max_date - df['date']).dt.days

        # Filter to teams with enough matches
        team_counts = pd.concat([df['home_team'], df['away_team']]).value_counts()
        valid_teams = team_counts[team_counts >= min_matches].index
        df = df[df['home_team'].isin(valid_teams) & df['away_team'].isin(valid_teams)]

        logger.info(f"Training data: {len(df)} matches, {len(valid_teams)} teams")
        return df


class FPLHistoricalFetcher:
    """
    Fetches historical FPL player-gameweek data from vaastav's dataset.
    """

    VAASTAV_BASE = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"

    def __init__(self, cache: Optional[CacheManager] = None):
        self.cache = cache or CacheManager()

    def fetch_player_gameweek_data(
        self,
        season: str = "2023-24",
    ) -> pd.DataFrame:
        """
        Fetch player-level gameweek data from vaastav's GitHub repo.

        Args:
            season: Season string (e.g., "2023-24")

        Returns:
            DataFrame with player-gameweek statistics
        """
        cache_key = f"fpl_history_{season.replace('-', '')}"
        cached = self.cache.get('historical', cache_key)

        if cached is not None:
            return pd.DataFrame(cached)

        url = f"{self.VAASTAV_BASE}/{season}/gws/merged_gw.csv"
        logger.info(f"Fetching FPL historical data from {url}")

        try:
            df = pd.read_csv(url)

            # Cache it
            self.cache.set('historical', cache_key, df.to_dict('records'), ttl_seconds=7*24*60*60)

            logger.info(f"Fetched {len(df)} player-gameweek records for {season}")
            return df

        except Exception as e:
            logger.error(f"Failed to fetch FPL history: {e}")
            return pd.DataFrame()

    def prepare_training_data(
        self,
        seasons: List[str] = None,
    ) -> pd.DataFrame:
        """
        Prepare combined training data from multiple seasons.

        Returns DataFrame suitable for training event models.
        """
        if seasons is None:
            seasons = ["2023-24", "2022-23"]

        all_data = []

        for season in seasons:
            df = self.fetch_player_gameweek_data(season)
            if not df.empty:
                df['season'] = season
                all_data.append(df)

        if not all_data:
            return pd.DataFrame()

        return pd.concat(all_data, ignore_index=True)
