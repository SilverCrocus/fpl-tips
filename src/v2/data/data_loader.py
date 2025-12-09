"""
Data Loader

Fetches and prepares data from FPL API and odds providers for v2 models.
Uses caching for efficient data access.
"""

import numpy as np
import pandas as pd
import requests
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import logging
from datetime import datetime, timedelta

from .cache_manager import CacheManager

logger = logging.getLogger(__name__)


# FPL API endpoints
FPL_BASE_URL = "https://fantasy.premierleague.com/api"
FPL_BOOTSTRAP_URL = f"{FPL_BASE_URL}/bootstrap-static/"
FPL_FIXTURES_URL = f"{FPL_BASE_URL}/fixtures/"
FPL_PLAYER_URL = f"{FPL_BASE_URL}/element-summary/{{player_id}}/"
FPL_EVENT_URL = f"{FPL_BASE_URL}/event/{{event_id}}/live/"


@dataclass
class TeamData:
    """Team information."""
    team_id: int
    name: str
    short_name: str
    strength_home: int
    strength_away: int
    strength_attack_home: int
    strength_attack_away: int
    strength_defence_home: int
    strength_defence_away: int


@dataclass
class PlayerData:
    """Player information with stats."""
    player_id: int
    name: str
    web_name: str
    team_id: int
    team: str
    position: str  # GK, DEF, MID, FWD
    price: float
    total_points: int
    minutes: int
    goals_scored: int
    assists: int
    clean_sheets: int
    goals_conceded: int
    yellow_cards: int
    red_cards: int
    saves: int
    bonus: int
    bps: int
    influence: float
    creativity: float
    threat: float
    ict_index: float
    xg: float  # Expected goals
    xa: float  # Expected assists
    xg_per_90: float
    xa_per_90: float
    form: float
    selected_by_percent: float
    chance_of_playing: Optional[int]  # 0, 25, 50, 75, 100, None
    news: Optional[str]
    # Calculated fields
    minutes_per_90: float = 0.0
    goals_per_90: float = 0.0
    assists_per_90: float = 0.0


@dataclass
class FixtureData:
    """Fixture information."""
    fixture_id: int
    gameweek: int
    home_team_id: int
    away_team_id: int
    home_team: str
    away_team: str
    kickoff_time: Optional[datetime]
    home_difficulty: int  # 1-5
    away_difficulty: int  # 1-5
    finished: bool
    home_score: Optional[int]
    away_score: Optional[int]


class DataLoader:
    """
    Loads and caches FPL data for v2 models.

    Features:
    - Automatic caching with configurable TTL
    - Per-90 stat calculation
    - Position mapping
    - Fixture difficulty extraction
    """

    POSITION_MAP = {1: 'GK', 2: 'DEF', 3: 'MID', 4: 'FWD'}

    def __init__(
        self,
        cache: Optional[CacheManager] = None,
        timeout: int = 30,
    ):
        """
        Initialize data loader.

        Args:
            cache: CacheManager instance (creates one if not provided)
            timeout: Request timeout in seconds
        """
        self.cache = cache or CacheManager()
        self.timeout = timeout

        # Data stores
        self._teams: Dict[int, TeamData] = {}
        self._players: Dict[int, PlayerData] = {}
        self._fixtures: List[FixtureData] = []
        self._current_gw: int = 1

    def load_all(self, force_refresh: bool = False) -> None:
        """
        Load all FPL data.

        Args:
            force_refresh: If True, bypasses cache
        """
        logger.info("Loading FPL data...")

        if force_refresh:
            self.cache.clear_namespace('fpl_api')

        self._load_bootstrap()
        self._load_fixtures()

        logger.info(
            f"Loaded {len(self._players)} players, {len(self._teams)} teams, "
            f"{len(self._fixtures)} fixtures. Current GW: {self._current_gw}"
        )

    def _load_bootstrap(self) -> None:
        """Load bootstrap data (teams, players, gameweek info)."""
        cache_key = "bootstrap"
        cached = self.cache.get('fpl_api', cache_key)

        if cached:
            data = cached
            logger.debug("Using cached bootstrap data")
        else:
            logger.info("Fetching bootstrap data from FPL API...")
            response = requests.get(FPL_BOOTSTRAP_URL, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            self.cache.set('fpl_api', cache_key, data)

        # Parse teams
        self._teams = {}
        for team in data['teams']:
            self._teams[team['id']] = TeamData(
                team_id=team['id'],
                name=team['name'],
                short_name=team['short_name'],
                strength_home=team['strength_overall_home'],
                strength_away=team['strength_overall_away'],
                strength_attack_home=team['strength_attack_home'],
                strength_attack_away=team['strength_attack_away'],
                strength_defence_home=team['strength_defence_home'],
                strength_defence_away=team['strength_defence_away'],
            )

        # Parse current gameweek
        for event in data['events']:
            if event['is_current']:
                self._current_gw = event['id']
                break

        # Parse players
        self._players = {}
        for player in data['elements']:
            team = self._teams.get(player['team'])
            team_name = team.name if team else 'Unknown'

            minutes = player['minutes']
            per_90_factor = minutes / 90 if minutes > 0 else 1

            player_data = PlayerData(
                player_id=player['id'],
                name=f"{player['first_name']} {player['second_name']}",
                web_name=player['web_name'],
                team_id=player['team'],
                team=team_name,
                position=self.POSITION_MAP.get(player['element_type'], 'MID'),
                price=player['now_cost'] / 10,
                total_points=player['total_points'],
                minutes=minutes,
                goals_scored=player['goals_scored'],
                assists=player['assists'],
                clean_sheets=player['clean_sheets'],
                goals_conceded=player['goals_conceded'],
                yellow_cards=player['yellow_cards'],
                red_cards=player['red_cards'],
                saves=player['saves'],
                bonus=player['bonus'],
                bps=player['bps'],
                influence=float(player['influence']),
                creativity=float(player['creativity']),
                threat=float(player['threat']),
                ict_index=float(player['ict_index']),
                xg=float(player.get('expected_goals', 0) or 0),
                xa=float(player.get('expected_assists', 0) or 0),
                xg_per_90=float(player.get('expected_goals_per_90', 0) or 0),
                xa_per_90=float(player.get('expected_assists_per_90', 0) or 0),
                form=float(player['form']),
                selected_by_percent=float(player['selected_by_percent']),
                chance_of_playing=player.get('chance_of_playing_next_round'),
                news=player.get('news'),
                minutes_per_90=per_90_factor,
                goals_per_90=player['goals_scored'] / per_90_factor if per_90_factor > 0 else 0,
                assists_per_90=player['assists'] / per_90_factor if per_90_factor > 0 else 0,
            )
            self._players[player['id']] = player_data

    def _load_fixtures(self) -> None:
        """Load fixture data."""
        cache_key = "fixtures"
        cached = self.cache.get('fpl_api', cache_key)

        if cached:
            data = cached
            logger.debug("Using cached fixtures data")
        else:
            logger.info("Fetching fixtures from FPL API...")
            response = requests.get(FPL_FIXTURES_URL, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            self.cache.set('fpl_api', cache_key, data)

        self._fixtures = []
        for fixture in data:
            home_team = self._teams.get(fixture['team_h'])
            away_team = self._teams.get(fixture['team_a'])

            kickoff = None
            if fixture.get('kickoff_time'):
                kickoff = datetime.fromisoformat(
                    fixture['kickoff_time'].replace('Z', '+00:00')
                )

            self._fixtures.append(FixtureData(
                fixture_id=fixture['id'],
                gameweek=fixture.get('event', 0),
                home_team_id=fixture['team_h'],
                away_team_id=fixture['team_a'],
                home_team=home_team.name if home_team else 'Unknown',
                away_team=away_team.name if away_team else 'Unknown',
                kickoff_time=kickoff,
                home_difficulty=fixture['team_h_difficulty'],
                away_difficulty=fixture['team_a_difficulty'],
                finished=fixture['finished'],
                home_score=fixture.get('team_h_score'),
                away_score=fixture.get('team_a_score'),
            ))

    def get_players_df(self) -> pd.DataFrame:
        """Get all players as DataFrame."""
        if not self._players:
            self.load_all()

        records = []
        for p in self._players.values():
            records.append({
                'player_id': p.player_id,
                'name': p.name,
                'web_name': p.web_name,
                'team_id': p.team_id,
                'team': p.team,
                'position': p.position,
                'price': p.price,
                'total_points': p.total_points,
                'minutes': p.minutes,
                'goals_scored': p.goals_scored,
                'assists': p.assists,
                'clean_sheets': p.clean_sheets,
                'goals_conceded': p.goals_conceded,
                'yellow_cards': p.yellow_cards,
                'red_cards': p.red_cards,
                'saves': p.saves,
                'bonus': p.bonus,
                'bps': p.bps,
                'influence': p.influence,
                'creativity': p.creativity,
                'threat': p.threat,
                'ict_index': p.ict_index,
                'xg': p.xg,
                'xa': p.xa,
                'xg_per_90': p.xg_per_90,
                'xa_per_90': p.xa_per_90,
                'form': p.form,
                'selected_by_percent': p.selected_by_percent,
                'chance_of_playing': p.chance_of_playing,
                'news': p.news,
            })

        return pd.DataFrame(records)

    def get_fixtures_df(self, gameweek: Optional[int] = None) -> pd.DataFrame:
        """
        Get fixtures as DataFrame.

        Args:
            gameweek: Filter to specific gameweek (None for all)
        """
        if not self._fixtures:
            self.load_all()

        records = []
        for f in self._fixtures:
            if gameweek is not None and f.gameweek != gameweek:
                continue

            records.append({
                'fixture_id': f.fixture_id,
                'gameweek': f.gameweek,
                'home_team_id': f.home_team_id,
                'away_team_id': f.away_team_id,
                'home_team': f.home_team,
                'away_team': f.away_team,
                'kickoff_time': f.kickoff_time,
                'home_difficulty': f.home_difficulty,
                'away_difficulty': f.away_difficulty,
                'finished': f.finished,
                'home_score': f.home_score,
                'away_score': f.away_score,
            })

        return pd.DataFrame(records)

    def get_team_by_name(self, name: str) -> Optional[TeamData]:
        """Get team by name (case-insensitive)."""
        name_lower = name.lower()
        for team in self._teams.values():
            if team.name.lower() == name_lower or team.short_name.lower() == name_lower:
                return team
        return None

    def get_player(self, player_id: int) -> Optional[PlayerData]:
        """Get player by ID."""
        return self._players.get(player_id)

    def get_players_by_team(self, team: str) -> List[PlayerData]:
        """Get all players for a team."""
        return [p for p in self._players.values() if p.team == team]

    def get_upcoming_fixtures(
        self,
        n_gameweeks: int = 5,
    ) -> pd.DataFrame:
        """
        Get upcoming fixtures for next N gameweeks.

        Returns DataFrame with fixture difficulty ratings.
        """
        current_gw = self._current_gw
        end_gw = current_gw + n_gameweeks

        return self.get_fixtures_df().query(
            f"gameweek >= {current_gw} and gameweek < {end_gw} and not finished"
        )

    def get_historical_matches(self) -> pd.DataFrame:
        """
        Get completed matches for Dixon-Coles training.

        Returns DataFrame with: home_team, away_team, home_goals, away_goals, date
        """
        fixtures = self.get_fixtures_df()
        completed = fixtures[fixtures['finished'] == True].copy()

        if completed.empty:
            return pd.DataFrame()

        return completed.rename(columns={
            'home_score': 'home_goals',
            'away_score': 'away_goals',
            'kickoff_time': 'date',
        })[['home_team', 'away_team', 'home_goals', 'away_goals', 'date']]

    @property
    def current_gameweek(self) -> int:
        """Get current gameweek."""
        return self._current_gw

    @property
    def teams(self) -> Dict[int, TeamData]:
        """Get all teams."""
        if not self._teams:
            self.load_all()
        return self._teams

    @property
    def players(self) -> Dict[int, PlayerData]:
        """Get all players."""
        if not self._players:
            self.load_all()
        return self._players
