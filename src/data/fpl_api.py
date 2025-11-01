"""
FPL API Data Collector Module
Handles fetching data from the official Fantasy Premier League API
"""

import asyncio
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import aiohttp
import pandas as pd
from ratelimit import limits, sleep_and_retry

logger = logging.getLogger(__name__)


class FPLAPICollector:
    """Collector for Fantasy Premier League API data"""

    BASE_URL = "https://fantasy.premierleague.com/api"

    # API Endpoints
    ENDPOINTS = {
        "bootstrap": "/bootstrap-static/",
        "fixtures": "/fixtures/",
        "player": "/element-summary/{player_id}/",
        "live": "/event/{event_id}/live/",
        "history": "/entry/{team_id}/history/",
        "picks": "/entry/{team_id}/event/{event_id}/picks/",
    }

    def __init__(self, cache_dir: str = "cache/fpl"):
        """Initialize FPL API collector

        Args:
            cache_dir: Directory for caching API responses
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.session = None
        self._bootstrap_data = None
        self._last_fetch_time = {}

    async def __aenter__(self):
        """Async context manager entry"""
        self.session = aiohttp.ClientSession()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        if self.session:
            await self.session.close()

    @sleep_and_retry
    @limits(calls=60, period=60)  # 60 requests per minute
    async def _fetch(self, url: str) -> dict:
        """Fetch data from URL with rate limiting

        Args:
            url: URL to fetch

        Returns:
            JSON response as dictionary
        """
        if not self.session:
            self.session = aiohttp.ClientSession()

        try:
            async with self.session.get(url) as response:
                response.raise_for_status()
                data = await response.json()
                logger.info(f"Successfully fetched data from {url}")
                return data
        except aiohttp.ClientError as e:
            logger.error(f"Error fetching {url}: {e}")
            raise

    def _get_cache_path(self, endpoint: str, params: str = "") -> Path:
        """Get cache file path for endpoint

        Args:
            endpoint: API endpoint name
            params: Additional parameters for cache key

        Returns:
            Path to cache file
        """
        timestamp = datetime.now().strftime("%Y%m%d")
        filename = (
            f"{endpoint}_{params}_{timestamp}.json" if params else f"{endpoint}_{timestamp}.json"
        )
        return self.cache_dir / filename

    def _load_from_cache(self, cache_path: Path, max_age_hours: int = 4) -> Optional[dict]:
        """Load data from cache if fresh enough

        Args:
            cache_path: Path to cache file
            max_age_hours: Maximum cache age in hours

        Returns:
            Cached data or None if stale/missing
        """
        if not cache_path.exists():
            return None

        # Check cache age
        cache_age = datetime.now() - datetime.fromtimestamp(cache_path.stat().st_mtime)
        if cache_age > timedelta(hours=max_age_hours):
            logger.info(f"Cache {cache_path} is stale (age: {cache_age})")
            return None

        try:
            with open(cache_path) as f:
                logger.info(f"Loading from cache: {cache_path}")
                return json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            logger.error(f"Error loading cache {cache_path}: {e}")
            return None

    def _save_to_cache(self, data: dict, cache_path: Path):
        """Save data to cache

        Args:
            data: Data to cache
            cache_path: Path to cache file
        """
        try:
            with open(cache_path, "w") as f:
                json.dump(data, f, indent=2)
            logger.info(f"Saved to cache: {cache_path}")
        except OSError as e:
            logger.error(f"Error saving cache {cache_path}: {e}")

    async def get_bootstrap_data(self, use_cache: bool = True) -> dict:
        """Get bootstrap static data (players, teams, gameweeks)

        Args:
            use_cache: Whether to use cached data

        Returns:
            Bootstrap data dictionary
        """
        cache_path = self._get_cache_path("bootstrap")

        if use_cache:
            cached_data = self._load_from_cache(cache_path)
            if cached_data:
                self._bootstrap_data = cached_data
                return cached_data

        url = f"{self.BASE_URL}{self.ENDPOINTS['bootstrap']}"
        data = await self._fetch(url)

        self._save_to_cache(data, cache_path)
        self._bootstrap_data = data
        return data

    async def get_fixtures(
        self, gameweek: Optional[int] = None, use_cache: bool = True
    ) -> list[dict]:
        """Get fixtures data

        Args:
            gameweek: Specific gameweek to fetch (None for all)
            use_cache: Whether to use cached data

        Returns:
            List of fixture dictionaries
        """
        params = f"gw{gameweek}" if gameweek else "all"
        cache_path = self._get_cache_path("fixtures", params)

        if use_cache:
            cached_data = self._load_from_cache(cache_path)
            if cached_data:
                return cached_data

        url = f"{self.BASE_URL}{self.ENDPOINTS['fixtures']}"
        if gameweek:
            url += f"?event={gameweek}"

        data = await self._fetch(url)
        self._save_to_cache(data, cache_path)
        return data

    async def get_player_history(self, player_id: int, use_cache: bool = True) -> dict:
        """Get detailed player history

        Args:
            player_id: FPL player ID
            use_cache: Whether to use cached data

        Returns:
            Player history dictionary
        """
        cache_path = self._get_cache_path("player", str(player_id))

        if use_cache:
            cached_data = self._load_from_cache(cache_path, max_age_hours=24)
            if cached_data:
                return cached_data

        url = f"{self.BASE_URL}/element-summary/{player_id}/"
        data = await self._fetch(url)

        self._save_to_cache(data, cache_path)
        return data

    async def get_live_gameweek(self, gameweek: int, use_cache: bool = True) -> dict:
        """Get live gameweek data

        Args:
            gameweek: Gameweek number
            use_cache: Whether to use cached data

        Returns:
            Live gameweek data dictionary
        """
        cache_path = self._get_cache_path("live", f"gw{gameweek}")

        if use_cache:
            # Live data cache should be shorter
            cached_data = self._load_from_cache(cache_path, max_age_hours=1)
            if cached_data:
                return cached_data

        url = f"{self.BASE_URL}/event/{gameweek}/live/"
        data = await self._fetch(url)

        self._save_to_cache(data, cache_path)
        return data

    def process_players_data(self, bootstrap_data: dict) -> pd.DataFrame:
        """Process players data from bootstrap into DataFrame

        Args:
            bootstrap_data: Bootstrap API response

        Returns:
            DataFrame with processed player data
        """
        players_df = pd.DataFrame(bootstrap_data["elements"])
        teams_df = pd.DataFrame(bootstrap_data["teams"])
        positions_df = pd.DataFrame(bootstrap_data["element_types"])

        # Merge team names
        players_df = players_df.merge(
            teams_df[["id", "name", "short_name"]],
            left_on="team",
            right_on="id",
            suffixes=("", "_team"),
        )

        # Merge position names
        players_df = players_df.merge(
            positions_df[["id", "singular_name_short"]],
            left_on="element_type",
            right_on="id",
            suffixes=("", "_position"),
        )

        # Rename columns for clarity
        players_df.rename(
            columns={
                "singular_name_short": "position",
                "name": "team_name",
                "short_name": "team_short",
            },
            inplace=True,
        )

        # Map GKP to GK for consistency across the codebase
        players_df["position"] = players_df["position"].replace("GKP", "GK")

        # Convert cost from tenths to actual value
        players_df["price"] = players_df["now_cost"] / 10.0
        players_df["price_change"] = players_df["cost_change_event"] / 10.0

        # Select important columns
        important_cols = [
            "id",
            "web_name",
            "first_name",
            "second_name",
            "position",
            "team",
            "team_name",
            "team_short",
            "price",
            "price_change",
            "total_points",
            "event_points",
            "points_per_game",
            "form",
            "selected_by_percent",
            "minutes",
            "goals_scored",
            "assists",
            "clean_sheets",
            "goals_conceded",
            "own_goals",
            "penalties_saved",
            "penalties_missed",
            "yellow_cards",
            "red_cards",
            "saves",
            "bonus",
            "bps",
            "influence",
            "creativity",
            "threat",
            "ict_index",
            "expected_goals",
            "expected_assists",
            "expected_goal_involvements",
            "expected_goals_conceded",
            "value_form",
            "value_season",
            "transfers_in",
            "transfers_out",
            "transfers_in_event",
            "transfers_out_event",
            "chance_of_playing_next_round",
            "news",
            "news_added",
            "status",
        ]

        # Filter to available columns
        available_cols = [col for col in important_cols if col in players_df.columns]
        players_df = players_df[available_cols]

        # Convert percentage strings to floats
        if "selected_by_percent" in players_df.columns:
            players_df["selected_by_percent"] = pd.to_numeric(
                players_df["selected_by_percent"], errors="coerce"
            )

        logger.info(f"Processed {len(players_df)} players")
        return players_df

    async def get_player_gameweek_history(self, player_id: int) -> pd.DataFrame:
        """Fetch per-gameweek history for a specific player

        Args:
            player_id: FPL player ID

        Returns:
            DataFrame with gameweek-by-gameweek stats
        """
        cache_path = self.cache_dir / f"player_{player_id}_history.json"

        # Check cache first
        if cache_path.exists():
            cache_age = datetime.now() - datetime.fromtimestamp(cache_path.stat().st_mtime)
            if cache_age < timedelta(hours=24):
                with open(cache_path, 'r') as f:
                    data = json.load(f)
                    if 'history' in data and data['history']:
                        return pd.DataFrame(data['history'])

        # Fetch from API
        url = f"{self.BASE_URL}/element-summary/{player_id}/"
        data = await self._fetch(url)

        # Save to cache
        self._save_to_cache(data, cache_path)

        # Return history DataFrame
        if 'history' in data and data['history']:
            return pd.DataFrame(data['history'])
        else:
            return pd.DataFrame()

    async def get_all_players_gameweek_data(self, gameweek: int, bootstrap_data: dict) -> pd.DataFrame:
        """Fetch single-gameweek data for all players

        CRITICAL: This extracts per-gameweek stats, NOT cumulative season totals.

        Args:
            gameweek: Target gameweek number
            bootstrap_data: Bootstrap data with player list

        Returns:
            DataFrame with single-gameweek stats for all players
        """
        logger.info(f"Fetching gameweek {gameweek} data for all players...")

        players_list = bootstrap_data['elements']
        all_player_data = []

        # Fetch in batches to avoid overwhelming the API
        batch_size = 50
        for i in range(0, len(players_list), batch_size):
            batch = players_list[i:i + batch_size]
            tasks = []

            for player in batch:
                player_id = player['id']
                tasks.append(self.get_player_gameweek_history(player_id))

            # Execute batch
            batch_results = await asyncio.gather(*tasks, return_exceptions=True)

            # Process results
            for idx, result in enumerate(batch_results):
                player = batch[idx]

                if isinstance(result, Exception):
                    logger.warning(f"Failed to fetch history for player {player['id']}: {result}")
                    continue

                if result.empty:
                    continue

                # Filter to target gameweek
                gw_data = result[result['round'] == gameweek]

                if not gw_data.empty:
                    # Add player metadata
                    gw_data = gw_data.copy()
                    gw_data['player_id'] = player['id']
                    gw_data['player_name'] = player['web_name']
                    gw_data['team'] = player['team']
                    gw_data['element_type'] = player['element_type']
                    gw_data['price'] = player['now_cost'] / 10.0

                    all_player_data.append(gw_data)

            logger.info(f"Processed batch {i//batch_size + 1}/{(len(players_list) + batch_size - 1)//batch_size}")

        if not all_player_data:
            logger.error(f"No gameweek data found for GW{gameweek}")
            return pd.DataFrame()

        # Combine all player data
        combined_df = pd.concat(all_player_data, ignore_index=True)

        logger.info(f"Fetched gameweek {gameweek} data for {len(combined_df)} player records")
        return combined_df

    def process_fixtures_data(self, fixtures: list[dict]) -> pd.DataFrame:
        """Process fixtures data into DataFrame

        Args:
            fixtures: List of fixture dictionaries

        Returns:
            DataFrame with processed fixtures
        """
        fixtures_df = pd.DataFrame(fixtures)

        # Convert kickoff time
        if "kickoff_time" in fixtures_df.columns:
            fixtures_df["kickoff_time"] = pd.to_datetime(fixtures_df["kickoff_time"])

        # Add useful columns
        if "team_h_difficulty" in fixtures_df.columns:
            fixtures_df["home_difficulty"] = fixtures_df["team_h_difficulty"]
            fixtures_df["away_difficulty"] = fixtures_df["team_a_difficulty"]

        logger.info(f"Processed {len(fixtures_df)} fixtures")
        return fixtures_df

    async def get_gameweek_data(self, gameweek: int) -> dict[str, pd.DataFrame]:
        """Get all data for a specific gameweek

        Args:
            gameweek: Gameweek number

        Returns:
            Dictionary with DataFrames for players, fixtures, and live data
        """
        # Get bootstrap data if not already loaded
        if not self._bootstrap_data:
            self._bootstrap_data = await self.get_bootstrap_data()

        # Get fixtures for gameweek
        fixtures = await self.get_fixtures(gameweek)

        # Get live data if available
        try:
            live_data = await self.get_live_gameweek(gameweek)
        except Exception as e:
            logger.warning(f"Could not get live data for GW{gameweek}: {e}")
            live_data = None

        # Process into DataFrames
        result = {
            "players": self.process_players_data(self._bootstrap_data),
            "fixtures": self.process_fixtures_data(fixtures),
        }

        if live_data:
            result["live"] = pd.DataFrame(live_data.get("elements", []))

        return result

    async def get_team_history(self, team_id: int, use_cache: bool = True) -> dict:
        """Get team's historical data and season performance

        Args:
            team_id: FPL team ID
            use_cache: Whether to use cached data

        Returns:
            Team history dictionary containing current team, past seasons, chips, etc.
        """
        cache_path = self._get_cache_path("team_history", str(team_id))

        if use_cache:
            cached_data = self._load_from_cache(cache_path, max_age_hours=4)
            if cached_data:
                return cached_data

        url = f"{self.BASE_URL}/entry/{team_id}/history/"
        try:
            data = await self._fetch(url)
            self._save_to_cache(data, cache_path)
            return data
        except aiohttp.ClientError as e:
            logger.error(f"Error fetching team history for ID {team_id}: {e}")
            raise ValueError(f"Could not fetch team {team_id}. Team may be private or ID is invalid.")

    async def get_team_entry(self, team_id: int, use_cache: bool = True) -> dict:
        """Get team's entry data including name and manager

        Args:
            team_id: FPL team ID
            use_cache: Whether to use cached data

        Returns:
            Team entry dictionary containing team name, manager name, etc.
        """
        cache_path = self._get_cache_path("team_entry", str(team_id))

        if use_cache:
            cached_data = self._load_from_cache(cache_path, max_age_hours=4)
            if cached_data:
                return cached_data

        url = f"{self.BASE_URL}/entry/{team_id}/"
        try:
            data = await self._fetch(url)
            self._save_to_cache(data, cache_path)
            return data
        except aiohttp.ClientError as e:
            logger.error(f"Error fetching team entry for ID {team_id}: {e}")
            return None

    async def get_team_picks(self, team_id: int, gameweek: int, use_cache: bool = True) -> dict:
        """Get team's picks for a specific gameweek

        Args:
            team_id: FPL team ID
            gameweek: Gameweek number
            use_cache: Whether to use cached data

        Returns:
            Team picks dictionary containing squad, captain, transfers, etc.
        """
        cache_path = self._get_cache_path("team_picks", f"{team_id}_gw{gameweek}")

        if use_cache:
            cached_data = self._load_from_cache(cache_path, max_age_hours=2)
            if cached_data:
                return cached_data

        url = f"{self.BASE_URL}/entry/{team_id}/event/{gameweek}/picks/"
        try:
            data = await self._fetch(url)
            self._save_to_cache(data, cache_path)
            return data
        except aiohttp.ClientError as e:
            logger.error(f"Error fetching team picks for ID {team_id}, GW {gameweek}: {e}")
            raise ValueError(f"Could not fetch team picks for team {team_id} in GW {gameweek}")

    async def get_team_bank_balance(self, team_id: int, gameweek: int, use_cache: bool = True) -> float:
        """Get team's available bank balance in millions (£m)

        Args:
            team_id: FPL team ID
            gameweek: Gameweek number to get balance for
            use_cache: Whether to use cached data

        Returns:
            Available bank balance in millions (e.g., 0.5 = £0.5m)

        Raises:
            ValueError: If team picks data unavailable
        """
        picks_data = await self.get_team_picks(team_id, gameweek, use_cache)

        if not picks_data or 'entry_history' not in picks_data:
            raise ValueError(f"Could not fetch bank balance for team {team_id} in GW {gameweek}")

        # Bank is stored in tenths (e.g., 5 = £0.5m)
        bank_tenths = picks_data['entry_history'].get('bank', 0)
        bank_millions = bank_tenths / 10.0

        logger.info(f"Team {team_id} bank balance (GW{gameweek}): £{bank_millions:.1f}m")
        return bank_millions

    async def get_current_team(self, team_id: int, use_cache: bool = True) -> dict:
        """Get team's current squad (latest gameweek)

        Args:
            team_id: FPL team ID
            use_cache: Whether to use cached data

        Returns:
            Dictionary with team picks and metadata for current gameweek
        """
        # First get bootstrap data to find current gameweek
        if not self._bootstrap_data:
            self._bootstrap_data = await self.get_bootstrap_data()

        # Find current gameweek
        current_gw = None
        for event in self._bootstrap_data["events"]:
            if event["is_current"]:
                current_gw = event["id"]
                break

        if not current_gw:
            # If no current gameweek, find the latest finished one
            for event in reversed(self._bootstrap_data["events"]):
                if event["finished"]:
                    current_gw = event["id"]
                    break

        if not current_gw:
            raise ValueError("Could not determine current gameweek")

        logger.info(f"Fetching team {team_id} for gameweek {current_gw}")
        return await self.get_team_picks(team_id, current_gw, use_cache)

    def transform_api_team_to_myteam(self, team_picks_data: dict, team_history_data: dict, team_entry_data: dict = None) -> dict:
        """Transform FPL API team data to MyTeam structure

        Args:
            team_picks_data: Response from get_team_picks or get_current_team
            team_history_data: Response from get_team_history
            team_entry_data: Response from get_team_entry (optional)

        Returns:
            Dictionary with MyTeam-compatible structure
        """
        # Extract player IDs from picks
        player_ids = [pick["element"] for pick in team_picks_data.get("picks", [])]

        # Find captain and vice-captain
        captain_id = None
        vice_captain_id = None
        for pick in team_picks_data.get("picks", []):
            if pick.get("is_captain"):
                captain_id = pick["element"]
            if pick.get("is_vice_captain"):
                vice_captain_id = pick["element"]

        # Calculate bank balance
        # Team value includes bank money
        entry_history = team_picks_data.get("entry_history", {})
        bank = entry_history.get("bank", 0) / 10.0  # Convert from tenths to actual value

        # Get chip availability from history
        chips_used = set()
        for chip in team_history_data.get("chips", []):
            chips_used.add(chip["name"])

        # Extract team metadata - prefer team_entry_data if available
        if team_entry_data:
            team_name = team_entry_data.get("name", "Unknown Team")
            manager_name = f"{team_entry_data.get('player_first_name', '')} {team_entry_data.get('player_last_name', '')}".strip() or "Unknown Manager"
        else:
            # Fallback to team_history_data
            entry_data = team_history_data.get("entry", {})
            team_name = entry_data.get("name", "Unknown Team")
            manager_name = f"{entry_data.get('player_first_name', '')} {entry_data.get('player_last_name', '')}".strip() or "Unknown Manager"

        # Extract team metadata
        return {
            "players": player_ids,
            "captain": captain_id,
            "vice_captain": vice_captain_id,
            "bank": bank,
            # Free transfers: FPL API doesn't provide this directly
            # Need to calculate based on transfer history
            # For now, return None so the UI can ask the user
            "free_transfers": None,
            "wildcard_available": "wildcard" not in chips_used,
            "free_hit_available": "freehit" not in chips_used,
            "bench_boost_available": "bboost" not in chips_used,
            "triple_captain_available": "3xc" not in chips_used,
            "team_value": entry_history.get("value", 1000) / 10.0,
            "total_points": entry_history.get("total_points", 0),
            "gameweek_points": entry_history.get("points", 0),
            "overall_rank": entry_history.get("overall_rank", None),
            "team_name": team_name,
            "manager_name": manager_name
        }

    def extract_single_gameweek_stats(self, player_history: dict, gameweek: int) -> dict:
        """Extract single gameweek statistics from player history

        CRITICAL: This extracts ONLY the specified gameweek's performance,
        not cumulative season stats. This prevents data leakage in model training.

        Args:
            player_history: Response from get_player_history()
            gameweek: Gameweek number to extract

        Returns:
            Dictionary with single-gameweek stats or None if not found
        """
        # Player history contains 'history' list with per-gameweek data
        history_list = player_history.get('history', [])

        for gw_data in history_list:
            if gw_data.get('round') == gameweek:
                # Extract ONLY single gameweek stats (not cumulative)
                return {
                    'gameweek_points': gw_data.get('total_points', 0),  # Points in THIS gameweek only
                    'minutes': gw_data.get('minutes', 0),
                    'goals_scored': gw_data.get('goals_scored', 0),
                    'assists': gw_data.get('assists', 0),
                    'clean_sheets': gw_data.get('clean_sheets', 0),
                    'goals_conceded': gw_data.get('goals_conceded', 0),
                    'own_goals': gw_data.get('own_goals', 0),
                    'penalties_saved': gw_data.get('penalties_saved', 0),
                    'penalties_missed': gw_data.get('penalties_missed', 0),
                    'yellow_cards': gw_data.get('yellow_cards', 0),
                    'red_cards': gw_data.get('red_cards', 0),
                    'saves': gw_data.get('saves', 0),
                    'bonus': gw_data.get('bonus', 0),
                    'bps': gw_data.get('bps', 0),
                    'influence': gw_data.get('influence', '0.0'),
                    'creativity': gw_data.get('creativity', '0.0'),
                    'threat': gw_data.get('threat', '0.0'),
                    'ict_index': gw_data.get('ict_index', '0.0'),
                    'expected_goals': gw_data.get('expected_goals', '0.0'),
                    'expected_assists': gw_data.get('expected_assists', '0.0'),
                    'expected_goal_involvements': gw_data.get('expected_goal_involvements', '0.0'),
                    'expected_goals_conceded': gw_data.get('expected_goals_conceded', '0.0'),
                    'value': gw_data.get('value', 0),
                    'transfers_balance': gw_data.get('transfers_balance', 0),
                    'selected': gw_data.get('selected', 0),
                    'transfers_in': gw_data.get('transfers_in', 0),
                    'transfers_out': gw_data.get('transfers_out', 0),
                }

        # If gameweek not found in history, return None
        logger.warning(f"Gameweek {gameweek} not found in player history")
        return None

    async def get_players_gameweek_data(self, gameweek: int, use_cache: bool = True) -> pd.DataFrame:
        """Get all players' single-gameweek statistics (NOT cumulative)

        CRITICAL FIX: This method fetches individual gameweek performance for each player,
        preventing data leakage from cumulative season stats.

        Args:
            gameweek: Gameweek number
            use_cache: Whether to use cached data

        Returns:
            DataFrame with single-gameweek stats for all players
        """
        # Get bootstrap for player IDs and metadata
        if not self._bootstrap_data:
            self._bootstrap_data = await self.get_bootstrap_data()

        players_list = []
        player_ids = [p['id'] for p in self._bootstrap_data['elements']]
        total_players = len(player_ids)

        logger.info(f"Fetching single-gameweek data for {total_players} players (GW{gameweek})")

        # Batch processing to avoid overwhelming API
        batch_size = 50
        for i in range(0, total_players, batch_size):
            batch = player_ids[i:i+batch_size]

            for player_id in batch:
                try:
                    # Get player history
                    history = await self.get_player_history(player_id, use_cache)

                    # Extract THIS gameweek's stats only
                    gw_stats = self.extract_single_gameweek_stats(history, gameweek)

                    if gw_stats:
                        # Add player metadata from bootstrap
                        player_info = next((p for p in self._bootstrap_data['elements'] if p['id'] == player_id), None)
                        if player_info:
                            gw_stats.update({
                                'player_id': player_id,
                                'web_name': player_info['web_name'],
                                'first_name': player_info['first_name'],
                                'second_name': player_info['second_name'],
                                'team': player_info['team'],
                                'element_type': player_info['element_type'],
                                'now_cost': player_info['now_cost'],
                                'form': player_info.get('form', '0.0'),
                                'selected_by_percent': player_info.get('selected_by_percent', '0.0'),
                                'news': player_info.get('news', ''),
                                'chance_of_playing_next_round': player_info.get('chance_of_playing_next_round', None),
                            })
                            players_list.append(gw_stats)

                except Exception as e:
                    logger.debug(f"Could not fetch player {player_id} for GW{gameweek}: {e}")
                    continue

            # Small delay between batches
            await asyncio.sleep(0.5)
            logger.info(f"Processed {min(i+batch_size, total_players)}/{total_players} players")

        if not players_list:
            logger.error(f"No player data found for GW{gameweek}")
            return pd.DataFrame()

        # Convert to DataFrame
        df = pd.DataFrame(players_list)

        # Add position names
        # CRITICAL FIX: Don't include positions_df["id"] in merge to avoid overwriting player IDs!
        # The positions_df "id" column (1=GK, 2=DEF, 3=MID, 4=FWD) was overwriting actual player IDs
        positions_df = pd.DataFrame(self._bootstrap_data["element_types"])
        df = df.merge(
            positions_df[["id", "singular_name_short"]],  # Keep id for merge key
            left_on="element_type",
            right_on="id",
            how="left",
            suffixes=("", "_postype"),  # Suffix position type id to avoid overwriting player id
        )
        df.rename(columns={"singular_name_short": "position"}, inplace=True)

        # Drop the position type id column (it overwrote our player_id!)
        if "id" in df.columns and "player_id" in df.columns:
            df.drop(columns=["id"], inplace=True)
            df.rename(columns={"player_id": "id"}, inplace=True)  # Restore player_id as id
        df["position"] = df["position"].replace("GKP", "GK")

        # Add team names
        teams_df = pd.DataFrame(self._bootstrap_data["teams"])
        df = df.merge(
            teams_df[["id", "name", "short_name"]],
            left_on="team",
            right_on="id",
            how="left",
            suffixes=("", "_team"),
        )
        df.rename(columns={"name": "team_name", "short_name": "team_short"}, inplace=True)

        # Convert price
        df["price"] = df["now_cost"] / 10.0

        # CRITICAL FIX: Add cumulative season stats from bootstrap
        # This ensures 'total_points' (season cumulative) exists alongside 'gameweek_points' (single-GW)
        # Both are needed: gameweek_points for predictions, total_points for value calculations
        bootstrap_players = pd.DataFrame(self._bootstrap_data['elements'])
        cumulative_cols = ['id', 'total_points', 'points_per_game']

        if all(col in bootstrap_players.columns for col in cumulative_cols):
            df = df.merge(
                bootstrap_players[cumulative_cols],
                left_on='id',  # Use 'id' (which is now the player_id after our fix)
                right_on='id',
                how='left',
                suffixes=('', '_bootstrap')
            )
            # Drop duplicate id column from bootstrap
            if 'id_bootstrap' in df.columns:
                df.drop(columns=['id_bootstrap'], inplace=True)

            # CRITICAL FIX: Handle NaN values from failed joins (e.g., stale cache, new transfers)
            # Fill NaN with 0 to prevent silent data corruption in value calculations
            nan_total_points = df['total_points'].isna().sum()
            nan_ppg = df['points_per_game'].isna().sum()

            df['total_points'] = df['total_points'].fillna(0)
            df['points_per_game'] = df['points_per_game'].fillna(0.0)

            if nan_total_points > 0 or nan_ppg > 0:
                logger.warning(
                    f"{nan_total_points} players had missing total_points, "
                    f"{nan_ppg} had missing points_per_game - set to 0 (likely stale cache or new transfers)"
                )

            logger.info(f"Added cumulative season stats (total_points) from bootstrap for {len(df)} players")
        else:
            logger.warning("Could not add cumulative stats: required columns missing from bootstrap")
            # Set default values to prevent downstream errors
            df['total_points'] = 0
            df['points_per_game'] = 0.0

        # Convert string numbers to float
        numeric_cols = ['influence', 'creativity', 'threat', 'ict_index', 'expected_goals',
                       'expected_assists', 'expected_goal_involvements', 'expected_goals_conceded', 'form']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)

        logger.info(f"Successfully extracted single-gameweek data for {len(df)} players")
        return df


    async def fetch_historical_season(self, season: str = "2024-25") -> pd.DataFrame:
        """Fetch complete historical data for a season

        Args:
            season: Season identifier (e.g., "2024-25")

        Returns:
            DataFrame with all player-gameweek combinations
        """
        all_gameweeks = []

        # Get bootstrap data
        bootstrap = await self.get_bootstrap_data()
        total_gameweeks = len(bootstrap["events"])

        logger.info(f"Fetching {total_gameweeks} gameweeks for season {season}")

        for gw in range(1, total_gameweeks + 1):
            logger.info(f"Processing gameweek {gw}/{total_gameweeks}")

            try:
                gw_data = await self.get_gameweek_data(gw)
                players_df = gw_data["players"].copy()
                players_df["gameweek"] = gw
                players_df["season"] = season
                all_gameweeks.append(players_df)

                # Small delay to avoid overwhelming the API
                await asyncio.sleep(0.5)

            except Exception as e:
                logger.error(f"Error fetching GW{gw}: {e}")
                continue

        if all_gameweeks:
            full_df = pd.concat(all_gameweeks, ignore_index=True)
            logger.info(f"Successfully fetched {len(full_df)} player-gameweek records")
            return full_df
        else:
            logger.error("No gameweek data could be fetched")
            return pd.DataFrame()


async def test_fpl_collector():
    """Test function for FPL API collector"""
    async with FPLAPICollector() as collector:
        # Test bootstrap data
        bootstrap = await collector.get_bootstrap_data()
        print(f"Found {len(bootstrap['elements'])} players")
        print(f"Found {len(bootstrap['teams'])} teams")
        print(f"Found {len(bootstrap['events'])} gameweeks")

        # Test processing players
        players_df = collector.process_players_data(bootstrap)
        print("\nTop 5 players by total points:")
        print(players_df.nlargest(5, "total_points")[["web_name", "total_points", "price"]])

        # Test fixtures
        fixtures = await collector.get_fixtures(gameweek=1)
        if fixtures:
            fixtures_df = collector.process_fixtures_data(fixtures)
            print(f"\nGameweek 1 has {len(fixtures_df)} fixtures")

        return players_df


if __name__ == "__main__":
    # Run test
    asyncio.run(test_fpl_collector())
