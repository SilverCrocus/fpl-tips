"""
Odds Fetcher

Adapter to integrate existing odds API with v2's OddsData format.
"""

import asyncio
import logging
from typing import Dict, List, Optional
from dataclasses import dataclass

from .odds_integrator import OddsData
from ..data.cache_manager import CacheManager

logger = logging.getLogger(__name__)


@dataclass
class MatchOdds:
    """Betting odds for a match."""
    event_id: str
    home_team: str
    away_team: str
    home_win_odds: float
    draw_odds: float
    away_win_odds: float
    over_2_5_odds: Optional[float] = None
    under_2_5_odds: Optional[float] = None
    btts_yes_odds: Optional[float] = None  # Both teams to score
    btts_no_odds: Optional[float] = None
    player_scorer_odds: Dict[str, float] = None  # player_name -> anytime scorer odds


class OddsFetcher:
    """
    Fetches and adapts betting odds for v2 integration.

    Uses the existing PlayerPropsCollector from src/data/odds_api.py
    and converts to v2's OddsData format.
    """

    def __init__(
        self,
        cache: Optional[CacheManager] = None,
    ):
        """
        Initialize odds fetcher.

        Args:
            cache: CacheManager for caching
        """
        self.cache = cache or CacheManager()
        self._collector = None

    async def _get_collector(self):
        """Lazy initialization of collector."""
        if self._collector is None:
            try:
                from src.data.odds_api import PlayerPropsCollector
                self._collector = PlayerPropsCollector()
            except ImportError:
                logger.error("Could not import PlayerPropsCollector")
                raise
        return self._collector

    async def fetch_match_odds(self) -> List[MatchOdds]:
        """
        Fetch odds for all upcoming EPL matches.

        Returns:
            List of MatchOdds for each fixture
        """
        collector = await self._get_collector()

        async with collector:
            # Get upcoming matches
            matches = await collector.get_upcoming_matches()

            if not matches:
                logger.warning("No upcoming matches found")
                return []

            result = []

            for match in matches:
                event_id = match.get('id')
                home_team = match.get('home_team')
                away_team = match.get('away_team')

                # Get h2h odds
                h2h_odds = self._extract_h2h_odds(match)

                # Get player scorer odds
                player_odds = await collector.get_player_goal_scorer_odds(
                    event_id, f"{home_team} vs {away_team}"
                )
                scorer_odds = self._extract_scorer_odds(player_odds)

                # Get team markets (BTTS, totals)
                team_markets = await collector.get_team_markets_odds(
                    event_id, f"{home_team} vs {away_team}"
                )
                btts_odds, totals_odds = self._extract_team_odds(team_markets)

                result.append(MatchOdds(
                    event_id=event_id,
                    home_team=home_team,
                    away_team=away_team,
                    home_win_odds=h2h_odds.get('home', 2.0),
                    draw_odds=h2h_odds.get('draw', 3.5),
                    away_win_odds=h2h_odds.get('away', 3.5),
                    over_2_5_odds=totals_odds.get('over_2.5'),
                    under_2_5_odds=totals_odds.get('under_2.5'),
                    btts_yes_odds=btts_odds.get('yes'),
                    btts_no_odds=btts_odds.get('no'),
                    player_scorer_odds=scorer_odds,
                ))

            logger.info(f"Fetched odds for {len(result)} matches")
            return result

    def _extract_h2h_odds(self, match: dict) -> Dict[str, float]:
        """Extract h2h odds from match data."""
        odds = {'home': 2.0, 'draw': 3.5, 'away': 3.5}

        bookmakers = match.get('bookmakers', [])
        for bookmaker in bookmakers:
            # Prefer TAB, then bet365
            if bookmaker.get('key') in ['tab', 'bet365', 'pinnacle']:
                markets = bookmaker.get('markets', [])
                for market in markets:
                    if market.get('key') == 'h2h':
                        outcomes = market.get('outcomes', [])
                        for outcome in outcomes:
                            name = outcome.get('name', '').lower()
                            price = outcome.get('price', 0)
                            if name == match.get('home_team', '').lower():
                                odds['home'] = price
                            elif name == match.get('away_team', '').lower():
                                odds['away'] = price
                            elif 'draw' in name:
                                odds['draw'] = price
                break  # Use first preferred bookmaker found

        return odds

    def _extract_scorer_odds(self, data: dict) -> Dict[str, float]:
        """Extract anytime goalscorer odds from player props data."""
        scorer_odds = {}

        bookmakers = data.get('bookmakers', [])
        for bookmaker in bookmakers:
            if bookmaker.get('key') in ['tab', 'bet365', 'draftkings']:
                markets = bookmaker.get('markets', [])
                for market in markets:
                    if 'goal_scorer' in market.get('key', '').lower():
                        outcomes = market.get('outcomes', [])
                        for outcome in outcomes:
                            player_name = outcome.get('description', outcome.get('name', ''))
                            price = outcome.get('price', 0)
                            if player_name and price > 1:
                                scorer_odds[player_name] = price
                break

        return scorer_odds

    def _extract_team_odds(self, data: dict) -> tuple:
        """Extract BTTS and totals odds."""
        btts = {}
        totals = {}

        bookmakers = data.get('bookmakers', [])
        for bookmaker in bookmakers:
            if bookmaker.get('key') in ['tab', 'bet365', 'pinnacle']:
                markets = bookmaker.get('markets', [])
                for market in markets:
                    key = market.get('key', '').lower()
                    outcomes = market.get('outcomes', [])

                    if 'btts' in key:
                        for outcome in outcomes:
                            name = outcome.get('name', '').lower()
                            if 'yes' in name:
                                btts['yes'] = outcome.get('price')
                            elif 'no' in name:
                                btts['no'] = outcome.get('price')

                    elif 'totals' in key:
                        for outcome in outcomes:
                            name = outcome.get('name', '').lower()
                            point = outcome.get('point', 2.5)
                            if point == 2.5:
                                if 'over' in name:
                                    totals['over_2.5'] = outcome.get('price')
                                elif 'under' in name:
                                    totals['under_2.5'] = outcome.get('price')
                break

        return btts, totals

    def convert_to_v2_format(
        self,
        match_odds: List[MatchOdds],
        player_id_map: Dict[str, int],  # player_name -> player_id
        player_team_map: Dict[int, str],  # player_id -> team
    ) -> Dict[int, OddsData]:
        """
        Convert fetched odds to v2 OddsData format.

        Args:
            match_odds: List of MatchOdds from fetch_match_odds()
            player_id_map: Mapping from player name to FPL player ID
            player_team_map: Mapping from player ID to team name

        Returns:
            Dict mapping player_id to OddsData
        """
        result = {}

        # Build team -> match odds lookup
        team_odds = {}
        for mo in match_odds:
            team_odds[mo.home_team] = mo
            team_odds[mo.away_team] = mo

        for player_name, player_id in player_id_map.items():
            team = player_team_map.get(player_id)
            if not team:
                continue

            match = team_odds.get(team)
            if not match:
                continue

            # Find player's scorer odds
            scorer_odds = None
            if match.player_scorer_odds:
                # Fuzzy match player name
                for odds_name, odds in match.player_scorer_odds.items():
                    if self._names_match(player_name, odds_name):
                        scorer_odds = odds
                        break

            # Calculate clean sheet odds from BTTS
            cs_odds = None
            if match.btts_no_odds:
                # BTTS No means at least one clean sheet
                # Very rough approximation
                cs_odds = match.btts_no_odds * 1.5  # Adjust factor

            result[player_id] = OddsData(
                player_id=player_id,
                player_name=player_name,
                team=team,
                anytime_scorer_odds=scorer_odds,
                team_win_odds=match.home_win_odds if team == match.home_team else match.away_win_odds,
                team_clean_sheet_odds=cs_odds,
                over_2_5_odds=match.over_2_5_odds,
            )

        logger.info(f"Converted odds for {len(result)} players")
        return result

    def _names_match(self, name1: str, name2: str) -> bool:
        """Check if two player names match (fuzzy)."""
        n1 = name1.lower().replace('.', '').replace('-', ' ')
        n2 = name2.lower().replace('.', '').replace('-', ' ')

        # Direct match
        if n1 == n2:
            return True

        # Last name match
        parts1 = n1.split()
        parts2 = n2.split()
        if parts1[-1] == parts2[-1]:
            return True

        return False


def fetch_odds_sync() -> Dict[int, OddsData]:
    """
    Synchronous wrapper for fetching odds.

    Returns:
        Dict mapping player_id to OddsData
    """
    fetcher = OddsFetcher()

    async def _fetch():
        return await fetcher.fetch_match_odds()

    match_odds = asyncio.run(_fetch())

    # Would need to provide player mappings from DataLoader
    # This is a placeholder - actual implementation would get these from FPL data
    return {}
