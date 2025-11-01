"""
Data Merger Module
Combines FPL, odds, and Elo data into unified dataset
"""

import logging
import sqlite3
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .data_requirements import calculate_elo_diff

logger = logging.getLogger(__name__)


class DataMerger:
    """Merges data from multiple sources into unified dataset"""

    def __init__(self, db_path: str = "data/fpl_data.db"):
        """Initialize data merger

        Args:
            db_path: Path to SQLite database
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = None
        self._initialize_database()

    def _initialize_database(self):
        """Initialize SQLite database with tables"""
        self.conn = sqlite3.connect(self.db_path, isolation_level=None)  # Use autocommit for explicit transaction control

        # Create tables
        queries = [
            """
            CREATE TABLE IF NOT EXISTS player_gameweek_stats (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                player_id INTEGER NOT NULL,
                gameweek INTEGER NOT NULL,
                season TEXT NOT NULL,
                -- Player info
                player_name TEXT,
                position TEXT,
                team INTEGER,
                team_name TEXT,
                team_short TEXT,
                price REAL,
                price_change REAL,
                -- FPL stats
                total_points INTEGER,
                gameweek_points INTEGER,
                minutes INTEGER,
                goals_scored INTEGER,
                assists INTEGER,
                clean_sheets INTEGER,
                goals_conceded INTEGER,
                saves INTEGER,
                bonus INTEGER,
                bps INTEGER,
                -- Advanced stats
                influence REAL,
                creativity REAL,
                threat REAL,
                ict_index REAL,
                expected_goals REAL,
                expected_assists REAL,
                expected_goal_involvements REAL,
                expected_goals_conceded REAL,
                -- Form and selection
                form REAL,
                selected_by_percent REAL,
                transfers_in INTEGER,
                transfers_out INTEGER,
                chance_of_playing_next_round REAL,
                status TEXT,
                -- Betting odds
                odds_goal REAL,
                odds_assist REAL,
                odds_clean_sheet REAL,
                prob_goal REAL,
                prob_assist REAL,
                prob_clean_sheet REAL,
                -- Team context
                team_elo REAL,
                opponent_elo REAL,
                elo_diff REAL,
                fixture_difficulty INTEGER,
                is_home INTEGER,
                -- Derived features
                -- REMOVED forward-looking features (data leakage):
                -- fixture_diff_next2, fixture_diff_next5, easy_fixtures_next5, hard_fixtures_next5
                value_ratio REAL,
                points_per_million REAL,
                recent_form_5 REAL,
                ownership_delta REAL,
                goal_involvement REAL,
                ict_per_90 REAL,
                goals_vs_xg REAL,
                assists_vs_xa REAL,
                is_available INTEGER,
                is_goalkeeper INTEGER,
                is_defender INTEGER,
                is_midfielder INTEGER,
                is_forward INTEGER,
                -- Quality flags
                data_quality REAL,
                has_odds_data INTEGER,
                has_elo_data INTEGER,
                has_goal_odds INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(player_id, gameweek, season)
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_player_gameweek 
            ON player_gameweek_stats(player_id, gameweek, season)
            """,
            """
            CREATE TABLE IF NOT EXISTS teams (
                id INTEGER PRIMARY KEY,
                name TEXT UNIQUE,
                short_name TEXT,
                elo_rating REAL,
                updated_at TIMESTAMP
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS fixtures (
                id INTEGER PRIMARY KEY,
                gameweek INTEGER,
                season TEXT,
                home_team_id INTEGER,
                away_team_id INTEGER,
                home_score INTEGER,
                away_score INTEGER,
                kickoff_time TIMESTAMP,
                finished INTEGER,
                home_difficulty INTEGER,
                away_difficulty INTEGER
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS elo_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                team_id INTEGER,
                gameweek INTEGER,
                season TEXT,
                elo_rating REAL,
                UNIQUE(team_id, gameweek, season)
            )
            """,
        ]

        for query in queries:
            self.conn.execute(query)
        self.conn.commit()

        logger.info(f"Database initialized at {self.db_path}")

    def merge_fpl_and_odds(self, fpl_data: pd.DataFrame, odds_data: pd.DataFrame,
                          clean_sheet_data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Merge FPL data with betting odds including clean sheet probabilities

        Args:
            fpl_data: DataFrame with FPL player data
            odds_data: DataFrame with betting odds
            clean_sheet_data: Optional DataFrame with clean sheet probabilities by team

        Returns:
            Merged DataFrame
        """
        # Require player_id to exist
        if "player_id" not in odds_data.columns:
            raise ValueError("odds_data must contain 'player_id' column for merging")

        # Required odds columns
        required_odds_cols = ["player_id", "odds_goal", "prob_goal"]
        missing_cols = [col for col in required_odds_cols if col not in odds_data.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns in odds_data: {missing_cols}")

        # CRITICAL FIX: Aggregate odds to one row per player before merging
        # Odds data can have multiple rows per player (different bookmakers/markets)
        # which causes Cartesian product explosion during merge
        initial_odds_count = len(odds_data)
        unique_players = odds_data["player_id"].nunique()

        # DEBUG: Check for duplicates
        if initial_odds_count > unique_players:
            dup_counts = odds_data["player_id"].value_counts()
            max_dup = dup_counts.max()
            logger.info(f"Odds data has duplicates: max {max_dup} rows for one player")

        if initial_odds_count > unique_players:
            logger.info(f"Aggregating {initial_odds_count} odds records to {unique_players} unique players")

            # DEBUG: Log sample player_ids to diagnose position averaging bug
            sample_ids = sorted(odds_data["player_id"].unique())[:10]
            logger.info(f"DEBUG - Sample player_ids in odds_data: {sample_ids}")
            if unique_players < 10:
                all_ids = sorted(odds_data["player_id"].unique())
                logger.error(
                    f"CRITICAL BUG: Only {unique_players} unique player_ids in odds_data! "
                    f"Expected ~400-500. This indicates player_id contains wrong values. "
                    f"All unique player_ids: {all_ids}"
                )

            # Build aggregation dict dynamically based on available columns
            # CRITICAL FIX: Use CONSENSUS (mean) for both odds AND probabilities
            # Using min(odds) with mean(prob) was mathematically inconsistent
            # Industry standard: average across bookmakers for consensus view
            agg_dict = {
                "odds_goal": "mean",  # Consensus odds across bookmakers
                "prob_goal": "mean",  # Consensus probability (consistent with odds)
            }

            if "odds_assist" in odds_data.columns:
                agg_dict["odds_assist"] = "mean"  # Consensus odds
            if "prob_assist" in odds_data.columns:
                agg_dict["prob_assist"] = "mean"  # Consensus probability
            if "odds_clean_sheet" in odds_data.columns:
                agg_dict["odds_clean_sheet"] = "mean"  # Consensus odds
            if "prob_clean_sheet" in odds_data.columns:
                agg_dict["prob_clean_sheet"] = "mean"  # Consensus probability
            if "is_real_odds" in odds_data.columns:
                agg_dict["is_real_odds"] = "max"  # True if ANY bookmaker has real odds

            # Aggregate to one row per player using consensus (mean) aggregation
            odds_data = odds_data.groupby("player_id", as_index=False).agg(agg_dict)
            logger.info(f"Aggregated odds data: {len(odds_data)} unique players (consensus aggregation)")

        # Select columns from odds_data
        odds_columns = ["player_id", "odds_goal", "prob_goal"]
        if "odds_assist" in odds_data.columns:
            odds_columns.append("odds_assist")
        if "prob_assist" in odds_data.columns:
            odds_columns.append("prob_assist")
        if "is_real_odds" in odds_data.columns:
            odds_columns.append("is_real_odds")

        # Merge on player_id
        merge_cols = [col for col in odds_columns if col != "player_id"]
        merged = fpl_data.merge(
            odds_data[["player_id"] + merge_cols],
            left_on="id",
            right_on="player_id",
            how="left",  # Use left join to keep ALL FPL players, even without odds
            suffixes=("", "_odds"),
        )

        # VALIDATION: Merge should not create duplicates
        if len(merged) != len(fpl_data):
            logger.error(
                f"Merge created duplicates! Expected {len(fpl_data)} rows, got {len(merged)}. "
                f"This indicates odds_data still has duplicate player_ids."
            )
            raise ValueError(f"Merge integrity check failed: {len(merged)} rows != {len(fpl_data)} expected")

        # CRITICAL FIX: After merge, 'id' from fpl_data is the authoritative player ID
        # The 'player_id' from odds_data will be NaN for players without odds
        # Drop player_id and use 'id' as the single source of truth
        if "player_id" in merged.columns:
            merged.drop(columns=["player_id"], inplace=True)
        if "id" in merged.columns:
            merged.rename(columns={"id": "player_id"}, inplace=True)

        # Mark players with REAL goal scorer odds (player-specific betting markets)
        # This flag indicates whether prob_goal comes from actual bookmaker odds or should use LSTM/rule-based
        if "is_real_odds" in merged.columns:
            # Fill NaN values in is_real_odds as False (no odds for that player)
            merged["is_real_odds"] = merged["is_real_odds"].fillna(False)
            merged["has_goal_odds"] = merged["is_real_odds"]
        else:
            # Check if player has odds data
            merged["has_goal_odds"] = merged["odds_goal"].notna()

        # Use web_name or player_name depending on what's available
        name_col = "web_name" if "web_name" in merged.columns else "player_name"

        # Count players with and without goal odds by position
        if "position" in merged.columns:
            logger.info("Goal scorer odds coverage by position:")
            for position in ["GK", "DEF", "MID", "FWD"]:
                pos_mask = merged["position"] == position
                pos_total = pos_mask.sum()
                pos_with_odds = (pos_mask & merged["has_goal_odds"]).sum()
                if pos_total > 0:
                    logger.info(f"  {position}: {pos_with_odds}/{pos_total} have goal odds ({pos_with_odds*100/pos_total:.1f}%)")

        # CRITICAL FIX: Do NOT fill missing prob_goal with defaults
        # Players without goal odds will use LSTM/rule-based scoring instead
        # This preserves player-specific odds and prevents position-level averaging

        missing_prob = merged["prob_goal"].isna().sum()
        if missing_prob > 0:
            missing_players = merged[merged["prob_goal"].isna()][name_col].tolist()[:5]
            logger.info(
                f"{missing_prob} players without goal scorer odds (will use LSTM/rule-based scoring). "
                f"Examples: {', '.join(missing_players)}"
            )
            # Mark these players explicitly so scoring logic can handle them
            merged.loc[merged["prob_goal"].isna(), "has_goal_odds"] = False

        # CRITICAL: Validate goalkeeper odds - GKs should have very low prob_goal
        if "position" in merged.columns:
            gk_mask = merged["position"] == "GK"
            high_prob_gks = merged[gk_mask & (merged["prob_goal"] > 0.05)]

            if len(high_prob_gks) > 0:
                logger.warning(
                    f"Found {len(high_prob_gks)} goalkeepers with prob_goal > 5%! "
                    f"This indicates incorrect odds matching."
                )
                # Log examples for debugging
                for _, gk in high_prob_gks.head(5).iterrows():
                    logger.warning(
                        f"  GK: {gk.get(name_col, 'Unknown')} - "
                        f"prob_goal={gk.get('prob_goal', 0):.3f} (should be < 0.05)"
                    )

                # Fix: Mark as invalid odds (they'll use rule-based scoring instead)
                merged.loc[gk_mask & (merged["prob_goal"] > 0.05), "prob_goal"] = pd.NA
                merged.loc[gk_mask & (merged["prob_goal"] > 0.05), "has_goal_odds"] = False

            # GKs rarely have goal scorer odds (correctly) - mark as no odds
            gks_without_odds = (gk_mask & merged["prob_goal"].isna()).sum()
            if gks_without_odds > 0:
                logger.info(f"{gks_without_odds} goalkeepers have no goal odds (expected - GKs rarely score)")

        # Add clean sheet probabilities if available
        if clean_sheet_data is not None and not clean_sheet_data.empty:
            logger.info("Merging clean sheet probabilities from BTTS odds...")

            # Merge clean sheet probabilities by team name
            if "team_name" in merged.columns and "team_name" in clean_sheet_data.columns:
                # Select relevant columns from clean sheet data
                clean_sheet_cols = ["team_name", "prob_clean_sheet"]
                if "btts_no_prob" in clean_sheet_data.columns:
                    clean_sheet_cols.append("btts_no_prob")
                if "btts_yes_prob" in clean_sheet_data.columns:
                    clean_sheet_cols.append("btts_yes_prob")

                # Group by team to get average if multiple matches
                team_clean_sheet = clean_sheet_data[clean_sheet_cols].groupby("team_name").mean()

                # Merge with player data
                merged = merged.merge(
                    team_clean_sheet,
                    left_on="team_name",
                    right_index=True,
                    how="left",
                    suffixes=("", "_team")
                )

                # Log statistics
                teams_with_cs = merged["prob_clean_sheet"].notna().sum()
                logger.info(f"Players with clean sheet probabilities: {teams_with_cs}/{len(merged)} "
                           f"({teams_with_cs/len(merged)*100:.1f}%)")

                # Apply clean sheet probabilities only to defensive players
                # Non-defensive players shouldn't have clean sheet probabilities
                merged = merged.copy()
                non_defensive_mask = ~merged["position"].isin(["GK", "DEF"])
                merged.loc[non_defensive_mask, "prob_clean_sheet"] = 0.0

                # Mark that we have real clean sheet odds for defensive players
                defensive_mask = merged["position"].isin(["GK", "DEF"])
                merged.loc[defensive_mask & merged["prob_clean_sheet"].notna(), "has_real_clean_sheet"] = True
            else:
                logger.warning("Cannot merge clean sheet data - missing team_name column")
                merged["prob_clean_sheet"] = np.nan
                merged["has_real_clean_sheet"] = False
        else:
            # No clean sheet data available
            merged["prob_clean_sheet"] = np.nan
            merged["has_real_clean_sheet"] = False

        # Fill missing clean sheet probabilities with conservative defaults
        if "prob_clean_sheet" not in merged.columns:
            merged["prob_clean_sheet"] = np.nan

        # Log how many players have odds
        players_with_odds = merged["has_goal_odds"].sum()
        logger.info(f"Players with goal scorer odds: {players_with_odds}/{len(merged)} ({players_with_odds/len(merged)*100:.1f}%)")

        logger.info(f"Merged FPL and odds data: {len(merged)} records")
        return merged

    def add_elo_ratings(self, data: pd.DataFrame, elo_data: pd.DataFrame) -> pd.DataFrame:
        """Add Elo ratings to player data

        Args:
            data: Player data DataFrame
            elo_data: Elo ratings DataFrame

        Returns:
            DataFrame with Elo ratings
        """
        # Require proper Elo data structure
        required_cols = ["team_name", "elo_rating"]
        missing_cols = [col for col in required_cols if col not in elo_data.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns in elo_data: {missing_cols}")

        # Create team Elo mapping
        team_elo_map = dict(zip(elo_data["team_name"], elo_data["elo_rating"]))

        # Add team Elo
        data["team_elo"] = data["team_name"].map(team_elo_map)

        # Check for missing Elo ratings
        missing_teams = data[data["team_elo"].isna()]["team_name"].unique()
        if len(missing_teams) > 0:
            raise ValueError(f"Missing Elo ratings for teams: {missing_teams}")

        # For opponent Elo, require fixture data to be provided
        # This should be properly implemented with actual opponent data
        data["opponent_elo"] = data["team_elo"].mean()  # This needs fixture data to work properly

        logger.info(f"Added Elo ratings to {len(data)} records")
        return data

    def add_fixture_difficulty(
        self, data: pd.DataFrame, fixtures_data: pd.DataFrame, current_gameweek: int
    ) -> pd.DataFrame:
        """Add fixture difficulty ratings for upcoming games

        Args:
            data: Player data DataFrame
            fixtures_data: Fixtures DataFrame with difficulty ratings
            current_gameweek: Current gameweek number

        Returns:
            DataFrame with fixture difficulty columns
        """
        # Create team ID mapping from player data
        team_mapping = {}
        if "team" in data.columns and "team_name" in data.columns:
            team_data = data[["team", "team_name"]].drop_duplicates()
            team_mapping = dict(zip(team_data["team_name"], team_data["team"]))

        # Initialize difficulty columns - will be set from actual fixture data
        data["fixture_difficulty"] = pd.NA
        # REMOVED forward-looking features (data leakage):
        # data["fixture_diff_next2"] = pd.NA
        # data["fixture_diff_next5"] = pd.NA
        # data["easy_fixtures_next5"] = pd.NA
        # data["hard_fixtures_next5"] = pd.NA

        # Process fixtures for each team
        for team_name, team_id in team_mapping.items():
            # Get team's CURRENT gameweek fixture only (no forward-looking)
            team_fixtures_home = fixtures_data[
                (fixtures_data["team_h"] == team_id)
                & (fixtures_data["event"] == current_gameweek)
            ].copy()

            team_fixtures_away = fixtures_data[
                (fixtures_data["team_a"] == team_id)
                & (fixtures_data["event"] == current_gameweek)
            ].copy()

            # Add difficulty for home games
            team_fixtures_home["difficulty"] = team_fixtures_home["team_h_difficulty"]
            team_fixtures_home["is_home"] = 1

            # Add difficulty for away games
            team_fixtures_away["difficulty"] = team_fixtures_away["team_a_difficulty"]
            team_fixtures_away["is_home"] = 0

            # Combine home and away fixtures
            all_fixtures = pd.concat([team_fixtures_home, team_fixtures_away], ignore_index=True)

            if not all_fixtures.empty:
                # Current gameweek difficulty ONLY
                current_diff = all_fixtures["difficulty"].iloc[0]
                is_home = all_fixtures["is_home"].iloc[0]
                data = data.copy()
                data.loc[data["team_name"] == team_name, "fixture_difficulty"] = int(
                    current_diff
                )
                data.loc[data["team_name"] == team_name, "is_home"] = int(is_home)

                # REMOVED forward-looking calculations (data leakage):
                # - fixture_diff_next2
                # - fixture_diff_next5
                # - easy_fixtures_next5
                # - hard_fixtures_next5

        logger.info(f"Added fixture difficulty for {len(team_mapping)} teams")
        return data

    def calculate_derived_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate derived features for modeling

        Args:
            data: DataFrame with merged data

        Returns:
            DataFrame with additional features
        """
        # Ensure numeric columns are actually numeric
        numeric_cols = [
            "total_points",
            "price",
            "points_per_game",
            "form",
            "minutes",
            "goals_scored",
            "assists",
            "expected_goals",
            "expected_assists",
            "expected_goals_per_90",
            "expected_assists_per_90",
            "ict_index",
            "selected_by_percent",
        ]
        for col in numeric_cols:
            if col in data.columns:
                data[col] = pd.to_numeric(data[col], errors="coerce")

        # Value metrics - safe division with minimum price
        # CRITICAL FIX: Check for total_points column before accessing
        safe_price = data["price"].clip(lower=0.1)  # Ensure minimum price of 0.1

        if "total_points" not in data.columns:
            logger.error(
                "total_points column missing from data. Cannot calculate value metrics. "
                "This indicates data fetch is incomplete. Setting value metrics to 0."
            )
            data["value_ratio"] = 0.0
            data["points_per_million"] = 0.0
        else:
            data["value_ratio"] = data["total_points"] / safe_price
            if "points_per_game" in data.columns:
                data["points_per_million"] = data["points_per_game"] / safe_price
            else:
                data["points_per_million"] = data["total_points"] / safe_price

        # Form metrics - require real data
        if data["form"].isna().any():
            missing_count = data["form"].isna().sum()
            raise ValueError(f"Missing form data for {missing_count} players. Cannot proceed without form data.")
        data["recent_form_5"] = data["form"]

        # Ownership delta (change in ownership)
        # CRITICAL FIX: Normalize ownership to numeric and handle missing values
        if "selected_by_percent" in data.columns:
            # Ensure numeric type (sometimes comes as string from API)
            data["selected_by_percent"] = pd.to_numeric(
                data["selected_by_percent"],
                errors='coerce'
            ).fillna(0.0)

            # Calculate ownership change (positive = increasing popularity)
            data["ownership_delta"] = data.groupby("player_id")["selected_by_percent"].diff().fillna(0.0)
        else:
            data["ownership_delta"] = 0.0

        # Fixture difficulty from Elo difference (if available)
        if "team_elo" in data.columns and "opponent_elo" in data.columns:
            # Use shared ELO capping function
            data["elo_diff"] = calculate_elo_diff(data["team_elo"], data["opponent_elo"])
        else:
            data["elo_diff"] = 0
        # Convert pd.cut categorical to regular integers to avoid Series type in database
        fixture_diff_categorical = pd.cut(
            data["elo_diff"],
            bins=[-np.inf, -100, -50, 50, 100, np.inf],
            labels=[5, 4, 3, 2, 1],  # 5 = very hard, 1 = very easy
        )
        # Convert to regular integers, not categorical
        # Create new column for Elo-based difficulty instead of overwriting
        data["fixture_difficulty_elo"] = pd.to_numeric(fixture_diff_categorical, errors='coerce').fillna(3).astype(int)

        # Position-specific features
        data["is_goalkeeper"] = (data["position"] == "GK").astype(int)
        data["is_defender"] = (data["position"] == "DEF").astype(int)
        data["is_midfielder"] = (data["position"] == "MID").astype(int)
        data["is_forward"] = (data["position"] == "FWD").astype(int)

        # Clean sheet probability - only use if real data available
        # NO ESTIMATION - leave as NaN if not available from real odds

        # Goal involvement rate - require real data
        if data["minutes"].isna().any():
            raise ValueError(f"Missing minutes data for {data['minutes'].isna().sum()} players.")
        if data["goals_scored"].isna().any():
            raise ValueError(f"Missing goals_scored data for {data['goals_scored'].isna().sum()} players.")
        if data["assists"].isna().any():
            raise ValueError(f"Missing assists data for {data['assists'].isna().sum()} players.")

        minutes_played = data["minutes"].clip(lower=1)  # At least 1 minute
        games_played = (minutes_played / 90).clip(lower=0.1)  # At least 0.1 games
        data["goal_involvement_rate"] = (
            data["goals_scored"] + data["assists"]
        ) / games_played

        # ICT per 90 - require real data
        if data["ict_index"].isna().any():
            raise ValueError(f"Missing ict_index data for {data['ict_index'].isna().sum()} players.")
        data["ict_per_90"] = data["ict_index"] / games_played

        # Normalize cumulative expected stats to per-90 values
        # FPL provides season cumulative xG/xA, we need per-game values
        minutes_safe = data["minutes"].clip(lower=90)  # Avoid division issues for low-minute players
        games_played_90 = minutes_safe / 90.0

        # Create per-90 versions of expected stats
        if "expected_goals" in data.columns and not data["expected_goals"].isna().all():
            data["expected_goals_per_90"] = data["expected_goals"] / games_played_90
            # Cap at realistic maximum (2.0 xG per 90 is extremely high)
            data["expected_goals_per_90"] = data["expected_goals_per_90"].clip(upper=2.0)
        else:
            data["expected_goals_per_90"] = 0.0

        if "expected_assists" in data.columns and not data["expected_assists"].isna().all():
            data["expected_assists_per_90"] = data["expected_assists"] / games_played_90
            # Cap at realistic maximum (1.0 xA per 90 is very high)
            data["expected_assists_per_90"] = data["expected_assists_per_90"].clip(upper=1.0)
        else:
            data["expected_assists_per_90"] = 0.0

        # Expected vs actual performance - use per-90 normalized values
        if data["expected_goals_per_90"].isna().any():
            raise ValueError(f"Missing expected_goals data for {data['expected_goals_per_90'].isna().sum()} players.")
        if data["expected_assists_per_90"].isna().any():
            raise ValueError(f"Missing expected_assists data for {data['expected_assists_per_90'].isna().sum()} players.")

        # Calculate per-90 actual stats for comparison
        data["goals_per_90"] = data["goals_scored"] / games_played_90
        data["assists_per_90"] = data["assists"] / games_played_90

        # Performance differentials (per-90 basis)
        data["goals_vs_xg"] = data["goals_per_90"] - data["expected_goals_per_90"]
        data["assists_vs_xa"] = data["assists_per_90"] - data["expected_assists_per_90"]

        # Availability flag - check status field first for definitive unavailability
        # Status codes: 'a'=available, 'd'=doubtful, 'i'=injured, 's'=suspended, 'u'=unavailable
        if "status" in data.columns:
            # Players with status 's' (suspended), 'i' (injured), or 'u' (unavailable) are definitely unavailable
            unavailable_statuses = ['s', 'i', 'u']
            definitely_unavailable = data["status"].isin(unavailable_statuses)

            # For available/doubtful players, check chance_of_playing_next_round
            if "chance_of_playing_next_round" in data.columns:
                chance = data["chance_of_playing_next_round"].copy()
                # NaN chance means no injury concern (assume 100%) for available/doubtful players only
                available_or_doubtful = data["status"].isin(['a', 'd'])
                chance = chance.where(
                    chance.notna(),
                    other=np.where(available_or_doubtful, 100, 0)
                )
                # is_available = 1 if status is not unavailable AND chance >= 75%
                data["is_available"] = (~definitely_unavailable & (chance >= 75)).astype(int)
            else:
                # No chance_of_playing data - rely solely on status
                data["is_available"] = (~definitely_unavailable).astype(int)
        elif "chance_of_playing_next_round" in data.columns:
            # Fallback: no status field, use only chance_of_playing (legacy behavior with fix)
            chance = data["chance_of_playing_next_round"].copy()
            # NaN is treated as 100 (no injury concern) - assume available
            chance = chance.fillna(100)
            data["is_available"] = (chance >= 75).astype(int)
        else:
            # No availability data at all - assume all players available
            logger.warning("No status or chance_of_playing data - assuming all players available")
            data["is_available"] = 1

        # Data quality score
        data["data_quality"] = self._calculate_data_quality(data)

        logger.info(f"Calculated {len(data.columns)} total features")
        return data

    def _calculate_data_quality(self, data: pd.DataFrame) -> pd.Series:
        """Calculate data quality score for each record

        Args:
            data: DataFrame with player data

        Returns:
            Series with quality scores (0-1)
        """
        quality_score = pd.Series(1.0, index=data.index)

        # Check for missing critical fields
        critical_fields = ["price", "total_points", "minutes", "position"]
        for field in critical_fields:
            if field in data.columns:
                quality_score -= 0.2 * data[field].isna()

        # Check for odds data
        if "odds_goal" in data.columns:
            quality_score += 0.1 * data["odds_goal"].notna()
        else:
            quality_score -= 0.1

        # Check for Elo data
        if "team_elo" in data.columns:
            quality_score += 0.1 * data["team_elo"].notna()
        else:
            quality_score -= 0.1

        # Ensure score is between 0 and 1
        quality_score = quality_score.clip(0, 1)

        return quality_score

    def create_unified_dataset(
        self,
        fpl_data: pd.DataFrame,
        odds_data: Optional[pd.DataFrame] = None,
        clean_sheet_data: Optional[pd.DataFrame] = None,
        elo_data: Optional[pd.DataFrame] = None,
        fixtures_data: Optional[pd.DataFrame] = None,
        gameweek: int = 1,
        season: str = "2024-25",
    ) -> pd.DataFrame:
        """Create unified dataset from all sources

        Args:
            fpl_data: FPL player data
            odds_data: Betting odds data
            clean_sheet_data: Clean sheet probabilities by team
            elo_data: Team Elo ratings
            fixtures_data: Fixtures with difficulty ratings
            gameweek: Gameweek number
            season: Season identifier

        Returns:
            Unified DataFrame
        """
        # Start with FPL data
        unified = fpl_data.copy()

        # Add gameweek and season
        unified["gameweek"] = gameweek
        unified["season"] = season

        # Require odds data
        if odds_data is None or odds_data.empty:
            raise ValueError(
                "Odds data is required. System cannot function without real betting odds."
            )

        unified = self.merge_fpl_and_odds(unified, odds_data, clean_sheet_data)
        # has_goal_odds flag is set during merge (player-specific)
        # Don't override it with a blanket value

        # Add Elo data if available
        if elo_data is not None and not elo_data.empty:
            unified = self.add_elo_ratings(unified, elo_data)
            unified["has_elo_data"] = 1
        else:
            logger.info("No Elo ratings data provided, using fixture difficulty as proxy for team strength")
            unified["has_elo_data"] = 0
            # Set default Elo values
            unified["team_elo"] = 1500  # Default Elo rating
            unified["opponent_elo"] = 1500

        # Require fixture data
        if fixtures_data is None or fixtures_data.empty:
            raise ValueError("Fixtures data is required for difficulty assessment.")

        unified = self.add_fixture_difficulty(unified, fixtures_data, gameweek)

        # Calculate derived features
        unified = self.calculate_derived_features(unified)

        # Rename columns for consistency
        # NOTE: Do NOT rename 'id' to 'player_id' - player_id already exists from odds merge
        # The 'id' column from FPL data appears to be team_id or element_type, not player_id
        column_mapping = {
            "web_name": "player_name",
            "points_per_game": "avg_points",
        }

        # Only rename id to player_id if player_id doesn't exist yet
        if "player_id" not in unified.columns and "id" in unified.columns:
            column_mapping["id"] = "player_id"

        unified = unified.rename(columns=column_mapping)

        # Rename event_points to gameweek_points if it exists
        if "event_points" in unified.columns:
            unified["gameweek_points"] = unified["event_points"]
        
        # Require gameweek_points to exist
        if "gameweek_points" not in unified.columns:
            raise ValueError("Missing gameweek points data")

        if "team_short" not in unified.columns:
            unified["team_short"] = (
                unified["team_name"].str[:3].str.upper() if "team_name" in unified.columns else ""
            )

        # Add position flags
        if "position" in unified.columns:
            unified["is_goalkeeper"] = (unified["position"] == "GK").astype(int)
            unified["is_defender"] = (unified["position"] == "DEF").astype(int)
            unified["is_midfielder"] = (unified["position"] == "MID").astype(int)
            unified["is_forward"] = (unified["position"] == "FWD").astype(int)
        else:
            unified["is_goalkeeper"] = 0
            unified["is_defender"] = 0
            unified["is_midfielder"] = 0
            unified["is_forward"] = 0

        # Add expected_goals_conceded if missing
        if "expected_goals_conceded" not in unified.columns:
            unified["expected_goals_conceded"] = 0.0

        # Add elo_diff
        if "team_elo" in unified.columns and "opponent_elo" in unified.columns:
            # Use shared ELO capping function
            unified["elo_diff"] = calculate_elo_diff(unified["team_elo"], unified["opponent_elo"])
        else:
            unified["elo_diff"] = 0.0

        # Add odds columns if missing
        if "odds_assist" not in unified.columns:
            unified["odds_assist"] = np.nan
        if "prob_assist" not in unified.columns:
            unified["prob_assist"] = np.nan
        if "odds_clean_sheet" not in unified.columns:
            unified["odds_clean_sheet"] = np.nan
        # prob_clean_sheet should already be set from clean_sheet_data if available
        # Only add if completely missing
        if "prob_clean_sheet" not in unified.columns:
            unified["prob_clean_sheet"] = np.nan

        # Select final columns
        final_columns = [
            "player_id",
            "gameweek",
            "season",
            "player_name",
            "position",
            "team",
            "team_name",
            "team_short",
            "price",
            "price_change",
            "total_points",
            "gameweek_points",
            "minutes",
            "goals_scored",
            "assists",
            "clean_sheets",
            "goals_conceded",
            "saves",
            "bonus",
            "bps",
            "influence",
            "creativity",
            "threat",
            "ict_index",
            "expected_goals",
            "expected_assists",
            "expected_goals_per_90",
            "expected_assists_per_90",
            "expected_goal_involvements",
            "expected_goals_conceded",
            "form",
            "selected_by_percent",
            "transfers_in",
            "transfers_out",
            "odds_goal",
            "odds_assist",
            "odds_clean_sheet",
            "prob_goal",
            "prob_assist",
            "prob_clean_sheet",
            "team_elo",
            "opponent_elo",
            "elo_diff",
            "fixture_difficulty",
            # REMOVED: Forward-looking features (data leakage prevention):
            # "fixture_diff_next2", "fixture_diff_next5", "easy_fixtures_next5", "hard_fixtures_next5"
            "value_ratio",
            "points_per_million",
            "recent_form_5",
            "ownership_delta",
            "goal_involvement",
            "ict_per_90",
            "goals_per_90",
            "assists_per_90",
            "goals_vs_xg",
            "assists_vs_xa",
            "chance_of_playing_next_round",
            "is_available",
            "is_goalkeeper",
            "is_defender",
            "is_midfielder",
            "is_forward",
            "data_quality",
            "has_odds_data",
            "has_elo_data",
            "has_goal_odds",
            "is_home",
            "status",
        ]

        # Keep only available columns
        available_columns = [col for col in final_columns if col in unified.columns]
        unified = unified[available_columns]

        logger.info(
            f"Created unified dataset: {len(unified)} records, {len(unified.columns)} features"
        )
        return unified

    def _clean_dataframe_for_db(self, data: pd.DataFrame) -> pd.DataFrame:
        """Clean DataFrame to ensure all values are database-compatible

        Args:
            data: DataFrame to clean

        Returns:
            Cleaned DataFrame
        """
        df_clean = data.copy()

        # Convert boolean columns to integers (0/1)
        for col in df_clean.columns:
            if df_clean[col].dtype == 'bool':
                df_clean[col] = df_clean[col].astype(int)

        # Ensure no Series or complex objects in cells
        for col in df_clean.columns:
            try:
                # Convert categorical to regular types (from pd.cut, etc.)
                if pd.api.types.is_categorical_dtype(df_clean[col]):
                    # Check if categories are numeric
                    if pd.api.types.is_numeric_dtype(df_clean[col].cat.categories):
                        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce').fillna(0).astype("int64")
                    else:
                        df_clean[col] = df_clean[col].astype(str)

                # Check for any Series values in the column
                if df_clean[col].apply(lambda x: isinstance(x, pd.Series)).any():
                    df_clean[col] = df_clean[col].apply(
                        lambda x: x.iloc[0] if isinstance(x, pd.Series) and len(x) > 0 else x
                    )

                # Convert numpy types
                if df_clean[col].dtype.name.startswith("int"):
                    df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce').fillna(0).astype(int)
                elif df_clean[col].dtype.name.startswith("float"):
                    df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce').astype(float)

            except Exception as e:
                logger.debug(f"Could not clean column {col}: {e}")
                pass

        return df_clean

    def save_to_database(self, data: pd.DataFrame, table: str = "player_gameweek_stats"):
        """Save data to SQLite database with transaction management

        Args:
            data: DataFrame to save
            table: Table name
        """
        # Clean data for database compatibility
        data = self._clean_dataframe_for_db(data)

        # Make sure we have the key columns
        if "gameweek" not in data.columns or "season" not in data.columns:
            logger.warning("Missing gameweek or season columns, cannot save to database")
            return

        # Check for duplicate column names
        if data.columns.duplicated().any():
            logger.warning(
                f"Duplicate columns found: {data.columns[data.columns.duplicated()].tolist()}"
            )
            # Drop duplicate columns
            data = data.loc[:, ~data.columns.duplicated(keep="first")]
            logger.info(f"Data shape after removing duplicate columns: {data.shape}")

        # Check for duplicate player_id records
        if "player_id" in data.columns:
            before_count = len(data)
            # Check if duplicates exist
            duplicates = data[data.duplicated(subset=["player_id", "gameweek", "season"], keep=False)]

            if len(duplicates) > 0:
                logger.error(f"Found {len(duplicates)} duplicate records before save!")
                logger.error(f"Sample duplicates:\n{duplicates[['player_id', 'player_name', 'gameweek', 'season']].head(20)}")
                # Show unique player_id count
                unique_count = data["player_id"].nunique()
                logger.error(f"Unique player_ids: {unique_count}, Total rows: {before_count}")

                # This should NOT happen - raise error instead of silently deduplicating
                raise ValueError(
                    f"Data integrity error: Found {len(duplicates)} duplicate player records. "
                    f"This indicates a bug in the data pipeline that must be fixed."
                )

            logger.info(f"Saving {len(data)} unique records to database")

        try:
            # Ensure no pending transactions
            self.conn.commit()

            # Delete existing records for this gameweek/season to avoid duplicates
            if "player_id" in data.columns and not data.empty:
                gameweek = data["gameweek"].iloc[0]
                season = data["season"].iloc[0]

                # Ensure gameweek is an integer for proper comparison
                if isinstance(gameweek, (np.integer, np.floating)):
                    gameweek = int(gameweek)
                elif isinstance(gameweek, str) and gameweek.isdigit():
                    gameweek = int(gameweek)

                # Use a cursor for operations
                cursor = self.conn.cursor()

                # Check how many records exist for this gameweek/season
                count_query = f"SELECT COUNT(*) FROM {table} WHERE gameweek = ? AND season = ?"
                cursor.execute(count_query, (gameweek, season))
                existing_count = cursor.fetchone()[0]

                if existing_count > 0:
                    logger.debug(
                        f"Found {existing_count} existing records for gameweek={gameweek}, season={season}"
                    )

                # Always try to delete, even if count returns 0
                delete_query = f"""
                    DELETE FROM {table}
                    WHERE gameweek = ? AND season = ?
                """
                cursor.execute(delete_query, (gameweek, season))
                actual_deleted = cursor.rowcount
                self.conn.commit()

                if actual_deleted > 0:
                    logger.info(
                        f"Deleted {actual_deleted} existing records for gameweek {gameweek}, season {season}"
                    )
                else:
                    logger.info(
                        f"No existing records deleted for gameweek {gameweek}, season {season}"
                    )

                # Double-check after delete
                cursor.execute(count_query, (gameweek, season))
                remaining_count = cursor.fetchone()[0]
                if remaining_count > 0:
                    logger.warning(f"WARNING: {remaining_count} records still exist after delete!")

                # Get table columns (excluding auto-generated ones)
                cursor.execute(f"PRAGMA table_info({table})")
                db_columns = [
                    col[1] for col in cursor.fetchall() if col[1] not in ["id", "created_at"]
                ]

                # Filter dataframe to only include columns that exist in database
                insert_data = data[[col for col in db_columns if col in data.columns]].copy()

                # Replace NaN values with None for SQLite
                insert_data = insert_data.where(pd.notnull(insert_data), None)

                # Build insert query
                placeholders = ",".join(["?" for _ in insert_data.columns])
                columns = ",".join(insert_data.columns)
                insert_query = f"INSERT INTO {table} ({columns}) VALUES ({placeholders})"

                # Insert all records
                cursor.executemany(insert_query, insert_data.values.tolist())
                rows_inserted = cursor.rowcount

                logger.info(f"Saved {rows_inserted} records to {table}")

                # Verify the insert worked
                cursor.execute(f"SELECT COUNT(*) FROM {table} WHERE gameweek = ? AND season = ?", (gameweek, season))
                final_count = cursor.fetchone()[0]
                if final_count != len(data):
                    self.conn.execute("ROLLBACK")
                    raise ValueError(f"Insert verification failed: expected {len(data)}, got {final_count}")

                # Close cursor after verification
                cursor.close()

                # Commit the transaction only once at the end
                self.conn.commit()
        except Exception as e:
            logger.error(f"Database error: {e}")
            logger.error(f"Error type: {type(e).__name__}")
            # Rollback on error
            try:
                self.conn.execute("ROLLBACK")
            except Exception:
                pass  # Rollback might fail if connection is broken
            raise

    def _update_existing_records(self, data: pd.DataFrame, table: str):
        """Update existing records in database

        Args:
            data: DataFrame with updated data
            table: Table name (must be a valid table)
        """
        # Whitelist of allowed table names to prevent SQL injection
        allowed_tables = ["player_gameweek_stats", "player_info", "fixtures", "teams"]
        if table not in allowed_tables:
            raise ValueError(f"Invalid table name: {table}. Must be one of: {allowed_tables}")

        # Clean data before update
        data = self._clean_dataframe_for_db(data)

        for _, row in data.iterrows():
            # Build update query with parameterized columns
            update_cols = [
                f"{col} = ?"
                for col in data.columns
                if col not in ["player_id", "gameweek", "season"]
            ]
            update_query = f"""
                UPDATE {table}
                SET {', '.join(update_cols)}
                WHERE player_id = ? AND gameweek = ? AND season = ?
            """

            # Get values - ensure scalar values not Series
            values = []
            for col in data.columns:
                if col not in ["player_id", "gameweek", "season"]:
                    val = row[col]
                    # Convert Series to scalar if needed
                    if isinstance(val, pd.Series):
                        val = val.iloc[0] if len(val) > 0 else None
                    # Handle numpy types
                    elif hasattr(val, "item"):  # numpy scalar
                        val = val.item()
                    # Handle numpy.int64, numpy.float64, etc
                    elif type(val).__module__ == "numpy":
                        val = val.item() if hasattr(val, "item") else float(val)
                    # Convert pandas NA to None for SQLite
                    elif pd.isna(val):
                        val = None
                    # Ensure not a complex type
                    elif not isinstance(val, (str, int, float, bool, type(None))):
                        val = str(val)  # Convert to string as last resort
                    values.append(val)
            values.extend([row["player_id"], row["gameweek"], row["season"]])

            self.conn.execute(update_query, values)

        # Commit is handled by the caller within transaction
        logger.info(f"Updated {len(data)} records in {table}")

    def load_from_database(
        self, gameweek: Optional[int] = None, season: Optional[str] = None
    ) -> pd.DataFrame:
        """Load data from database

        Args:
            gameweek: Specific gameweek (None for all)
            season: Specific season (None for all)

        Returns:
            DataFrame with loaded data
        """
        query = "SELECT * FROM player_gameweek_stats WHERE 1=1"
        params = []

        if gameweek:
            query += " AND gameweek = ?"
            params.append(gameweek)

        if season:
            query += " AND season = ?"
            params.append(season)

        data = pd.read_sql_query(query, self.conn, params=params)
        logger.info(f"Loaded {len(data)} records from database")
        return data

    def get_latest_data(self, top_n: int = 100) -> pd.DataFrame:
        """Get latest player data sorted by total points

        Args:
            top_n: Number of top players to return

        Returns:
            DataFrame with top players
        """
        query = """
            SELECT * FROM player_gameweek_stats
            WHERE (player_id, gameweek) IN (
                SELECT player_id, MAX(gameweek)
                FROM player_gameweek_stats
                GROUP BY player_id
            )
            ORDER BY total_points DESC
            LIMIT ?
        """

        data = pd.read_sql_query(query, self.conn, params=[top_n])
        return data

    def get_latest_complete_gameweek_data(
        self,
        min_players: int = 100,
        season: Optional[str] = None
    ) -> pd.DataFrame:
        """Get all player data from the most recent complete gameweek

        A "complete" gameweek is one with at least min_players records.
        This is useful when the current gameweek has incomplete data.

        Args:
            min_players: Minimum number of players to consider gameweek complete
            season: Optional season filter

        Returns:
            DataFrame with all players from most recent complete gameweek
        """
        # Find the most recent gameweek with at least min_players
        count_query = """
            SELECT gameweek, COUNT(*) as player_count
            FROM player_gameweek_stats
            WHERE 1=1
        """
        params = []

        if season:
            count_query += " AND season = ?"
            params.append(season)

        count_query += """
            GROUP BY gameweek
            HAVING COUNT(*) >= ?
            ORDER BY gameweek DESC
            LIMIT 1
        """
        params.append(min_players)

        result = pd.read_sql_query(count_query, self.conn, params=params)

        if result.empty:
            logger.warning(
                f"No complete gameweek found with >= {min_players} players"
            )
            return pd.DataFrame()

        latest_complete_gw = int(result.iloc[0]["gameweek"])
        player_count = int(result.iloc[0]["player_count"])

        logger.info(
            f"Found latest complete gameweek: GW{latest_complete_gw} "
            f"with {player_count} players"
        )

        # Load all data from this gameweek
        return self.load_from_database(gameweek=latest_complete_gw, season=season)

    def close(self):
        """Close database connection"""
        if self.conn:
            self.conn.close()
            logger.info("Database connection closed")


def test_data_merger():
    """Test function for data merger"""
    # Create sample data
    fpl_data = pd.DataFrame(
        [
            {
                "id": 1,
                "web_name": "Haaland",
                "position": "FWD",
                "team_name": "Man City",
                "price": 15.0,
                "total_points": 200,
                "minutes": 2000,
                "goals_scored": 25,
                "assists": 5,
                "expected_goals": 22.5,
                "expected_assists": 6.2,
                "ict_index": 450.2,
                "form": 8.5,
                "selected_by_percent": 65.2,
                "chance_of_playing_next_round": 100,
            },
            {
                "id": 2,
                "web_name": "Salah",
                "position": "MID",
                "team_name": "Liverpool",
                "price": 13.0,
                "total_points": 180,
                "minutes": 2100,
                "goals_scored": 15,
                "assists": 10,
                "expected_goals": 14.3,
                "expected_assists": 8.7,
                "ict_index": 380.5,
                "form": 7.2,
                "selected_by_percent": 45.8,
                "chance_of_playing_next_round": 100,
            },
        ]
    )

    odds_data = pd.DataFrame(
        [
            {
                "player": "Haaland",
                "player_id": 1,
                "odds": {"anytime_scorer": 1.50, "assist": 3.50},
                "probabilities": {"goal": 0.625, "assist": 0.25},
            },
            {
                "player": "Salah",
                "player_id": 2,
                "odds": {"anytime_scorer": 2.10, "assist": 2.80},
                "probabilities": {"goal": 0.45, "assist": 0.33},
            },
        ]
    )

    elo_data = pd.DataFrame(
        [
            {"team_name": "Man City", "elo_rating": 1850},
            {"team_name": "Liverpool", "elo_rating": 1780},
        ]
    )

    # Test merger
    merger = DataMerger()

    # Create unified dataset
    unified = merger.create_unified_dataset(
        fpl_data, odds_data, elo_data, gameweek=10, season="2024-25"
    )

    print("Unified Dataset Shape:", unified.shape)
    print("\nSample Features:")
    print(
        unified[
            [
                "player_name",
                "position",
                "price",
                "total_points",
                "prob_goal",
                "team_elo",
                "value_ratio",
                "data_quality",
            ]
        ].head()
    )

    # Save to database
    merger.save_to_database(unified)

    # Load back from database
    loaded = merger.load_from_database(gameweek=10, season="2024-25")
    print(f"\nLoaded {len(loaded)} records from database")

    merger.close()
    return unified


if __name__ == "__main__":
    # Run test
    test_data_merger()
