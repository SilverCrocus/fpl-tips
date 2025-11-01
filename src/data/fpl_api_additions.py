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
        positions_df = pd.DataFrame(self._bootstrap_data["element_types"])
        df = df.merge(
            positions_df[["id", "singular_name_short"]],
            left_on="element_type",
            right_on="id",
            how="left",
            suffixes=("", "_position"),
        )
        df.rename(columns={"singular_name_short": "position"}, inplace=True)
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

        # Convert string numbers to float
        numeric_cols = ['influence', 'creativity', 'threat', 'ict_index', 'expected_goals',
                       'expected_assists', 'expected_goal_involvements', 'expected_goals_conceded', 'form']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)

        logger.info(f"Successfully extracted single-gameweek data for {len(df)} players")
        return df
