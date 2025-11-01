"""
MILP-based Team Manager
Uses Mixed Integer Linear Programming for optimal transfer, captain, and chip decisions
"""

import logging
from dataclasses import dataclass
from typing import Optional

import pandas as pd
import pulp
from src.captain_scorer import calculate_captain_selection_score

logger = logging.getLogger(__name__)


@dataclass
class MILPTransferResult:
    """Result from MILP transfer optimization"""

    transfers_out: list[dict]
    transfers_in: list[dict]
    total_cost: float
    expected_points_gain: float
    new_team_value: float
    optimization_status: str


class MILPTransferOptimizer:
    """
    MILP-based transfer optimizer that considers:
    - Transfer costs (-4 points per transfer beyond free transfers)
    - Budget constraints
    - Team composition rules
    - Expected points over multiple gameweeks
    """

    def __init__(
        self,
        scorer,
        data: pd.DataFrame,
        fixture_analyzer: Optional[object] = None,
        current_gw: Optional[int] = None
    ):
        """Initialize MILP transfer optimizer

        Args:
            scorer: Scorer object for player evaluation
            data: Player data DataFrame
            fixture_analyzer: Optional FixtureAnalyzer for multi-GW fixture analysis
            current_gw: Current gameweek number (required if using fixture_analyzer)
        """
        self.scorer = scorer
        self.data = data
        self.fixture_analyzer = fixture_analyzer
        self.current_gw = current_gw

    def optimize_transfers(
        self,
        current_team_ids: list[int],
        budget: float,
        free_transfers: int = 1,
        max_transfers: int = 3,
        horizon_weeks: int = 5,
    ) -> MILPTransferResult:
        """
        Find optimal transfers using MILP

        Args:
            current_team_ids: List of current player IDs
            budget: Available bank money
            free_transfers: Number of free transfers available
            max_transfers: Maximum transfers to consider
            horizon_weeks: Gameweeks to optimize over

        Returns:
            MILPTransferResult with optimal transfers
        """
        # Score all players
        all_players = self.scorer.score_all_players(self.data)

        # Filter to players with real odds
        if "has_real_odds" in all_players.columns:
            all_players = all_players[all_players["has_real_odds"]]

        # Filter out unavailable players (suspended/injured/unavailable) before optimization
        if "status" in all_players.columns:
            initial_count = len(all_players)
            all_players = all_players[~all_players["status"].isin(['s', 'i', 'u'])]
            filtered_count = initial_count - len(all_players)
            if filtered_count > 0:
                logger.info(f"Filtered out {filtered_count} unavailable players (suspended/injured/unavailable)")

        # Get current team and available players
        # Filter out players not in our data (fail-fast principle - no data, no optimization)
        valid_current_ids = [pid for pid in current_team_ids if pid in all_players["player_id"].values]
        missing_ids = set(current_team_ids) - set(valid_current_ids)
        if missing_ids:
            logger.warning(f"Players {missing_ids} not in database - excluding from optimization")

        current_team = all_players[all_players["player_id"].isin(valid_current_ids)]
        available_players = all_players[~all_players["player_id"].isin(valid_current_ids)]
        
        # Update current_team_ids to only include valid players
        current_team_ids = valid_current_ids

        # Pre-filter available players to those realistically affordable
        # Maximum money available = budget + max sell price from team
        max_sell_price = (
            current_team.nlargest(1, "price")["price"].iloc[0] if not current_team.empty else 0
        )
        max_available_budget = budget + max_sell_price

        # Filter out players that are impossible to afford even with best case scenario
        available_players = available_players[available_players["price"] <= max_available_budget]

        # CRITICAL: Filter out players with insufficient playing time
        # Single-gameweek data: require at least 60 minutes in current GW
        MIN_MINUTES_THRESHOLD = 60
        if "minutes" in available_players.columns:
            available_players = available_players[available_players["minutes"] >= MIN_MINUTES_THRESHOLD]
            logger.info(f"Filtered to {len(available_players)} players with >= {MIN_MINUTES_THRESHOLD} minutes")

        # VALIDATION: Check if enough players remain for meaningful optimization
        MIN_VIABLE_POOL = 20  # Need at least 20 eligible players for diverse transfer options
        if len(available_players) < MIN_VIABLE_POOL:
            # Count players with real odds (safe pandas filtering)
            players_with_odds = len(all_players[all_players['has_real_odds']]) if 'has_real_odds' in all_players.columns else len(all_players)

            logger.error(
                f"Insufficient player pool after filtering: {len(available_players)} eligible players "
                f"(minimum {MIN_VIABLE_POOL} required for meaningful optimization)\n"
                f"Filter cascade breakdown:\n"
                f"  - Starting pool: {len(all_players)} players\n"
                f"  - After odds filter: {players_with_odds} players\n"
                f"  - After excluding current team: {len(available_players) + len(current_team)} players\n"
                f"  - After budget filter: {len(available_players)} players\n"
                f"  - After minutes filter: {len(available_players)} players"
            )
            return MILPTransferResult(
                transfers_out=[],
                transfers_in=[],
                total_cost=0,
                expected_points_gain=0,
                new_team_value=current_team["price"].sum(),
                optimization_status=(
                    f"Insufficient_Players: Only {len(available_players)} eligible players found "
                    f"(need at least {MIN_VIABLE_POOL}). This often happens when:\n"
                    f"  • Early in the season (low minutes accumulation)\n"
                    f"  • Incomplete database (run 'fetch-data' to refresh)\n"
                    f"  • Missing bookmaker odds data\n"
                    f"💡 Solution: Run 'uv run python fpl.py fetch-data' to populate complete data"
                ),
            )

        # Create the optimization problem
        prob = pulp.LpProblem("Transfer_Optimization", pulp.LpMaximize)

        # Decision variables
        # Keep/sell current players (binary)
        keep_vars = {}
        for _, player in current_team.iterrows():
            keep_vars[player["player_id"]] = pulp.LpVariable(
                f"keep_{player['player_id']}", cat="Binary"
            )

        # Buy new players (binary)
        buy_vars = {}
        for _, player in available_players.iterrows():
            buy_vars[player["player_id"]] = pulp.LpVariable(
                f"buy_{player['player_id']}", cat="Binary"
            )

        # Helper: Calculate lineup weight (starting XI vs bench)
        def calculate_lineup_weight(player, current_team_df):
            """
            Determine if player is likely to start (1.0) or be benched (0.15)

            Uses same logic as get_lineup_suggestion() to determine starting XI.
            Starting XI players get full weight, bench gets 15% weight.

            Args:
                player: Player Series/dict to evaluate
                current_team_df: DataFrame of current team (15 players)

            Returns:
                1.0 if likely starter, 0.15 if likely bench player
            """
            position = player.get("position")

            # Get all players in same position from current team
            pos_players = current_team_df[current_team_df["position"] == position].copy()

            # Calculate lineup score (same as my_team.py line 450-456)
            # Higher score = more likely to start
            # Prioritize model_score (expected points) over form
            pos_players["lineup_score"] = (
                pos_players.get("form", 0).fillna(0) * 0.5 +
                pos_players.get("model_score", 0).fillna(0) * 2
            )

            # Determine minimum starting spots by position (3-4-3 min formation)
            starting_spots = {
                "GK": 1,   # Always 1 GK
                "DEF": 3,  # Minimum 3 defenders
                "MID": 3,  # Minimum 3 midfielders
                "FWD": 1   # Minimum 1 forward
            }

            # Sort players in position by lineup score (best first)
            pos_players_sorted = pos_players.sort_values("lineup_score", ascending=False)

            # Find player's rank in their position
            player_id = player.get("player_id")
            try:
                player_rank = list(pos_players_sorted["player_id"]).index(player_id) + 1
            except (ValueError, KeyError):
                # Player not found in current team (new signing) - assume starter quality
                return 1.0

            # If in top N for position, likely starter (1.0x weight)
            # Otherwise bench (0.15x weight - still has some value for rotation/injuries)
            min_starters = starting_spots.get(position, 3)
            return 1.0 if player_rank <= min_starters else 0.15

        # Calculate expected points over horizon
        # Account for form trends and fixture difficulty
        def calculate_expected_points(player, horizon_weeks):
            base_score = player["model_score"]

            # Calculate base expected points (with fixtures)
            expected_pts = 0.0

            # NEW: Use FixtureAnalyzer for multi-GW fixture analysis if available
            if self.fixture_analyzer and self.current_gw:
                try:
                    # Get next N gameweek fixtures for this player
                    fixtures = self.fixture_analyzer.get_next_n_fixtures(
                        player, self.current_gw, horizon=horizon_weeks
                    )

                    # Calculate fixture-adjusted expected points
                    expected_pts = self.fixture_analyzer.get_fixture_quality_adjustment(
                        fixtures, base_score
                    )
                except Exception as e:
                    logger.warning(
                        f"Error using FixtureAnalyzer for player {player.get('player_name', 'Unknown')}: {e}. "
                        f"Falling back to single-GW fixture difficulty."
                    )
                    # Fall through to fallback logic
                    expected_pts = 0.0

            # FALLBACK: Use current fixture difficulty only (original behavior)
            if expected_pts == 0.0:
                # Note: Using fixture_difficulty (current GW) instead of removed fixture_diff_next5
                if "fixture_difficulty" in player:
                    fixture_factor = (5 - player["fixture_difficulty"]) / 5
                    base_score *= 1 + fixture_factor * 0.2

                # Project over horizon weeks
                expected_pts = base_score * horizon_weeks

            # CRITICAL: Apply lineup weighting
            # Starting XI players get 1.0x weight, bench gets 0.15x weight
            # This ensures transfers prioritize starting XI over bench upgrades
            lineup_weight = calculate_lineup_weight(player, current_team)
            weighted_expected_pts = expected_pts * lineup_weight

            return weighted_expected_pts

        # Calculate transfer cost
        num_transfers = pulp.lpSum([1 - keep_vars[pid] for pid in current_team_ids])

        transfer_cost = 0
        if free_transfers < max_transfers:
            # Cost is -4 points per transfer beyond free transfers
            transfer_cost = (num_transfers - free_transfers) * 4

        # Objective: Maximize expected points minus transfer costs
        team_score = 0

        # Points from kept players
        for _, player in current_team.iterrows():
            expected_pts = calculate_expected_points(player, horizon_weeks)
            team_score += keep_vars[player["player_id"]] * expected_pts

        # Points from bought players
        for _, player in available_players.iterrows():
            expected_pts = calculate_expected_points(player, horizon_weeks)
            team_score += buy_vars[player["player_id"]] * expected_pts

        # LAYER 2: Calculate unavailability penalty
        # Apply heavy penalty (-50 points) for keeping suspended/injured/unavailable players
        # This forces the optimizer to prioritize transferring out unavailable players
        unavailable_penalty = 0
        for _, player in current_team.iterrows():
            status = player.get("status")
            is_available = player.get("is_available", 1)

            # Penalize keeping players who are: suspended ('s'), injured ('i'), or unavailable ('u')
            if status in ['s', 'i', 'u'] or is_available == 0:
                unavailable_penalty += keep_vars[player["player_id"]] * 50
                logger.info(
                    f"Unavailable player detected: {player.get('player_name', 'Unknown')} "
                    f"(status={status}, available={is_available}) - applying 50pt penalty if kept"
                )

        # Constraints

        # 1. Squad size must remain 15
        prob += (
            pulp.lpSum([keep_vars[pid] for pid in current_team_ids])
            + pulp.lpSum([buy_vars[pid] for pid in available_players["player_id"]])
            == 15,
            "Squad_Size",
        )

        # 2. Budget constraint - define money variables first
        money_out = pulp.lpSum(
            [
                (1 - keep_vars[player["player_id"]]) * player["price"]
                for _, player in current_team.iterrows()
            ]
        )

        money_in = pulp.lpSum(
            [
                buy_vars[player["player_id"]] * player["price"]
                for _, player in available_players.iterrows()
            ]
        )

        # Calculate money left in bank after transfers for penalty
        money_left_in_bank = budget + money_out - money_in

        # Set objective (maximize points - transfer cost - penalty for unspent money - unavailability penalty)
        # Moderate penalty (0.5 points per £1M unspent) strongly encourages spending when it improves squad
        # This means leaving £5.5m unspent costs 2.75 points - enough to drive better decisions
        # CRITICAL: unavailable_penalty ensures suspended/injured players are prioritized for transfer
        unspent_penalty = money_left_in_bank * 0.5
        prob += team_score - transfer_cost - unspent_penalty - unavailable_penalty, "Total_Expected_Points"

        # Apply budget constraint
        prob += money_in <= money_out + budget, "Budget_Constraint"

        # 3. Position constraints (must maintain valid formation)
        positions = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}

        for position, required_count in positions.items():
            current_pos = current_team[current_team["position"] == position]
            available_pos = available_players[available_players["position"] == position]

            count = pulp.lpSum(
                [keep_vars[player["player_id"]] for _, player in current_pos.iterrows()]
            ) + pulp.lpSum(
                [buy_vars[player["player_id"]] for _, player in available_pos.iterrows()]
            )

            prob += count == required_count, f"Position_{position}"

        # 4. Max 3 players per team
        all_teams = pd.concat([current_team, available_players])["team"].unique()

        for team in all_teams:
            current_team_players = current_team[current_team["team"] == team]
            available_team_players = available_players[available_players["team"] == team]

            team_count = pulp.lpSum(
                [keep_vars[player["player_id"]] for _, player in current_team_players.iterrows()]
            ) + pulp.lpSum(
                [buy_vars[player["player_id"]] for _, player in available_team_players.iterrows()]
            )

            prob += team_count <= 3, f"Team_{team}_Limit"

        # 5. Transfer limit
        prob += num_transfers <= max_transfers, "Transfer_Limit"

        # Solve
        solver = pulp.PULP_CBC_CMD(msg=0, timeLimit=60)
        status = prob.solve(solver)

        if status != pulp.LpStatusOptimal:
            # DIAGNOSTIC: Log detailed information about optimization failure
            logger.error(
                f"MILP transfer optimization failed with status: {pulp.LpStatus[status]}\n"
                f"Optimization context:\n"
                f"  Current team: {len(current_team)} players (value: £{current_team['price'].sum():.1f}m)\n"
                f"  Available pool: {len(available_players)} eligible players\n"
                f"  Budget: £{budget:.1f}m (max possible budget: £{max_available_budget:.1f}m)\n"
                f"  Free transfers: {free_transfers}, Max transfers: {max_transfers}\n"
                f"  Horizon: {horizon_weeks} weeks\n"
                f"\n"
                f"Constraint validation:"
            )

            # Log position constraints
            for position, required_count in positions.items():
                current_pos_count = len(current_team[current_team["position"] == position])
                available_pos_count = len(available_players[available_players["position"] == position])
                logger.error(
                    f"  • {position}: current={current_pos_count}, available={available_pos_count}, "
                    f"required={required_count}"
                )

            # Log team distribution
            team_counts = current_team.groupby("team").size()
            logger.error(f"  • Current team distribution: {team_counts.to_dict()}")

            # Common failure reasons
            logger.error(
                f"\n"
                f"Common failure reasons:\n"
                f"  1. Insufficient players in specific positions (check position counts above)\n"
                f"  2. Budget too low to make required transfers\n"
                f"  3. Too many players from same team (max 3 per team rule)\n"
                f"  4. Transfer limit too restrictive\n"
                f"\n"
                f"💡 Solutions:\n"
                f"  • Run 'fetch-data' to refresh player database\n"
                f"  • Check if early in season (low minutes = few eligible players)\n"
                f"  • Verify team composition meets FPL rules\n"
                f"  • Consider increasing budget or transfer limit"
            )

            return MILPTransferResult(
                transfers_out=[],
                transfers_in=[],
                total_cost=0,
                expected_points_gain=0,
                new_team_value=current_team["price"].sum(),
                optimization_status=f"Failed: {pulp.LpStatus[status]}",
            )

        # LAYER 3: Helper function for transfer urgency calculation
        def calculate_transfer_urgency(player):
            """
            Calculate urgency level for transferring out a player

            Urgency levels:
            1 = URGENT: Suspended/injured/unavailable players (score 0 pts)
            2 = HIGH: Poor fixtures + bench player (wasted squad slot)
            3 = MEDIUM: Poor form or expensive bench player
            4 = LOW: Optional upgrades only

            Args:
                player: Player dict/Series to evaluate

            Returns:
                int: Urgency level (1-4, lower = more urgent)
            """
            # URGENT: Player cannot play (suspended/injured/unavailable)
            status = player.get("status")
            is_available = player.get("is_available", 1)
            if status in ['s', 'i', 'u'] or is_available == 0:
                return 1

            # Calculate if player is on bench (using same logic as calculate_lineup_weight)
            lineup_weight = calculate_lineup_weight(player, current_team)
            is_benched = (lineup_weight < 1.0)

            # HIGH: Bench player with poor fixtures
            if is_benched:
                fixture_diff = player.get("fixture_difficulty", 3)
                if fixture_diff >= 4:  # Hard fixtures
                    return 2

            # MEDIUM: Poor form (< 3.0) or expensive bench player
            form = player.get("form", 0)
            price = player.get("price", 0)
            if form < 3.0 or (is_benched and price > 6.0):
                return 3

            # LOW: Everything else (optional upgrades)
            return 4

        # Extract results
        transfers_out = []
        transfers_in = []

        # Find sold players
        logger.info(f"MILP selected {sum(1 for _, p in current_team.iterrows() if keep_vars[p['player_id']].varValue == 0)} players to transfer out")
        for _, player in current_team.iterrows():
            keep_value = keep_vars[player["player_id"]].varValue
            if keep_value == 0:
                urgency = calculate_transfer_urgency(player)
                logger.info(f"  Transfer OUT: {player['player_name']} (urgency={urgency}, status={player.get('status')}, available={player.get('is_available', 1)})")
                transfers_out.append(
                    {
                        "id": player["player_id"],
                        "name": player["player_name"],
                        "team": player.get("team_name", player.get("team", "Unknown")),
                        "position": player["position"],
                        "price": player["price"],
                        "score": player["model_score"],
                        "urgency": urgency,  # Add urgency for sorting
                        "status": player.get("status"),  # Track status for debugging
                    }
                )
            else:
                # Log kept players for debugging
                if player.get("is_available", 1) == 0 or player.get("status") in ['s', 'i', 'u']:
                    logger.warning(f"  KEEPING unavailable player: {player['player_name']} (status={player.get('status')}, available={player.get('is_available', 1)})")

        # Find bought players
        for _, player in available_players.iterrows():
            if buy_vars[player["player_id"]].varValue == 1:
                transfers_in.append(
                    {
                        "id": player["player_id"],
                        "name": player["player_name"],
                        "team": player.get("team_name", player.get("team", "Unknown")),
                        "position": player["position"],
                        "price": player["price"],
                        "score": player["model_score"],
                    }
                )

        # Calculate metrics
        money_out = sum(p["price"] for p in transfers_out)
        money_in = sum(p["price"] for p in transfers_in)
        total_cost = money_in - money_out

        old_score = sum(p["score"] for p in transfers_out)
        new_score = sum(p["score"] for p in transfers_in)
        points_gain = new_score - old_score

        # New team value
        kept_value = current_team[
            current_team["player_id"].isin(
                [
                    pid
                    for pid in current_team_ids
                    if keep_vars.get(pid) and keep_vars[pid].varValue == 1
                ]
            )
        ]["price"].sum()
        bought_value = sum(p["price"] for p in transfers_in)
        new_team_value = kept_value + bought_value

        # Smart transfer pairing to ensure affordability
        # Find the best pairing that maximizes individual transfer affordability

        def find_best_pairing(outs, ins, budget):
            """Find optimal pairing of transfers that are individually affordable and position-compliant"""
            from itertools import permutations

            # LAYER 3: Sort transfers_out by urgency (1=urgent first, 4=low priority last)
            # Then by price descending (sell expensive first to free budget)
            # This ensures suspended/injured players are in Transfer 1, not Transfer 2+
            outs = sorted(outs, key=lambda p: (p.get("urgency", 4), -p["price"]))

            # Group transfers by position to ensure position matching
            position_groups_out = {}
            position_groups_in = {}

            for player in outs:
                pos = player["position"]
                if pos not in position_groups_out:
                    position_groups_out[pos] = []
                position_groups_out[pos].append(player)

            for player in ins:
                pos = player["position"]
                if pos not in position_groups_in:
                    position_groups_in[pos] = []
                position_groups_in[pos].append(player)

            paired_out = []
            paired_in = []
            running_budget = budget

            # Process positions in fixed order to allow budget flow across positions
            # FWD first (usually expensive, freeing budget), then MID, DEF, GK
            for position in ["FWD", "MID", "DEF", "GK"]:
                if position not in position_groups_out or position not in position_groups_in:
                    if position in position_groups_out:
                        logger.warning(f"Position {position}: {len(position_groups_out[position])} players to transfer OUT, but NO replacement players available")
                    continue

                outs_pos = position_groups_out[position]
                ins_pos = position_groups_in[position]
                logger.info(f"Position {position}: Pairing {len(outs_pos)} OUT with {len(ins_pos)} IN (running budget: £{running_budget:.1f}m)")

                # Sort for optimal pairing within position
                # CRITICAL: Sort by urgency first, then price (same as global sort)
                outs_pos = sorted(outs_pos, key=lambda p: (p.get("urgency", 4), -p["price"]))
                ins_pos = sorted(ins_pos, key=lambda p: p["score"], reverse=True)

                min_count = min(len(outs_pos), len(ins_pos))

                # For small numbers, try all permutations within position
                if min_count <= 3 and min_count > 0:
                    best_score = -float('inf')
                    best_out_order = []
                    best_in_order = []

                    for in_perm in permutations(range(min_count)):
                        valid = True
                        temp_budget = running_budget
                        total_score = 0

                        for i in range(min_count):
                            out_idx = i
                            in_idx = in_perm[i]

                            if temp_budget + outs_pos[out_idx]["price"] >= ins_pos[in_idx]["price"]:
                                temp_budget = temp_budget + outs_pos[out_idx]["price"] - ins_pos[in_idx]["price"]
                                total_score += ins_pos[in_idx]["score"] - outs_pos[out_idx]["score"]
                            else:
                                valid = False
                                break

                        if valid and total_score > best_score:
                            best_score = total_score
                            best_out_order = list(range(min_count))
                            best_in_order = list(in_perm)

                    if best_out_order:
                        for i in range(len(best_out_order)):
                            out_player = outs_pos[best_out_order[i]]
                            in_player = ins_pos[best_in_order[i]]
                            if running_budget + out_player["price"] >= in_player["price"]:
                                paired_out.append(out_player)
                                paired_in.append(in_player)
                                running_budget = running_budget + out_player["price"] - in_player["price"]
                else:
                    # Greedy approach for larger numbers within position
                    for out_player in outs_pos:
                        for in_player in ins_pos:
                            if in_player not in paired_in and running_budget + out_player["price"] >= in_player["price"]:
                                paired_out.append(out_player)
                                paired_in.append(in_player)
                                running_budget = running_budget + out_player["price"] - in_player["price"]
                                break

            # NOTE: Removed urgency re-sorting that was breaking budget affordability
            # Transfers are kept in position-based pairing order to guarantee affordability
            # Urgency info is preserved in the "urgency" field for display/filtering
            return paired_out, paired_in

        # Find best pairing
        logger.info(f"Pairing {len(transfers_out)} transfers OUT with {len(transfers_in)} transfers IN (budget: £{budget}m)")
        sorted_transfers_out, sorted_transfers_in = find_best_pairing(transfers_out, transfers_in, budget)
        logger.info(f"Successfully paired {len(sorted_transfers_out)} transfers")

        # If no transfers are affordable individually, return empty result
        if not sorted_transfers_out:
            return MILPTransferResult(
                transfers_out=[],
                transfers_in=[],
                total_cost=0,
                expected_points_gain=0,
                new_team_value=current_team["price"].sum(),
                optimization_status="No affordable transfers found",
            )

        return MILPTransferResult(
            transfers_out=sorted_transfers_out,
            transfers_in=sorted_transfers_in,
            total_cost=total_cost,
            expected_points_gain=points_gain,
            new_team_value=new_team_value,
            optimization_status="optimal",
        )


class MILPCaptainSelector:
    """
    MILP-based captain selection
    Considers expected returns, variance, and effective ownership
    """

    def __init__(self, data: pd.DataFrame):
        self.data = data

    def select_captain_and_vice(
        self, team_ids: list[int], consider_effective_ownership: bool = True
    ) -> dict:
        """
        Select optimal captain and vice-captain using MILP

        Args:
            team_ids: List of player IDs in team
            consider_effective_ownership: Whether to consider EO in optimization

        Returns:
            Dictionary with captain and vice-captain recommendations
        """
        # Get team data
        team_data = self.data[self.data["player_id"].isin(team_ids)]

        # Remove duplicate players (in case of data issues)
        team_data = team_data.drop_duplicates(subset=['player_id'])

        # Filter out goalkeepers (they should never be captain)
        team_data = team_data[team_data["position"] != "GK"]

        if team_data.empty:
            return {
                "error": "No valid captain options",
                "reason": "All available players are goalkeepers or have been filtered out",
                "available_players": len(self.data[self.data["player_id"].isin(team_ids)]),
                "suggestion": "Ensure your team has at least 2 outfield players with complete data in the database"
            }

        if len(team_data) < 2:
            return {
                "error": "Insufficient players for captain selection",
                "available": len(team_data),
                "required": 2,
                "suggestion": "Run 'uv run python fpl.py fetch-data' to populate team data"
            }

        # Create optimization problem
        prob = pulp.LpProblem("Captain_Selection", pulp.LpMaximize)

        # Decision variables (binary for each player)
        captain_vars = {}
        vice_vars = {}

        for _, player in team_data.iterrows():
            captain_vars[player["player_id"]] = pulp.LpVariable(
                f"captain_{player['player_id']}", cat="Binary"
            )
            vice_vars[player["player_id"]] = pulp.LpVariable(
                f"vice_{player['player_id']}", cat="Binary"
            )

        # Use centralized captain scoring function for consistency
        def get_captain_score(player):
            """Wrapper to use centralized captain scoring - returns expected captain points"""
            result = calculate_captain_selection_score(player, consider_effective_ownership)
            return result['expected_captain_points']  # Use actual expected FPL points when captained

        # Objective: Maximize expected captain returns
        total_score = pulp.lpSum(
            [
                captain_vars[player["player_id"]] * get_captain_score(player) * 1.0
                + vice_vars[player["player_id"]]
                * get_captain_score(player)
                * 0.3  # Vice worth 30%
                for _, player in team_data.iterrows()
            ]
        )

        prob += total_score, "Captain_Score"

        # Constraints

        # Get unique player IDs to avoid duplicate constraints
        unique_player_ids = team_data["player_id"].unique()

        # 1. Exactly one captain
        prob += (
            pulp.lpSum([captain_vars[pid] for pid in unique_player_ids]) == 1,
            "One_Captain",
        )

        # 2. Exactly one vice-captain
        prob += (
            pulp.lpSum([vice_vars[pid] for pid in unique_player_ids]) == 1,
            "One_Vice_Captain",
        )

        # 3. Captain and vice must be different players
        for pid in unique_player_ids:
            prob += captain_vars[pid] + vice_vars[pid] <= 1, f"Different_{pid}"

        # Solve
        solver = pulp.PULP_CBC_CMD(msg=0)
        status = prob.solve(solver)

        if status != pulp.LpStatusOptimal:
            # No fallback - raise error so we can fix the issue
            raise ValueError(
                f"MILP captaincy optimization failed: {pulp.LpStatus[status]}\n"
                f"This should not happen with a valid team. Please check the data."
            )

        # Extract results
        captain = None
        vice_captain = None

        for _, player in team_data.iterrows():
            if captain_vars[player["player_id"]].varValue == 1:
                captain = {
                    "id": player["player_id"],
                    "name": player["player_name"],
                    "team": player.get("team_name", player.get("team", "Unknown")),
                    "score": get_captain_score(player),
                    "form": player.get("form", 0),
                    "fixture_difficulty": player.get("fixture_difficulty", 3),
                }
            if vice_vars[player["player_id"]].varValue == 1:
                vice_captain = {
                    "id": player["player_id"],
                    "name": player["player_name"],
                    "team": player.get("team_name", player.get("team", "Unknown")),
                    "score": get_captain_score(player),
                    "form": player.get("form", 0),
                    "fixture_difficulty": player.get("fixture_difficulty", 3),
                }

        return {
            "captain": captain,
            "vice_captain": vice_captain,
            "method": "MILP",
            "optimization_status": "optimal",
        }


class MILPChipAdvisor:
    """
    MILP-based chip timing advisor
    Optimizes when to play chips for maximum benefit
    """

    def __init__(self, scorer, data: pd.DataFrame):
        self.scorer = scorer
        self.data = data

    def optimize_wildcard_team(self, budget: float = 100.0) -> dict:
        """
        Optimize complete team rebuild using wildcard (uses existing TeamOptimizer)

        Args:
            budget: Total budget available

        Returns:
            Optimal wildcard team
        """
        from src.team_optimizer import TeamOptimizer

        optimizer = TeamOptimizer()
        result = optimizer.recommend_team(strategy="balanced")

        if "error" not in result:
            result["chip_type"] = "wildcard"
            result["recommendation"] = "Use wildcard to rebuild with this optimal team"

        return result

    def evaluate_bench_boost(self, team_ids: list[int]) -> dict:
        """
        Evaluate if bench boost should be used this week

        Args:
            team_ids: All 15 player IDs

        Returns:
            Bench boost recommendation
        """
        # Score all players first
        scored_data = self.scorer.score_all_players(self.data)
        team_data = scored_data[scored_data["player_id"].isin(team_ids)]

        # Identify likely bench players (lowest scoring per position after filling starting 11)
        # Assume 1 GK, 3-5 DEF, 2-5 MID, 1-3 FWD in starting 11
        # So bench is typically: 1 GK, 1-2 DEF, 1-2 MID, 0-1 FWD

        gks = team_data[team_data["position"] == "GK"].nsmallest(1, "model_score")
        defs = team_data[team_data["position"] == "DEF"].nsmallest(2, "model_score")
        mids = team_data[team_data["position"] == "MID"].nsmallest(2, "model_score")
        fwds = team_data[team_data["position"] == "FWD"].nsmallest(1, "model_score")

        # Likely bench (bottom 4 players)
        likely_bench = pd.concat([gks, defs, mids, fwds]).nsmallest(4, "model_score")

        if likely_bench.empty:
            return {"use": False, "reason": "Could not identify bench players"}

        # Calculate bench expected points
        bench_score = likely_bench["model_score"].sum()
        avg_bench_score = bench_score / 4

        # Check bench fixture difficulty
        if "fixture_difficulty" in likely_bench.columns:
            avg_difficulty = likely_bench["fixture_difficulty"].mean()
        else:
            avg_difficulty = 3.0

        # Decision logic
        reasons = []
        confidence = 0

        if avg_bench_score > 5:  # Strong bench expected points
            reasons.append(
                f"Strong bench scoring potential ({bench_score:.1f} total points expected)"
            )
            confidence += 3

        if avg_difficulty < 2.5:  # Easy fixtures
            reasons.append(f"Favorable bench fixtures (avg difficulty: {avg_difficulty:.1f})")
            confidence += 2

        # Check for DGW (Double Gameweek) - simplified check
        if "is_dgw" in team_data.columns and team_data["is_dgw"].any():
            reasons.append("Double gameweek - bench players play twice!")
            confidence += 5

        # Make recommendation
        if confidence >= 5:
            return {
                "use": True,
                "confidence": "high",
                "expected_bench_points": bench_score,
                "reasons": reasons,
                "bench_players": [
                    {"name": p["player_name"], "expected_points": p["model_score"]}
                    for _, p in likely_bench.iterrows()
                ],
            }
        elif confidence >= 3:
            return {
                "use": "consider",
                "confidence": "medium",
                "expected_bench_points": bench_score,
                "reasons": reasons,
            }
        else:
            return {
                "use": False,
                "confidence": "low",
                "reason": "Bench not strong enough this week",
                "expected_bench_points": bench_score,
            }

    def evaluate_triple_captain(self, team_ids: list[int]) -> dict:
        """
        Evaluate if triple captain should be used

        Args:
            team_ids: Player IDs in team

        Returns:
            Triple captain recommendation
        """
        # Score all players first
        scored_data = self.scorer.score_all_players(self.data)
        team_data = scored_data[scored_data["player_id"].isin(team_ids)]

        # Find best captain option
        non_gk = team_data[team_data["position"] != "GK"]
        if non_gk.empty:
            return {
                "use": False,
                "reason": "No valid captain options - all players are goalkeepers or filtered out",
                "suggestion": "Run 'fetch-data' to populate complete team data"
            }

        best_player = non_gk.nlargest(1, "model_score").iloc[0]

        # Calculate expected triple captain return
        expected_return = best_player["model_score"] * 3  # Triple points

        # Decision factors
        reasons = []
        confidence = 0

        # Check if it's a premium player with high ceiling
        if best_player["price"] > 11:  # Premium player
            reasons.append(f"{best_player['player_name']} is a premium player")
            confidence += 1

        # Check form
        if "form" in best_player and best_player["form"] > 8:
            reasons.append(f"Exceptional form ({best_player['form']:.1f})")
            confidence += 3

        # Check fixture
        if "fixture_difficulty" in best_player and best_player["fixture_difficulty"] <= 2:
            reasons.append(
                f"Very favorable fixture (difficulty: {best_player['fixture_difficulty']})"
            )
            confidence += 3

        # Check for DGW
        if "is_dgw" in best_player and best_player["is_dgw"]:
            reasons.append("Double gameweek - plays twice!")
            confidence += 5

        # Check expected return threshold
        if expected_return > 30:  # Very high expected return
            reasons.append(f"Exceptional expected return ({expected_return:.1f} points)")
            confidence += 3
        elif expected_return > 20:
            reasons.append(f"Strong expected return ({expected_return:.1f} points)")
            confidence += 1

        # Make recommendation
        if confidence >= 6:
            return {
                "use": True,
                "player": best_player["player_name"],
                "expected_points": expected_return,
                "confidence": "high",
                "reasons": reasons,
            }
        elif confidence >= 4:
            return {
                "use": "consider",
                "player": best_player["player_name"],
                "expected_points": expected_return,
                "confidence": "medium",
                "reasons": reasons,
            }
        else:
            return {
                "use": False,
                "confidence": "low",
                "reason": "Wait for better opportunity (DGW or exceptional fixture)",
                "best_option": best_player["player_name"],
                "expected_points": expected_return,
            }
