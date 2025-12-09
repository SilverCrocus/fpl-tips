#!/usr/bin/env python
"""
Main FPL Recommender CLI
Run with: uv run python -m src.main
"""
import asyncio
import functools
import json
import logging
import warnings
from datetime import datetime
from pathlib import Path

import click
import pandas as pd
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table

# Suppress pandas warnings that are handled in the code
warnings.filterwarnings('ignore', category=pd.errors.SettingWithCopyWarning)
warnings.filterwarnings('ignore', category=FutureWarning, module='pandas')
# Suppress sequence_builder warnings
warnings.filterwarnings('ignore', category=FutureWarning, module='src.data.sequence_builder')

from src.data.data_merger import DataMerger

# Import our modules
from src.data.fpl_api import FPLAPICollector
from src.data.odds_api import PlayerPropsCollector
from src.models.backtester import Backtester
from src.models.rule_based_scorer import RuleBasedScorer, ScoringWeights
from src.models.lstm_scorer import LSTMScorer, HybridScorer
from src.models.train_lstm import LSTMTrainer
from src.models.xgboost_scorer import XGBoostScorer

# V2 imports (Monte Carlo system)
try:
    from src.v2 import FPLOrchestrator
    from src.v2.optimizer import CaptainSelector
    V2_AVAILABLE = True
except ImportError:
    V2_AVAILABLE = False

# Setup
load_dotenv()
console = Console()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@click.group()
def cli():
    """FPL Transfer & Strategy Recommender"""
    pass


def async_command(f):
    """Decorator to properly handle async Click commands"""

    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        return asyncio.run(f(*args, **kwargs))

    return wrapper


def _load_scoring_weights() -> ScoringWeights:
    """Load scoring weights from config file"""
    weights_file = "config/scoring_weights.json"
    try:
        with open(weights_file) as f:
            weights_data = json.load(f)
        return ScoringWeights.from_dict(weights_data)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Scoring weights config not found at {weights_file}. Create the config file with position-specific weights."
        )


@cli.command(name="fetch")  # Simplified name
@click.option("--gameweek", "-gw", type=int, help="Gameweek number")
@async_command
async def fetch_data(gameweek):
    """Fetch latest data from FPL and Odds APIs"""
    console.print(Panel.fit("[bold cyan]FPL Data Fetcher[/bold cyan]"))

    with console.status("[bold green]Fetching FPL data..."):
        async with FPLAPICollector() as fpl_collector:
            # Get bootstrap data
            bootstrap = await fpl_collector.get_bootstrap_data()

            # Get current gameweek if not specified
            if not gameweek:
                for event in bootstrap["events"]:
                    if event["is_current"]:
                        gameweek = event["id"]
                        break

            console.print(f"[green]✓[/green] Fetching data for Gameweek {gameweek}")

            # CRITICAL FIX: Use single-gameweek extraction to prevent data leakage
            console.print("[yellow]→[/yellow] Extracting single-gameweek stats (NOT cumulative)...")
            players_df = await fpl_collector.get_players_gameweek_data(gameweek, use_cache=True)

            # Get fixtures separately
            fixtures = await fpl_collector.get_fixtures(gameweek)
            fixtures_df = fpl_collector.process_fixtures_data(fixtures)

            console.print(f"[green]✓[/green] Found {len(players_df)} players with single-GW stats")
            console.print(f"[green]✓[/green] Found {len(fixtures_df)} fixtures")

    # Fetch REAL player prop odds from US bookmakers
    with console.status("[bold green]Fetching real player goal scorer odds..."):
        async with PlayerPropsCollector() as odds_collector:
            try:
                # Get all player goal scorer odds for current gameweek
                player_odds = await odds_collector.get_all_player_props_for_gameweek()

                if not player_odds.empty:
                    # Show summary of odds data
                    num_matches = player_odds["match_id"].nunique()
                    num_players = len(player_odds)
                    bookmakers = player_odds["bookmaker_title"].unique()

                    console.print("[green]✓[/green] Retrieved REAL player odds:")
                    console.print(f"  • {num_players} player odds across {num_matches} matches")
                    console.print(f"  • Bookmakers: {', '.join(bookmakers[:3])}")

                    # Match player names to FPL data
                    player_odds = odds_collector.match_players_to_fpl(player_odds, players_df)
                    console.print("[green]✓[/green] Matched odds to FPL player data")

                    # Show how many players we matched
                    if "has_real_odds" in player_odds.columns:
                        matched_count = player_odds[player_odds["has_real_odds"]][
                            "player_id"
                        ].nunique()
                        console.print(f"  • {matched_count} FPL players have real bookmaker odds")

                    # Fetch clean sheet probabilities from BTTS odds
                    console.print(
                        "[yellow]→[/yellow] Fetching clean sheet probabilities from BTTS odds..."
                    )
                    clean_sheet_data = await odds_collector.get_all_clean_sheet_probabilities()
                    if not clean_sheet_data.empty:
                        console.print(
                            f"[green]✓[/green] Retrieved clean sheet probabilities for {len(clean_sheet_data)} teams"
                        )
                    else:
                        console.print(
                            "[yellow]⚠[/yellow] No clean sheet data available (BTTS markets may not be available)"
                        )
                        clean_sheet_data = None
                else:
                    console.print(
                        "[red]✗[/red] No player odds available - cannot provide accurate recommendations"
                    )
                    console.print(
                        "[yellow]Note: This system requires real bookmaker odds for accuracy[/yellow]"
                    )
                    player_odds = None
                    clean_sheet_data = None

            except Exception as e:
                console.print(f"[red]Error fetching odds: {e}[/red]")
                console.print("[red]Please ensure ODDS_API_KEY is set in your .env file[/red]")
                raise

    # Merge data
    console.print("[bold]Merging data sources...[/bold]")
    merger = DataMerger()

    # Fetch additional fixtures for next 5 gameweeks
    all_fixtures = []
    async with FPLAPICollector() as fpl_collector:
        for gw in range(gameweek, min(gameweek + 5, 39)):  # Get next 5 GWs or until end of season
            gw_fixtures = await fpl_collector.get_fixtures(gw)
            if gw_fixtures:
                fixtures_df_temp = fpl_collector.process_fixtures_data(gw_fixtures)
                fixtures_df_temp["event"] = gw
                all_fixtures.append(fixtures_df_temp)

    # Combine all fixtures
    if all_fixtures:
        extended_fixtures_df = pd.concat(all_fixtures, ignore_index=True)
    else:
        extended_fixtures_df = fixtures_df

    # Ensure clean_sheet_data is defined if not fetching odds
    if "clean_sheet_data" not in locals():
        clean_sheet_data = None

    unified_data = merger.create_unified_dataset(
        players_df,
        player_odds if player_odds is not None and not player_odds.empty else None,
        clean_sheet_data,  # Clean sheet data (new parameter)
        None,  # Elo data would go here
        extended_fixtures_df,  # Pass fixtures data
        gameweek=gameweek,
        season="2025-26",
    )

    # Validate data before saving (ensure single-gameweek stats, not cumulative)
    if 'minutes' in unified_data.columns:
        max_minutes = unified_data['minutes'].max()
        if max_minutes > 120:
            console.print(
                f"[yellow]⚠[/yellow] Warning: MAX(minutes) = {max_minutes} suggests cumulative data. "
                f"Single-gameweek should have MAX(minutes) <= 120."
            )
            console.print(
                "[yellow]Tip:[/yellow] If data looks cumulative, the fetch code is working correctly "
                "but you may have old data in the database."
            )
        else:
            console.print(f"[green]✓[/green] Data validation passed: MAX(minutes) = {max_minutes} <= 120")

    # CRITICAL FIX: Validate required point columns exist
    required_point_cols = ['gameweek_points', 'total_points']
    missing_cols = [col for col in required_point_cols if col not in unified_data.columns]

    if missing_cols:
        console.print(
            f"[red]✗[/red] Error: Missing required columns: {missing_cols}\n"
            f"[yellow]gameweek_points[/yellow] = single-gameweek score (for predictions)\n"
            f"[yellow]total_points[/yellow] = cumulative season score (for value metrics)"
        )
        raise ValueError(f"Data incomplete: missing {missing_cols}")
    else:
        console.print(
            f"[green]✓[/green] Required point columns present: "
            f"gameweek_points (single-GW), total_points (season cumulative)"
        )

    # Save to database
    merger.save_to_database(unified_data)
    merger.close()

    console.print(f"[green]✓[/green] Saved {len(unified_data)} player records to database")


@cli.command(name="fetch-data")  # Keep old name as alias
@click.option("--gameweek", "-gw", type=int, help="Gameweek number")
@async_command
async def fetch_data_alias(gameweek):
    """Fetch latest data from FPL and Odds APIs (alias for 'fetch')"""
    await fetch_data(gameweek)


@cli.command(name="top10")
@click.option("--position", "-p", type=click.Choice(["GK", "DEF", "MID", "FWD"]), help="Filter by position")
@click.option("--max-price", "-mp", type=float, help="Maximum price filter")
def top10(position, max_price):
    """Show top 10 players by expected points"""
    console.print(Panel.fit("[bold cyan]Top 10 FPL Players[/bold cyan]"))

    # Load latest data
    merger = DataMerger()
    data = merger.get_latest_data(top_n=500)

    if data.empty:
        console.print("[red]No data found. Run 'fpl fetch' first.[/red]")
        merger.close()
        return

    # Score players using LSTM
    weights = _load_scoring_weights()
    model_path = Path("models/lstm")
    if not model_path.exists():
        console.print("[red]LSTM models not found. Run 'fpl train-lstm' first.[/red]")
        merger.close()
        return

    scorer_obj = LSTMScorer(weights, lstm_model_path=str(model_path))
    scored_data = scorer_obj.score_all_players(data)

    # Filter by position and price if specified
    filtered = scored_data.copy()
    if position:
        filtered = filtered[filtered["position"] == position]
    if max_price:
        filtered = filtered[filtered["price"] <= max_price]

    # Get top 10
    top_players = filtered.nlargest(10, "model_score")

    # Display table
    table = Table(title="Top 10 Players")
    table.add_column("#", style="dim", width=3)
    table.add_column("Player", style="cyan")
    table.add_column("Team", style="blue")
    table.add_column("Pos", justify="center")
    table.add_column("Price", style="yellow", justify="right")
    table.add_column("Score", style="green", justify="right")
    table.add_column("Form", justify="right")
    table.add_column("Own%", justify="right")

    for i, (_, player) in enumerate(top_players.iterrows(), 1):
        table.add_row(
            str(i),
            player["player_name"],
            player.get("team_name", "Unknown"),
            player["position"],
            f"£{player['price']:.1f}",
            f"{player['model_score']:.1f}",
            f"{player.get('form', 0):.1f}",
            f"{player.get('selected_by_percent', 0):.1f}%"
        )

    console.print(table)
    merger.close()


@cli.command(name="train-lstm")
@click.option("--epochs", "-e", type=int, default=50, help="Number of training epochs")
@click.option("--batch-size", "-b", type=int, default=32, help="Batch size for training")
def train_lstm(epochs, batch_size):
    """Train LSTM models on historical data"""
    console.print(Panel.fit("[bold cyan]Training LSTM Models[/bold cyan]"))

    # Import and run the training script
    from src.models.train_lstm import LSTMTrainer

    trainer = LSTMTrainer(
        data_path="data/FPL Player Stats(2016-2024).csv",
        model_dir="models/lstm"
    )

    # Check if historical data exists
    data_path = Path("data/FPL Player Stats(2016-2024).csv")
    if not data_path.exists():
        console.print("[red]Historical data not found![/red]")
        console.print("Please ensure 'data/FPL Player Stats(2016-2024).csv' exists")
        return

    # Train models
    try:
        console.print("[yellow]Preparing data...[/yellow]")
        data = trainer.prepare_data()

        console.print("[yellow]Training position-specific models...[/yellow]")
        trainer.train_all_positions(
            data,
            epochs=epochs,
            batch_size=batch_size,
            early_stopping_patience=10
        )

        console.print("[green]✓ LSTM models trained successfully![/green]")
        console.print("Models saved to: models/lstm/")
    except Exception as e:
        console.print(f"[red]Training failed: {e}[/red]")
        import traceback
        traceback.print_exc()


@cli.command()
@click.option(
    "--position", "-p", type=click.Choice(["GK", "DEF", "MID", "FWD"]), help="Filter by position"
)
@click.option("--max-price", "-mp", type=float, help="Maximum price filter")
@click.option("--top", "-t", type=int, default=10, help="Number of players to show")
@click.option("--scorer", "-s", type=click.Choice(["lstm", "xgboost", "hybrid", "rule-based"]), default="xgboost", help="Scorer type")
def recommend(position, max_price, top, scorer):
    """Get player recommendations"""
    console.print(Panel.fit("[bold cyan]FPL Player Recommendations[/bold cyan]"))

    # Load latest data
    merger = DataMerger()
    data = merger.get_latest_data(top_n=500)

    if data.empty:
        console.print("[red]No data found. Run 'fetch-data' first.[/red]")
        return

    # Score players (only those with real odds)
    weights = _load_scoring_weights()

    # Select scorer based on option
    if scorer == "lstm":
        model_path = Path("models/lstm")
        if not model_path.exists():
            console.print("[red]LSTM models not found. Run 'train-lstm' first.[/red]")
            return
        scorer_obj = LSTMScorer(weights, lstm_model_path=str(model_path))
    elif scorer == "xgboost":
        model_path = Path("models/xgboost")
        if not model_path.exists():
            console.print("[red]XGBoost models not found. Run 'train-xgboost' first.[/red]")
            return
        scorer_obj = XGBoostScorer(weights, model_path=str(model_path))
    elif scorer == "hybrid":
        model_path = Path("models/lstm")
        scorer_obj = HybridScorer(weights, lstm_model_path=str(model_path) if model_path.exists() else None)
    else:
        scorer_obj = RuleBasedScorer(weights)

    scored = scorer_obj.score_all_players(data)

    if scored.empty:
        console.print("[red]No players with real odds found![/red]")
        console.print("Please run 'fetch-data' to get latest odds data.")
        merger.close()
        return

    # Filter
    if position:
        scored = scored[scored["position"] == position]
    if max_price:
        scored = scored[scored["price"] <= max_price]

    # Get top players
    top_players = scored.head(top)

    # Create table
    table = Table(title=f"Top {top} Player Recommendations")
    table.add_column("Rank", style="cyan", justify="center")
    table.add_column("Player", style="magenta")
    table.add_column("Team", style="yellow")
    table.add_column("Pos", style="green", justify="center")
    table.add_column("Price", style="red", justify="right")
    table.add_column("Score", style="bold cyan", justify="right")
    table.add_column("Form", justify="right")
    table.add_column("Points", justify="right")

    for idx, (_, player) in enumerate(top_players.iterrows(), 1):
        table.add_row(
            str(idx),
            player["player_name"],
            player.get("team_name", "N/A"),
            player["position"],
            f"£{player['price']:.1f}",
            f"{player['model_score']:.1f}",
            f"{player.get('form', 0):.1f}",
            str(int(player.get("total_points", 0))),
        )

    console.print(table)
    merger.close()


@cli.command(name="quick-build")
@click.option("--budget", "-b", type=float, default=100.0, help="Team budget")
@click.option("--scorer", "-s", type=click.Choice(["lstm", "xgboost", "hybrid", "rule-based"]), default="xgboost", help="Scorer type")
def quick_build_team(budget, scorer):
    """Quickly build optimal team within budget"""
    console.print(Panel.fit("[bold cyan]FPL Team Builder[/bold cyan]"))

    # Load data
    merger = DataMerger()
    data = merger.get_latest_data(top_n=500)

    if data.empty:
        console.print("[red]No data found. Run 'fetch-data' first.[/red]")
        return

    # Score players
    weights = _load_scoring_weights()

    # Select scorer based on option
    if scorer == "lstm":
        model_path = Path("models/lstm")
        if not model_path.exists():
            console.print("[red]LSTM models not found. Run 'train-lstm' first.[/red]")
            return
        scorer_obj = LSTMScorer(weights, lstm_model_path=str(model_path))
    elif scorer == "xgboost":
        model_path = Path("models/xgboost")
        if not model_path.exists():
            console.print("[red]XGBoost models not found. Run 'train-xgboost' first.[/red]")
            return
        scorer_obj = XGBoostScorer(weights, model_path=str(model_path))
    elif scorer == "hybrid":
        model_path = Path("models/lstm")
        scorer_obj = HybridScorer(weights, lstm_model_path=str(model_path) if model_path.exists() else None)
    else:
        scorer_obj = RuleBasedScorer(weights)

    scored = scorer_obj.score_all_players(data)

    # Build team with constraints
    team = build_optimal_team(scored, budget)

    # Display team
    display_team(team, console)
    merger.close()


def build_optimal_team(players_df, budget):
    """Build optimal team respecting FPL constraints with improved algorithm

    Uses a value-based approach that balances high scorers with budget players
    """
    if "model_score" not in players_df.columns:
        return {"players": [], "total_cost": 0, "remaining_budget": budget}

    selected = []
    spent = 0.0

    # Position requirements
    positions_needed = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}

    team_counts = {}

    # Calculate value score (points per million) for better selection
    players_df = players_df.copy()
    safe_price = players_df["price"].clip(lower=0.1)
    players_df["value_score"] = players_df["model_score"] / safe_price

    # Strategy: Mix high-scoring premiums with value picks

    # First pass: Get 1-2 premium players per position (high score, regardless of price)
    premiums_per_pos = {"GK": 1, "DEF": 2, "MID": 2, "FWD": 1}

    for position, premium_count in premiums_per_pos.items():
        pos_players = players_df[players_df["position"] == position].sort_values(
            "model_score", ascending=False
        )

        added = 0
        for _, player in pos_players.iterrows():
            if added >= premium_count:
                break

            team = player["team_name"]
            if team in team_counts and team_counts[team] >= 3:
                continue

            # For premiums, allow up to 15% of budget per player
            if player["price"] > budget * 0.15:
                continue

            if spent + player["price"] > budget * 0.85:  # Reserve 15% for bench
                continue

            selected.append(
                {
                    "player_id": player["player_id"],
                    "player_name": player["player_name"],
                    "position": player["position"],
                    "team": team,
                    "price": player["price"],
                    "score": player["model_score"],
                    "total_points": player["total_points"] if "total_points" in player else 0,
                }
            )

            spent += player["price"]
            team_counts[team] = team_counts[team] + 1 if team in team_counts else 1
            added += 1

    # Second pass: Fill remaining slots with best value players
    for position, count in positions_needed.items():
        current_count = sum(1 for p in selected if p["position"] == position)

        if current_count < count:
            # Get value players (good score per million)
            pos_players = players_df[
                (players_df["position"] == position)
                & (~players_df["player_id"].isin([p["player_id"] for p in selected]))
            ].sort_values("value_score", ascending=False)

            for _, player in pos_players.iterrows():
                if current_count >= count:
                    break

                team = player["team_name"]
                if team in team_counts and team_counts[team] >= 3:
                    continue

                if spent + player["price"] > budget:
                    continue

                selected.append(
                    {
                        "player_id": player["player_id"],
                        "player_name": player["player_name"],
                        "position": player["position"],
                        "team": team,
                        "price": player["price"],
                        "score": player["model_score"],
                        "total_points": player["total_points"] if "total_points" in player else 0,
                    }
                )

                spent += player["price"]
                team_counts[team] = team_counts[team] + 1 if team in team_counts else 1
                current_count += 1

    # Final pass: If still missing players, get cheapest valid options
    for position, count in positions_needed.items():
        current_count = sum(1 for p in selected if p["position"] == position)

        if current_count < count:
            remaining_players = players_df[
                (players_df["position"] == position)
                & (~players_df["player_id"].isin([p["player_id"] for p in selected]))
            ].sort_values("price")

            for _, player in remaining_players.iterrows():
                if current_count >= count:
                    break

                team = player["team_name"]
                if team in team_counts and team_counts[team] >= 3:
                    continue

                if spent + player["price"] > budget:
                    # If we can't afford anyone, we have a problem
                    logger.warning(f"Cannot complete team within budget for {position}")
                    break

                selected.append(
                    {
                        "player_id": player["player_id"],
                        "player_name": player["player_name"],
                        "position": player["position"],
                        "team": team,
                        "price": player["price"],
                        "score": player["model_score"],
                        "total_points": player["total_points"] if "total_points" in player else 0,
                    }
                )

                spent += player["price"]
                team_counts[team] = team_counts[team] + 1 if team in team_counts else 1
                current_count += 1

    return {"players": selected, "total_cost": spent, "remaining_budget": budget - spent}


def display_team(team, console):
    """Display team in a nice format"""
    # Group by position
    positions = {"GK": [], "DEF": [], "MID": [], "FWD": []}

    for player in team["players"]:
        positions[player["position"]].append(player)

    # Create table
    table = Table(title="Your Optimal FPL Team")
    table.add_column("Position", style="cyan")
    table.add_column("Player", style="magenta")
    table.add_column("Team", style="yellow")
    table.add_column("Price", style="red", justify="right")
    table.add_column("Score", style="bold green", justify="right")

    for pos in ["GK", "DEF", "MID", "FWD"]:
        for player in positions[pos]:
            table.add_row(
                pos,
                player["player_name"],
                player["team"],
                f"£{player['price']:.1f}",
                f"{player['score']:.1f}",
            )

    console.print(table)
    console.print(f"\n[bold]Total Cost:[/bold] £{team['total_cost']:.1f}")
    console.print(f"[bold]Remaining:[/bold] £{team['remaining_budget']:.1f}")


@cli.command()
@click.option(
    "--min-odds", type=float, default=3.0, help="Minimum goal odds (lower = more likely to score)"
)
@click.option("--max-ownership", type=float, default=5.0, help="Maximum ownership %")
@click.option("--top", "-n", type=int, default=10, help="Number of differentials to show")
def differentials(min_odds, max_ownership, top):
    """Find differential players with high goal probability but low ownership"""
    console.print(Panel.fit("[bold cyan]FPL Differential Finder[/bold cyan]"))

    # Load data
    merger = DataMerger()
    data = merger.load_from_database()

    if data.empty:
        console.print("[red]No data found. Please run 'fetch-data' first.[/red]")
        return

    # Filter for differentials
    differentials_df = data[
        (data["prob_goal"] > (1 / min_odds))  # Good goal probability
        & (data["selected_by_percent"] < max_ownership)  # Low ownership
        & (data["chance_of_playing_next_round"] >= 75)  # Likely to play
    ]

    if differentials_df.empty:
        console.print(
            f"[yellow]No differentials found with odds < {min_odds} and ownership < {max_ownership}%[/yellow]"
        )
        return

    # Score and sort
    weights = _load_scoring_weights()
    scorer = RuleBasedScorer(weights)
    differentials_df["model_score"] = differentials_df.apply(scorer.score_player, axis=1)
    differentials_df = differentials_df.sort_values("model_score", ascending=False).head(top)

    # Display results
    table = Table(title=f"Top {top} Differential Players")
    table.add_column("Player", style="cyan")
    table.add_column("Team", style="yellow")
    table.add_column("Pos", style="green")
    table.add_column("Price", justify="right")
    table.add_column("Own%", justify="right")
    table.add_column("Goal%", justify="right")
    table.add_column("Score", justify="right")

    for _, player in differentials_df.iterrows():
        table.add_row(
            player["player_name"],
            player["team_name"],
            player["position"],
            f"£{player['price']:.1f}",
            f"{player['selected_by_percent']:.1f}%",
            f"{player['prob_goal']*100:.1f}%",
            f"{player['model_score']:.1f}",
        )

    console.print(table)
    merger.close()


@cli.command()
@click.option("--gameweek", "-gw", type=int, help="Gameweek to analyze")
def captain(gameweek):
    """Recommend best captain choices based on goal probability"""
    console.print(Panel.fit("[bold cyan]FPL Captain Selector[/bold cyan]"))

    # Load data for specific gameweek or latest
    merger = DataMerger()
    data = merger.load_from_database(gameweek=gameweek)

    # If no specific gameweek, get the latest gameweek for each player
    if gameweek is None and not data.empty:
        latest_gw = data.groupby("player_id")["gameweek"].max().reset_index()
        latest_gw.columns = ["player_id", "max_gameweek"]
        data = data.merge(latest_gw, on="player_id")
        data = data[data["gameweek"] == data["max_gameweek"]]
        data = data.drop("max_gameweek", axis=1)

    if data.empty:
        console.print("[red]No data found. Please run 'fetch-data' first.[/red]")
        return

    # Filter for likely starters
    # Use is_available column or default to all players if not available
    if "is_available" in data.columns:
        candidates = data[
            (data["is_available"] == 1) & (data["minutes"] > 60)  # Regular starters
        ].copy()  # Use copy to avoid SettingWithCopyWarning
    else:
        # Fallback: just use regular starters based on minutes
        candidates = data[data["minutes"] > 60].copy()

    # Calculate captain score (emphasizing goal probability)
    # Check which columns are available and build score accordingly
    captain_score = pd.Series(0.0, index=candidates.index)

    if "prob_goal" in candidates.columns:
        # Heavy weight on goals for captain selection
        captain_score = captain_score + candidates["prob_goal"] * 5.0

    if "prob_assist" in candidates.columns:
        # Convert to float to avoid downcasting warning
        prob_assist_values = pd.to_numeric(candidates["prob_assist"], errors='coerce').fillna(0.0)
        captain_score = captain_score + prob_assist_values * 2.0

    if "form" in candidates.columns:
        captain_score = captain_score + candidates["form"] * 0.3

    if "expected_goals" in candidates.columns:
        captain_score = captain_score + candidates["expected_goals"] * 2.0

    if "expected_assists" in candidates.columns:
        captain_score = captain_score + candidates["expected_assists"] * 1.5

    # Add total points as a factor if no odds data
    if "prob_goal" not in candidates.columns and "total_points" in candidates.columns:
        captain_score = captain_score + candidates["total_points"] * 0.1

    candidates["captain_score"] = captain_score

    # Get top 10 captain choices
    top_captains = candidates.nlargest(10, "captain_score")

    # Display results
    table = Table(title="Top Captain Choices")
    table.add_column("Rank", style="bold")
    table.add_column("Player", style="cyan")
    table.add_column("Team", style="yellow")
    table.add_column("vs", style="white")
    table.add_column("Goal%", justify="right", style="green")
    table.add_column("xPts", justify="right")
    table.add_column("Form", justify="right")
    table.add_column("Score", justify="right")

    for i, (_, player) in enumerate(top_captains.iterrows(), 1):
        goal_prob = player["prob_goal"] if "prob_goal" in player else 0
        form_val = player["form"] if "form" in player else 0

        table.add_row(
            str(i),
            player["player_name"],
            player["team_name"],
            player["opponent_team"] if "opponent_team" in player else "TBD",
            f"{goal_prob*100:.1f}%" if goal_prob > 0 else "N/A",
            f"{player['expected_goals']:.1f}" if "expected_goals" in player else "N/A",
            f"{form_val:.1f}",
            f"{player['captain_score']:.1f}",
        )

    console.print(table)

    # Add captaincy tips
    console.print("\n[bold]Captain Tips:[/bold]")
    if not top_captains.empty:
        top_pick = top_captains.iloc[0]
        goal_prob = top_pick["prob_goal"] if "prob_goal" in top_pick else 0

        if goal_prob > 0:
            console.print(
                f"• Top pick: [cyan]{top_pick['player_name']}[/cyan] with {goal_prob*100:.1f}% goal probability"
            )

            if goal_prob > 0.5:
                console.print(
                    "• [green]Strong captaincy choice - over 50% chance to score![/green]"
                )
            elif goal_prob > 0.35:
                console.print("• [yellow]Good captaincy choice - decent goal probability[/yellow]")
            else:
                console.print(
                    "• [red]Consider alternative options - low goal probability this week[/red]"
                )
        else:
            console.print(
                f"• Top pick: [cyan]{top_pick['player_name']}[/cyan] (based on form and expected stats)"
            )
            console.print(
                "• [yellow]No betting odds available - using historical performance[/yellow]"
            )

    merger.close()


@cli.command()
@click.option("--season", "-s", default="2024-25", help="Season to backtest")
@click.option("--start-gw", type=int, default=1, help="Starting gameweek")
@click.option("--end-gw", type=int, default=38, help="Ending gameweek")
def backtest(season, start_gw, end_gw):
    """Run backtest on historical data"""
    console.print(Panel.fit("[bold cyan]FPL Backtest Runner[/bold cyan]"))

    # Load historical data
    merger = DataMerger()
    data = merger.load_from_database(season=season)

    if data.empty:
        console.print(f"[red]No data found for season {season}[/red]")
        return

    # Create model and backtester
    weights = _load_scoring_weights()
    scorer = RuleBasedScorer(weights)
    backtester = Backtester(data, scorer)

    # Run backtest
    with console.status("[bold green]Running backtest..."):
        result = backtester.run_backtest(season, start_gw, end_gw)

    # Display results
    table = Table(title="Backtest Results")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green", justify="right")

    table.add_row("Total Points", str(result.total_points))

    # Handle average calculation safely
    if result.gameweek_points:
        avg_points = sum(result.gameweek_points) / len(result.gameweek_points)
        table.add_row("Average GW Points", f"{avg_points:.1f}")
    else:
        table.add_row("Average GW Points", "N/A")

    # Display team value correctly (it's actually the full team value, not just bank)
    if result.final_team_value > 50:  # Reasonable team value
        table.add_row("Final Team Value", f"£{result.final_team_value:.1f}m")
    else:
        table.add_row("Remaining Budget", f"£{result.final_team_value:.1f}m")

    table.add_row("Transfers Made", str(result.transfers_made))
    table.add_row("Captain Points", str(result.captain_points))
    table.add_row("Estimated Rank", f"Top {100-result.rank_percentile:.0f}%")

    console.print(table)

    # Add warning about missing data
    if result.total_points <= 0:
        console.print("\n[yellow]⚠️  Warning: Negative or zero points detected![/yellow]")
        console.print("[yellow]This usually means:[/yellow]")
        console.print("• [dim]The gameweek_points data is missing (NULL) in the database[/dim]")
        console.print("• [dim]You're using forecast data instead of historical data[/dim]")
        console.print(
            "• [dim]To properly backtest, you need historical data with actual points[/dim]"
        )
        console.print("\n[cyan]For current season predictions, use:[/cyan]")
        console.print("[green]  uv run fpl.py recommend[/green] - Get player recommendations")
        console.print("[green]  uv run fpl.py build-team[/green] - Build optimal team")
        console.print("[green]  uv run fpl.py captain[/green] - Get captain picks")

    merger.close()


@cli.command()
@click.argument("search_term")
@click.option("--team", "-t", help="Filter by team name")
@click.option(
    "--position", "-p", type=click.Choice(["GK", "DEF", "MID", "FWD"]), help="Filter by position"
)
@click.option("--max-price", "-m", type=float, help="Maximum price")
def search(search_term, team, position, max_price):
    """Search for players and get their IDs

    Examples:
        python src/main.py search Haaland
        python src/main.py search Salah --team Liverpool
        python src/main.py search Son --position MID
    """
    console.print(Panel.fit("[bold cyan]Player Search[/bold cyan]"))

    # Initialize database
    merger = DataMerger("data/fpl_data.db")

    # Load latest data
    data = merger.load_from_database()
    if data.empty:
        console.print("[red]No data available. Please run 'fetch-data' first.[/red]")
        merger.close()
        return

    # Search for players - handle accented characters
    import unicodedata

    def normalize_text(text):
        """Remove accents and special characters for matching"""
        if pd.isna(text):
            return ""
        # Remove accents
        nfd = unicodedata.normalize("NFD", str(text))
        without_accents = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
        return without_accents.lower()

    search_normalized = normalize_text(search_term)

    # Add normalized column for searching
    data["player_name_normalized"] = data["player_name"].apply(normalize_text)

    # Search both original and normalized names
    matches = data[
        data["player_name"].str.lower().str.contains(search_term.lower(), na=False)
        | data["player_name_normalized"].str.contains(search_normalized, na=False)
    ]

    # Apply filters
    if team:
        matches = matches[matches["team_name"].str.lower().str.contains(team.lower(), na=False)]
    if position:
        matches = matches[matches["position"] == position]
    if max_price:
        matches = matches[matches["price"] <= max_price]

    if matches.empty:
        console.print(f"[yellow]No players found matching '{search_term}'[/yellow]")
        merger.close()
        return

    # Sort by total points
    matches = matches.sort_values("total_points", ascending=False)

    # Create table
    table = Table(title=f"Players matching '{search_term}'")
    table.add_column("ID", style="cyan", justify="right")
    table.add_column("Player", style="green")
    table.add_column("Team", style="blue")
    table.add_column("Pos", justify="center")
    table.add_column("Price", style="yellow", justify="right")
    table.add_column("Points", justify="right")
    table.add_column("Form", justify="right")

    for _, player in matches.head(10).iterrows():
        table.add_row(
            str(player["player_id"]),
            player["player_name"],
            player["team_name"] if "team_name" in player else "Unknown",
            player["position"],
            f"£{player['price']:.1f}",
            str(int(player["total_points"])) if "total_points" in player else "N/A",
            f"{player['form']:.1f}" if "form" in player else "N/A",
        )

    console.print(table)
    console.print(f"\n[dim]Showing top {min(10, len(matches))} of {len(matches)} matches[/dim]")
    console.print(
        "\n[cyan]Use these IDs with:[/cyan] python src/main.py my-team -p 'ID1,ID2,ID3,...'"
    )
    merger.close()


@cli.command()
@click.argument("team_id", type=int, required=False)
@click.option(
    "--team-id",
    "-tid",
    "team_id_option",
    type=int,
    help="FPL Team ID (alternative to positional argument)",
)
@click.option("--player-ids", "-p", help='Comma-separated player IDs (e.g., "1,15,234")')
@click.option("--player-names", "-n", help="Comma-separated player names (will auto-find IDs)")
@click.option("--transfers", "-t", type=int, help="Number of free transfers available")
@click.option("--bank", "-b", type=float, help="Money in bank")
@click.option("--wildcard", "--wc", is_flag=True, help="Wildcard available")
@click.option("--free-hit", "--fh", is_flag=True, help="Free Hit available")
@click.option("--bench-boost", "--bb", is_flag=True, help="Bench Boost available")
@click.option("--triple-captain", "--tc", is_flag=True, help="Triple Captain available")
@click.option("--gameweek", "-gw", type=int, help="Gameweek to analyze")
@click.option("--no-interactive", is_flag=True, help="Disable interactive prompts")
@click.option("--scorer", "-s", type=click.Choice(["lstm", "xgboost", "hybrid", "rule-based"]), default="xgboost", help="Scorer type")
def my_team(
    team_id,
    team_id_option,
    player_ids,
    player_names,
    transfers,
    bank,
    wildcard,
    free_hit,
    bench_boost,
    triple_captain,
    gameweek,
    no_interactive,
    scorer,
):
    """Analyze your team and get personalized recommendations

    You can provide your FPL Team ID as a positional argument or use options.

    Examples:
        # SIMPLEST - Using FPL Team ID as argument:
        uv run fpl.py my-team 7954125

        # Alternative with option flag:
        uv run fpl.py my-team --team-id 7954125

        # Using player IDs (find with 'search' command):
        uv run fpl.py my-team -p '1,15,234,567'

        # Using player names (auto-searches):
        uv run fpl.py my-team -n 'Haaland,Salah,Saka,Rice'

        # With transfers and bank:
        uv run fpl.py my-team 7954125 -t 2 -b 1.5
    """
    console.print(Panel.fit("[bold cyan]My Team Analyzer[/bold cyan]"))

    # Initialize database first
    merger = DataMerger("data/fpl_data.db")

    # Handle both positional and option team_id (positional takes precedence)
    if team_id is None and team_id_option is not None:
        team_id = team_id_option

    # Get current gameweek if not specified
    current_gameweek = gameweek

    # Get current gameweek from FPL API if not provided
    if not current_gameweek:
        import asyncio
        from src.data.fpl_api import FPLAPICollector

        async def get_current_gw():
            async with FPLAPICollector() as collector:
                bootstrap = await collector.get_bootstrap_data()
                for event in bootstrap["events"]:
                    if event["is_current"]:
                        return event["id"]
                # If no current gameweek, find the latest finished one
                for event in reversed(bootstrap["events"]):
                    if event["finished"]:
                        return event["id"]
                return 1  # Default to 1 if can't determine

        current_gameweek = asyncio.run(get_current_gw())
        console.print(f"[dim]Using gameweek {current_gameweek}[/dim]")

    # Handle team ID if provided (highest priority)
    if team_id:
        console.print(f"[dim]Fetching team data for FPL Team ID: {team_id}...[/dim]")

        import asyncio
        from src.data.fpl_api import FPLAPICollector

        async def fetch_team_data():
            async with FPLAPICollector() as collector:
                try:
                    # Fetch team picks and history
                    team_picks = await collector.get_team_picks(team_id, current_gameweek)
                    team_history = await collector.get_team_history(team_id)
                    team_entry = await collector.get_team_entry(team_id)

                    # Transform to MyTeam structure
                    team_data = collector.transform_api_team_to_myteam(
                        team_picks, team_history, team_entry
                    )
                    return team_data, team_picks, team_history
                except ValueError as e:
                    console.print(f"[red]Error: {e}[/red]")
                    return None, None, None
                except Exception as e:
                    console.print(f"[red]Failed to fetch team data: {e}[/red]")
                    return None, None, None

        # Run async function
        team_data, team_picks, team_history = asyncio.run(fetch_team_data())

        if not team_data:
            console.print(
                "[yellow]Tip: Make sure the team ID is valid and the team is public[/yellow]"
            )
            merger.close()
            return

        # Display team info
        console.print(f"\n[green]✓ Found team: {team_data['team_name']}[/green]")
        console.print(f"  Manager: {team_data['manager_name']}")
        console.print(f"  Total Points: {team_data['total_points']}")
        console.print(
            f"  Overall Rank: {team_data['overall_rank']:,}" if team_data["overall_rank"] else ""
        )
        console.print(f"  Team Value: £{team_data['team_value']}m")
        console.print(f"  Bank: £{team_data['bank']}m")

        # Set values from fetched data
        team_ids = team_data["players"]
        player_ids = ",".join(str(pid) for pid in team_ids)

        # Override with fetched values if not explicitly provided
        if transfers is None:
            # FPL API doesn't provide free transfers directly, need to ask user
            if team_data["free_transfers"] is not None:
                transfers = team_data["free_transfers"]
        if bank is None:
            bank = team_data["bank"]
        if wildcard is None:
            wildcard = team_data["wildcard_available"]
        if free_hit is None:
            free_hit = team_data["free_hit_available"]
        if bench_boost is None:
            bench_boost = team_data["bench_boost_available"]
        if triple_captain is None:
            triple_captain = team_data["triple_captain_available"]

        # Set captain and vice captain from fetched data
        captain_id = team_data["captain"]
        vice_captain_id = team_data["vice_captain"]

    # Handle player names if provided
    if player_names and not player_ids:
        console.print("[dim]Finding player IDs from names...[/dim]")
        names_list = [n.strip() for n in player_names.split(",")]

        # Load data to search (use current gameweek to avoid duplicates)
        all_data = merger.load_from_database(gameweek=current_gameweek)
        if all_data.empty:
            console.print("[red]No data available. Please run 'fetch-data' first.[/red]")
            merger.close()
            return

        # Import for handling accented characters
        import unicodedata

        def normalize_text(text):
            """Remove accents and special characters for matching"""
            if pd.isna(text):
                return ""
            # Remove accents
            nfd = unicodedata.normalize("NFD", str(text))
            without_accents = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
            return without_accents.lower()

        # Add normalized column for searching
        all_data["player_name_normalized"] = all_data["player_name"].apply(normalize_text)

        found_ids = []
        not_found = []

        for name in names_list:
            name_lower = name.lower()
            name_normalized = normalize_text(name)

            # Try exact match first (both original and normalized)
            exact_match = all_data[
                (all_data["player_name"].str.lower() == name_lower)
                | (all_data["player_name_normalized"] == name_normalized)
            ]

            if not exact_match.empty:
                found_ids.append(str(exact_match.iloc[0]["player_id"]))
                console.print(
                    f"✓ Found: {name} → {exact_match.iloc[0]['player_name']} (ID {exact_match.iloc[0]['player_id']})"
                )
            else:
                # Try partial match (both original and normalized)
                partial_match = all_data[
                    all_data["player_name"].str.lower().str.contains(name_lower, na=False)
                    | all_data["player_name_normalized"].str.contains(name_normalized, na=False)
                ]
                if not partial_match.empty:
                    # Take the highest scoring player
                    best_match = partial_match.nlargest(1, "total_points").iloc[0]
                    found_ids.append(str(best_match["player_id"]))
                    console.print(
                        f"✓ Found: {name} → {best_match['player_name']} (ID {best_match['player_id']})"
                    )
                else:
                    not_found.append(name)

        if not_found:
            console.print(f"\n[yellow]Could not find: {', '.join(not_found)}[/yellow]")
            console.print("[dim]Use 'search' command to find exact player names[/dim]")

        if found_ids:
            player_ids = ",".join(found_ids)
            console.print(f"\n[green]Using player IDs: {player_ids}[/green]")
        else:
            console.print("[red]No players found![/red]")
            merger.close()
            return

    # Parse player IDs
    if not player_ids:
        console.print("[red]Please provide team ID, player IDs (-p) or player names (-n)[/red]")
        console.print("\n[yellow]Examples:[/yellow]")
        console.print("  uv run fpl.py my-team 7954125  # Simplest - just team ID")
        console.print("  uv run fpl.py my-team --team-id 7954125  # Alternative")
        console.print("  uv run fpl.py search Haaland  # Find player IDs")
        console.print("  uv run fpl.py my-team -p '1,15,234'  # Use player IDs")
        console.print("  uv run fpl.py my-team -n 'Haaland,Salah'  # Use player names")
        merger.close()
        return

    # Parse team_ids if not already set from team_id
    if not team_id:
        try:
            team_ids = [int(pid.strip()) for pid in player_ids.split(",")]
        except ValueError:
            console.print("[red]Invalid player IDs format. Use comma-separated numbers.[/red]")
            merger.close()
            return
        # Set default captain/vice captain for manual entry
        captain_id = team_ids[0] if team_ids else 0
        vice_captain_id = team_ids[1] if len(team_ids) > 1 else 0

    if len(team_ids) != 15:
        console.print(
            f"[yellow]Warning: You entered {len(team_ids)} players (expected 15)[/yellow]"
        )

    # Load data (merger already initialized above)
    # Always use current_gameweek which is now guaranteed to be set
    data = merger.load_from_database(gameweek=current_gameweek)

    # CRITICAL FIX: Validate data completeness and fallback if insufficient
    MIN_PLAYER_THRESHOLD = 100  # Need reasonable dataset size

    if data.empty:
        console.print("[red]✗[/red] No data found in database")
        console.print("[yellow]Action Required:[/yellow] Run 'uv run python fpl.py fetch-data' first\n")
        merger.close()
        return

    if len(data) < MIN_PLAYER_THRESHOLD:
        console.print(
            f"\n[yellow]⚠[/yellow]  Current gameweek (GW{current_gameweek}) data incomplete: "
            f"only {len(data)} players found"
        )
        console.print("[dim]   Expected at least 700+ players for complete dataset[/dim]")
        console.print("[dim]   Loading most recent complete gameweek data...[/dim]\n")

        # Fallback to most recent complete gameweek
        data = merger.get_latest_complete_gameweek_data(min_players=MIN_PLAYER_THRESHOLD)

        if data.empty:
            console.print(
                "[red]✗[/red] No complete gameweek data found in database\n"
                "[yellow]Action Required:[/yellow] Run 'uv run python fpl.py fetch-data' to populate data\n"
            )
            merger.close()
            return

        console.print(
            f"[green]✓[/green] Loaded {len(data)} players from most recent complete gameweek\n"
            f"[dim]   Note: Analysis will use slightly older data[/dim]\n"
        )

    # Create team object
    from src.my_team import ChipAdvisor, MyTeam, TeamAnalyzer

    # Interactive mode to get user inputs if not provided
    if not no_interactive:
        if transfers is None:
            console.print("\n[bold cyan]📝 Team Configuration[/bold cyan]")
            console.print("[dim]Press Enter for default values[/dim]\n")

            # Free transfers
            transfers_input = console.input("How many free transfers do you have? [default: 1]: ")
            transfers = int(transfers_input) if transfers_input else 1

        if bank is None:
            # Bank balance
            bank_input = console.input("How much money in the bank (£m)? [default: 0.0]: ")
            bank = float(bank_input) if bank_input else 0.0

        if not any([wildcard, free_hit, bench_boost, triple_captain]):
            # Power-ups/Chips
            console.print("\n[bold cyan]Available Power-ups/Chips:[/bold cyan]")
            wc_input = console.input("Do you have Wildcard available? (y/n) [default: y]: ")
            wildcard = wc_input.lower() != "n" if wc_input else True

            fh_input = console.input("Do you have Free Hit available? (y/n) [default: y]: ")
            free_hit = fh_input.lower() != "n" if fh_input else True

            bb_input = console.input("Do you have Bench Boost available? (y/n) [default: y]: ")
            bench_boost = bb_input.lower() != "n" if bb_input else True

            tc_input = console.input("Do you have Triple Captain available? (y/n) [default: y]: ")
            triple_captain = tc_input.lower() != "n" if tc_input else True
            console.print()

    # Set defaults if still not provided
    if transfers is None:
        transfers = 1
    if bank is None:
        bank = 0.0
    if wildcard is None:
        wildcard = True
    if free_hit is None:
        free_hit = True
    if bench_boost is None:
        bench_boost = True
    if triple_captain is None:
        triple_captain = True

    my_team = MyTeam(
        players=team_ids[:15],  # Ensure max 15
        captain=captain_id,  # Use captain from team ID or default
        vice_captain=vice_captain_id,  # Use vice captain from team ID or default
        bank=bank,
        free_transfers=transfers,
        wildcard_available=wildcard,  # Fixed: Don't invert
        free_hit_available=free_hit,
        bench_boost_available=bench_boost,
        triple_captain_available=triple_captain,
    )

    # CRITICAL FIX: Check data completeness before analysis
    # Prevents crash when database has incomplete team data
    team_player_ids = set(my_team.players[:15])
    available_player_ids = set(data["player_id"].tolist())
    missing_players = team_player_ids - available_player_ids

    if missing_players:
        console.print(
            f"\n[yellow]⚠[/yellow]  Warning: {len(missing_players)}/15 team players not found in database\n"
            f"[dim]   Available: {len(available_player_ids)}/15 players[/dim]\n"
            f"[yellow]   Recommendation:[/yellow] Run 'fetch-data' to populate complete player data\n"
            f"[dim]   Note: Some analyses may be limited with incomplete data[/dim]"
        )

        # If too few players, cannot perform meaningful analysis
        if len(available_player_ids) < 4:
            console.print(
                f"\n[red]✗[/red]  Error: Too few players ({len(available_player_ids)}) for meaningful analysis\n"
                f"[yellow]   Action Required:[/yellow] Run 'uv run python fpl.py fetch-data' first\n"
            )
            merger.close()
            return

    # Analyze team
    weights = _load_scoring_weights()

    # Select scorer based on option
    if scorer == "lstm":
        model_path = Path("models/lstm")
        if not model_path.exists():
            console.print("[red]LSTM models not found. Run 'train-lstm' first.[/red]")
            return
        scorer_obj = LSTMScorer(weights, lstm_model_path=str(model_path))
    elif scorer == "xgboost":
        model_path = Path("models/xgboost")
        if not model_path.exists():
            console.print("[red]XGBoost models not found. Run 'train-xgboost' first.[/red]")
            return
        scorer_obj = XGBoostScorer(weights, model_path=str(model_path))
    elif scorer == "hybrid":
        model_path = Path("models/lstm")
        scorer_obj = HybridScorer(weights, lstm_model_path=str(model_path) if model_path.exists() else None)
    else:
        scorer_obj = RuleBasedScorer(weights)

    # Score the data to add model_score column before analysis
    data = scorer_obj.score_all_players(data)

    # Fetch fixtures and bootstrap data for FixtureAnalyzer
    fixture_analyzer = None
    try:
        import asyncio
        from src.data.fpl_api import FPLAPICollector
        from src.data.fixture_analyzer import FixtureAnalyzer

        async def fetch_fixtures_data():
            async with FPLAPICollector() as collector:
                # Get bootstrap data for team mappings
                bootstrap = await collector.get_bootstrap_data()

                # Get fixtures for next 5 gameweeks
                all_fixtures = []
                for gw in range(current_gameweek, min(current_gameweek + 6, 39)):
                    fixtures = await collector.get_fixtures(gw)
                    all_fixtures.extend(fixtures)

                # Process fixtures into DataFrame
                fixtures_df = collector.process_fixtures_data(all_fixtures)
                return fixtures_df, bootstrap

        fixtures_df, bootstrap_data = asyncio.run(fetch_fixtures_data())

        # Create FixtureAnalyzer
        fixture_analyzer = FixtureAnalyzer(fixtures_df, bootstrap_data)
        console.print(f"[dim]✓ Loaded {len(fixtures_df)} fixtures for analysis[/dim]")

    except Exception as e:
        console.print(f"[yellow]⚠ Could not load fixture analyzer: {e}[/yellow]")
        console.print("[dim]Falling back to single-GW fixture analysis[/dim]")

    # Create analyzer with fixture analyzer
    analyzer = TeamAnalyzer(
        scorer_obj,
        data,
        fixture_analyzer=fixture_analyzer,
        current_gw=current_gameweek
    )
    analysis = analyzer.analyze_team(my_team)

    # Get team data
    team_data = data[data["player_id"].isin(my_team.players[:15])]

    # Get lineup suggestion early for breakdown calculation
    lineup = analyzer.get_lineup_suggestion(team_data)

    # Display team overview
    table = Table(title="Team Overview")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    team_value = analysis.get("total_team_value", 0)
    expected_pts = analysis.get("total_expected_points", 0)

    # Calculate breakdown if lineup is available
    if lineup and lineup.get("starting_11"):
        starting_pts = lineup.get("total_expected_points", 0)
        bench_pts = sum(p["expected_points"] for p in lineup.get("bench", []))

        # Find captain in starting XI and add captain bonus (captain scores 2x points)
        captain_bonus = 0.0
        starting_11_dict = lineup.get("starting_11", [])
        for player in starting_11_dict:
            # Match by name since lineup dict doesn't have player_id
            # Get player_id from team_data by matching name
            player_name = player.get("name", "")
            matching_player = team_data[team_data["player_name"] == player_name]
            if not matching_player.empty:
                player_id = matching_player.iloc[0]["player_id"]
                if player_id == captain_id:
                    captain_bonus = player.get("expected_points", 0)
                    break

        # Display with captain bonus
        if captain_bonus > 0:
            total_with_captain = starting_pts + captain_bonus
            squad_breakdown = f"{expected_pts + captain_bonus:.1f} pts (XI: {starting_pts:.1f} + Captain: {captain_bonus:.1f} + Bench: {bench_pts:.1f})"
        else:
            squad_breakdown = f"{expected_pts:.1f} pts (XI: {starting_pts:.1f} + Bench: {bench_pts:.1f})"
    else:
        squad_breakdown = f"{expected_pts:.1f} pts"

    table.add_row("Total Team Value", f"£{team_value:.1f}m")
    table.add_row("Squad Total (15 players)", squad_breakdown)
    table.add_row("Bank", f"£{bank:.1f}m")
    table.add_row("Free Transfers", str(transfers))

    # Position breakdown
    positions = analysis.get("position_breakdown", {})
    pos_str = f"GK:{positions.get('GK',0)} DEF:{positions.get('DEF',0)} MID:{positions.get('MID',0)} FWD:{positions.get('FWD',0)}"
    table.add_row("Formation", pos_str)

    console.print(table)

    # Show weaknesses
    weaknesses = analysis.get("weaknesses", [])
    if weaknesses:
        console.print("\n[bold red]⚠️  Team Issues:[/bold red]")
        for w in weaknesses[:5]:  # Show top 5 issues
            if w["type"] == "unavailable":
                console.print(f"• {w['player']} - [red]Unavailable/Injured[/red]")
            elif w["type"] == "poor_form":
                console.print(f"• {w['player']} - Poor form ({w['form']:.1f})")
            elif w["type"] == "hard_fixtures":
                console.print(f"• {w['player']} - Difficult fixtures ({w['difficulty']:.1f})")

    # Get transfer recommendations - use actual number of free transfers
    # (team_data already defined above)
    # CRITICAL FIX: Wrap transfer recommendations in try-catch for graceful error handling
    try:
        recommendations = analyzer.get_transfer_recommendations(my_team, num_transfers=transfers + 2)
    except ValueError as e:
        # Transfer optimization failed - show error but continue with rest of analysis
        console.print(f"\n[yellow]⚠[/yellow]  [bold]Transfer recommendations unavailable[/bold]")
        console.print(f"[yellow]   Reason:[/yellow] {str(e)}")
        console.print()  # Blank line for readability
        recommendations = []  # Continue with empty list

    # Check for fixture conflicts
    if recommendations:
        conflicts = analyzer.detect_fixture_conflicts(
            team_data, recommendations[: my_team.free_transfers]
        )

        if conflicts:
            console.print("\n[bold red]⚠️ Fixture Conflict Warning:[/bold red]")
            for conflict in conflicts:
                console.print(f"[yellow]{conflict['message']}[/yellow]")
                console.print(
                    f"  • {conflict['team1']}: {', '.join(conflict['team1_players'][:2])}"
                )
                console.print(
                    f"  • {conflict['team2']}: {', '.join(conflict['team2_players'][:2])}"
                )
            console.print(
                "[dim]Tip: Having attackers vs defenders from opposing teams means one's success hurts the other's clean sheet points![/dim]"
            )

    if recommendations:
        # Check if any hits are worth taking (skip if all hits are AVOID)
        free_transfers = recommendations[:transfers] if len(recommendations) > transfers else recommendations
        hit_transfers = recommendations[transfers:] if len(recommendations) > transfers else []

        # Check if any hits are worth taking OR are constraint-critical
        worthwhile_hits = []
        constraint_critical_hits = []
        if hit_transfers:
            for rec in hit_transfers:
                # Always include constraint-critical transfers
                if rec.is_constraint_critical:
                    constraint_critical_hits.append(rec)
                elif hasattr(rec, "hit_evaluation") and rec.hit_evaluation:
                    if rec.hit_evaluation.get("recommendation") in ["TAKE", "CONSIDER"]:
                        worthwhile_hits.append(rec)

        # If no free transfers and all hits are AVOID (and not constraint-critical), show simple message
        if not free_transfers and hit_transfers and not worthwhile_hits and not constraint_critical_hits:
            console.print("\n[bold green]💰 Transfer Advice:[/bold green]")
            console.print("[green]✅ Save your transfer - no urgent changes needed[/green]")

            # Show why hits aren't worth it
            if hit_transfers and hit_transfers[0].hit_evaluation:
                pkg = hit_transfers[0].hit_evaluation.get("package_evaluation")
                if pkg:
                    console.print(f"[dim]Taking {pkg['total_hits']} hit(s) would cost {pkg['total_cost']} pts for only {pkg['total_gain']:.1f} pts gain[/dim]")

            # Still show top potential transfer for next week
            console.print("\n[bold cyan]💡 Consider for next week:[/bold cyan]")
            top_rec = recommendations[0]
            console.print(f"OUT: {top_rec.player_out['name']} (£{top_rec.player_out['price']:.1f}m)")
            console.print(f"IN:  {top_rec.player_in['name']} (£{top_rec.player_in['price']:.1f}m)")
            console.print(f"[dim]Reason: {top_rec.reason}[/dim]")
        else:
            # Show full transfer recommendations
            console.print("\n[bold green]📈 Transfer Recommendations:[/bold green]")

            # Show transfers that are free, worthwhile hits, OR constraint-critical
            display_recs = free_transfers + worthwhile_hits + constraint_critical_hits

            if not display_recs:
                # All are free transfers
                display_recs = free_transfers

            # CRITICAL: Validate that display_recs don't violate constraints
            validation = analyzer.validate_transfers_maintain_constraints(my_team, display_recs)

            if not validation['valid']:
                # This should rarely happen, but if it does, show ALL transfers with warning
                console.print("\n[bold red]⚠️ WARNING: Partial transfer set violates FPL constraints![/bold red]")
                console.print("[yellow]Showing ALL recommended transfers (including those evaluated as AVOID)[/yellow]")
                for violation in validation['violations']:
                    console.print(f"[red]  • {violation}[/red]")
                console.print()
                display_recs = recommendations  # Show everything

            # SECTION 1: Recommended Execution Order (for budget management)
            console.print("\n[bold cyan]🔄 Recommended Transfers:[/bold cyan]")
            if len(display_recs) == 1:
                console.print("[dim]Single transfer recommended[/dim]")
            else:
                console.print("[dim]Execute transfers in this sequence to maintain budget affordability[/dim]")

            # Track running budget for affordability check
            running_bank = bank

            for i, rec in enumerate(display_recs, 1):
                if i <= transfers:
                    console.print(f"\n[green]Transfer {i} (FREE):[/green]")
                else:
                    console.print(f"\n[yellow]Transfer {i} (-4 pts):[/yellow]")

                console.print(f"OUT: {rec.player_out['name']} (£{rec.player_out['price']:.1f}m)")
                console.print(f"IN:  {rec.player_in['name']} (£{rec.player_in['price']:.1f}m)")
                console.print(f"Net cost: £{rec.net_cost:+.1f}m")
                console.print(f"Score improvement: {rec.score_improvement:+.1f}")
                console.print(f"Reason: {rec.reason}")

                # Check affordability after accounting for sale
                # CRITICAL: We sell FIRST (add to bank), then buy (subtract from bank)
                # So running_bank should increase by player_out price, then decrease by player_in price
                bank_after_sale = running_bank + rec.player_out['price']
                if rec.player_in['price'] > bank_after_sale:
                    # Determine which transfers need to be executed first
                    if i == 1 and len(display_recs) > 1:
                        console.print(
                            f"[yellow]💡 Note: Execute Transfer 2-{len(display_recs)} first to free up budget "
                            f"(need £{rec.player_in['price'] - bank_after_sale:.1f}m more)[/yellow]"
                        )
                    elif i > 1:
                        console.print(
                            f"[yellow]💡 Note: Execute Transfer 1-{i-1} first to free up budget "
                            f"(need £{rec.player_in['price'] - bank_after_sale:.1f}m more)[/yellow]"
                        )

                # Update running bank (net cost is already player_in - player_out)
                running_bank -= rec.net_cost

                if rec.priority == 1:
                    console.print("[red]Priority: URGENT[/red]")
                elif rec.priority == 2:
                    console.print("[yellow]Priority: Recommended[/yellow]")
                else:
                    console.print("[dim]Priority: Optional[/dim]")

                # Show strategic hit evaluation for transfers beyond free
                if i > transfers and hasattr(rec, "hit_evaluation") and rec.hit_evaluation:
                    eval_result = rec.hit_evaluation

                    # SPECIAL HANDLING: Constraint-critical transfers
                    if rec.is_constraint_critical:
                        console.print(
                            f"\n[bold yellow]⚠️ CONSTRAINT-REQUIRED TRANSFER[/bold yellow]"
                        )
                        console.print(
                            f"[yellow]This transfer is required to maintain FPL rules:[/yellow]"
                        )
                        console.print(f"[yellow]  → {rec.constraint_reason}[/yellow]")
                        console.print(
                            f"[dim]Hit evaluation: {eval_result['recommendation']} "
                            f"(but must be taken due to constraint dependency)[/dim]"
                        )
                    else:
                        # Color-code based on recommendation
                        if eval_result["recommendation"] == "AVOID":
                            color = "red"
                            emoji = "🚫"
                        elif eval_result["recommendation"] == "CONSIDER":
                            color = "yellow"
                            emoji = "🤔"
                        else:  # TAKE
                            color = "green"
                            emoji = "✅"

                        console.print(
                            f"\n[{color}]Hit Evaluation: {emoji} {eval_result['recommendation']} (Confidence: {eval_result['confidence']})[/{color}]"
                        )
                        console.print(
                            f"[dim]Expected gain: {eval_result.get('adjusted_gain', eval_result.get('point_gain', 0)):.1f} pts[/dim]"
                        )
                        console.print(f"[dim]{eval_result['strategic_advice']}[/dim]")

                    # Show key modifiers if present
                    if eval_result.get("modifiers"):
                        mods = eval_result["modifiers"]
                        if mods.get("is_fire"):
                            console.print("[red]  • 🔥 Replacing injured/suspended player[/red]")
                        if mods.get("is_captain_candidate"):
                            console.print("[cyan]  • 👑 Captain candidate[/cyan]")
                        if mods.get("is_dgw_player"):
                            console.print("[green]  • 🎯 Double Gameweek player[/green]")
                        if mods.get("has_fixture_swing"):
                            console.print("[green]  • 📈 Favorable fixture swing[/green]")

                    # Show package evaluation if this is the first hit transfer
                    if eval_result.get("package_evaluation"):
                        pkg = eval_result["package_evaluation"]
                        console.print(f"\n[bold cyan]📊 Hit Package Evaluation:[/bold cyan]")
                        console.print(f"[dim]Total hits: {pkg['total_hits']} transfer(s)[/dim]")
                        console.print(f"[dim]Total cost: -{pkg['total_cost']} pts[/dim]")
                        console.print(f"[dim]Total gain: {pkg['total_gain']:.1f} pts over 5 GWs[/dim]")
                        console.print(f"[dim]Net value: {pkg['net_value']:.1f} pts[/dim]")

                        # Package recommendation
                        if pkg['recommendation'] == 'AVOID':
                            console.print(f"\n[red]🚫 {pkg['recommendation']} HITS (Confidence: {pkg['confidence']})[/red]")
                            console.print(f"[red]❌ {pkg['reasoning']}[/red]")
                        elif pkg['recommendation'] == 'CONSIDER':
                            console.print(f"\n[yellow]🤔 {pkg['recommendation']} HITS (Confidence: {pkg['confidence']})[/yellow]")
                            console.print(f"[yellow]⚠️ {pkg['reasoning']}[/yellow]")
                        else:
                            console.print(f"\n[green]✅ {pkg['recommendation']} HITS (Confidence: {pkg['confidence']})[/green]")
                            console.print(f"[green]👍 {pkg['reasoning']}[/green]")

                        # Wait strategy advice
                        if pkg.get('wait_advice'):
                            console.print(f"[yellow]{pkg['wait_advice']}[/yellow]")

            # Only show Priority by Urgency section if we're showing full recommendations
            # (not in the simplified "save your transfer" view)
            if free_transfers or worthwhile_hits:
                pass  # Priority section removed for cleaner output

    else:
        # No recommendations available - could be due to error or legitimately optimal team
        if not recommendations:  # Empty list (not due to exception - that would show earlier)
            console.print("\n[dim]ℹ️  No transfer recommendations available[/dim]")
            console.print("[dim]   Your team may be optimal, or data may be insufficient for analysis[/dim]")

    # Current lineup suggestion (already calculated above for overview)
    if lineup and lineup.get("starting_11"):
        console.print("\n[bold green]⚽ Current Best Lineup:[/bold green]")
        console.print(f"Formation: [yellow]{lineup['formation']}[/yellow]")
        console.print(f"[bold cyan]Expected Points: {lineup.get('total_expected_points', 0):.1f}[/bold cyan]")

        # Starting 11
        console.print("\n[bold]Starting XI:[/bold]")
        current_pos = None

        for player in lineup["starting_11"]:
            pos = player["position"]
            if pos != current_pos:
                current_pos = pos
                pos_display = pos
                console.print(f"\n[cyan]{pos_display}:[/cyan]")

            # Highlight injured/doubtful players
            player_row = team_data[team_data["player_name"] == player["name"]]
            if not player_row.empty:
                p = player_row.iloc[0]
                status = ""
                if p.get("is_available", 1) == 0:
                    status = " [red]⚠️ INJURED[/red]"
                elif p.get("chance_of_playing_next_round", 100) < 75:
                    chance = p.get("chance_of_playing_next_round", 0)
                    status = f" [yellow]({chance}% chance)[/yellow]"

                console.print(f"  • {player['name']} ({player['expected_points']:.1f}){status}")
            else:
                console.print(f"  • {player['name']} ({player['expected_points']:.1f})")

        # Bench
        if lineup.get("bench"):
            console.print("\n[bold]Bench (in priority order):[/bold]")
            for i, player in enumerate(lineup["bench"], 1):
                pos_display = player["position"]
                console.print(f"  {i}. {player['name']} ({pos_display}, {player['expected_points']:.1f})")

    # Post-transfer lineup (if transfers recommended)
    if recommendations and transfers > 0:
        # Include free transfers and recommended hit transfers
        transfers_to_apply = []

        for i, rec in enumerate(recommendations):
            if i < transfers:
                # Free transfer - always include
                transfers_to_apply.append(rec)
            elif hasattr(rec, "hit_evaluation") and rec.hit_evaluation:
                # Hit transfer - include if recommended to TAKE
                if rec.hit_evaluation.get("recommendation") == "TAKE":
                    transfers_to_apply.append(rec)

        post_transfer_lineup = analyzer.get_post_transfer_lineup(team_data, transfers_to_apply)

        if post_transfer_lineup and post_transfer_lineup.get("starting_11"):
            console.print(
                "\n[bold cyan]🔄 Post-Transfer Lineup (after recommended transfers):[/bold cyan]"
            )
            console.print(f"Formation: [yellow]{post_transfer_lineup['formation']}[/yellow]")
            console.print(f"[bold cyan]Starting XI Expected Points: {post_transfer_lineup.get('total_expected_points', 0):.1f}[/bold cyan]")

            # Show changes
            console.print("\n[dim]Applied transfers:[/dim]")
            for i, transfer in enumerate(transfers_to_apply, 1):
                cost_info = " (FREE)" if i <= transfers else " (-4 pts)"
                console.print(
                    f"  {i}. {transfer.player_out['name']} → {transfer.player_in['name']}{cost_info}"
                )

            console.print("\n[bold]New Starting XI:[/bold]")
            current_pos = None

            for player in post_transfer_lineup["starting_11"]:
                pos = player["position"]
                if pos != current_pos:
                    current_pos = pos
                    pos_display = pos
                    console.print(f"\n[cyan]{pos_display}:[/cyan]")

                # Highlight new players
                is_new = any(t.player_in["name"] == player["name"] for t in transfers_to_apply)
                if is_new:
                    console.print(
                        f"  • {player['name']} ({player['expected_points']:.1f}) [green]✨ NEW[/green]"
                    )
                else:
                    console.print(f"  • {player['name']} ({player['expected_points']:.1f})")

            # New bench
            if post_transfer_lineup.get("bench"):
                console.print("\n[bold]New Bench:[/bold]")
                for i, player in enumerate(post_transfer_lineup["bench"], 1):
                    pos_display = player["position"]
                    is_new = any(t.player_in["name"] == player["name"] for t in transfers_to_apply)
                    new_tag = " [green]✨ NEW[/green]" if is_new else ""
                    console.print(
                        f"  {i}. {player['name']} ({pos_display}, {player['expected_points']:.1f}){new_tag}"
                    )

    # Captain recommendation (current team)
    captain_analysis = analysis.get("captain_analysis", {})
    if captain_analysis and captain_analysis.get("top_3_options"):
        console.print("\n[bold cyan]👑 Captain Options:[/bold cyan]")
        for i, opt in enumerate(captain_analysis["top_3_options"], 1):
            expected_pts = opt.get('expected_points', opt['score'] / 2)  # Fallback calculation
            captain_pts = opt['score']  # Selection score = captain expected points (2x base)
            console.print(
                f"{i}. {opt['player']} - Base: {expected_pts:.1f} pts → [bold]As Captain: {captain_pts:.1f} pts[/bold]"
            )

    # Post-transfer captain analysis
    if recommendations and transfers > 0:
        free_transfers = recommendations[:transfers]
        post_captain_analysis = analyzer.get_post_transfer_captain_analysis(
            team_data, free_transfers, my_team.captain
        )

        if post_captain_analysis and post_captain_analysis.get("top_3_options"):
            console.print("\n[bold cyan]🔄 Post-Transfer Captain Options:[/bold cyan]")
            for i, opt in enumerate(post_captain_analysis["top_3_options"], 1):
                # Check if this player is a new transfer
                is_new = any(t.player_in["name"] == opt["player"] for t in free_transfers)
                new_indicator = " [green]✨ NEW[/green]" if is_new else ""
                expected_pts = opt.get('expected_points', opt['score'] / 2)  # Fallback calculation
                captain_pts = opt['score']  # Selection score = captain expected points (2x base)
                console.print(
                    f"{i}. {opt['player']} - Base: {expected_pts:.1f} pts → [bold]As Captain: {captain_pts:.1f} pts[/bold]{new_indicator}"
                )

    # Comprehensive chip advice
    # Use post-transfer team data if transfers are recommended
    chip_advisor = ChipAdvisor(data)

    # Determine which team data to use for chip evaluation
    team_data_for_chips = team_data
    analysis_for_chips = analysis

    if recommendations and transfers > 0:
        # Get the post-transfer team data
        transfers_to_apply = []
        for i, rec in enumerate(recommendations):
            if i < transfers:
                transfers_to_apply.append(rec)
            elif hasattr(rec, "hit_evaluation") and rec.hit_evaluation:
                if rec.hit_evaluation.get("recommendation") == "TAKE":
                    transfers_to_apply.append(rec)

        if transfers_to_apply:
            # Get post-transfer team data
            post_transfer_team = analyzer.get_post_transfer_team_data(team_data, transfers_to_apply)
            if post_transfer_team is not None and not post_transfer_team.empty:
                team_data_for_chips = post_transfer_team
                # Update the analysis with post-transfer captain analysis
                analysis_for_chips = analysis.copy()
                post_captain = analyzer.get_post_transfer_captain_analysis(
                    team_data, transfers_to_apply, my_team.captain
                )
                if post_captain:
                    analysis_for_chips["captain_analysis"] = post_captain

    all_chip_advice = chip_advisor.get_all_chip_advice(my_team, analysis_for_chips, team_data_for_chips)

    chips_to_use = []
    chips_to_consider = []

    for chip_name, advice in all_chip_advice.items():
        # Skip non-chip entries like 'strategic_summary'
        if chip_name == "strategic_summary" or not isinstance(advice, dict):
            continue
        if advice.get("use") is True:
            chips_to_use.append((chip_name, advice))
        elif advice.get("use") == "consider":
            chips_to_consider.append((chip_name, advice))

    # ALWAYS show chip recommendations section
    console.print("\n[bold magenta]🎯 Power-up/Chip Recommendations:[/bold magenta]")

    # Show available chips
    available_chips = []
    if my_team.wildcard_available:
        available_chips.append("Wildcard")
    if my_team.free_hit_available:
        available_chips.append("Free Hit")
    if my_team.bench_boost_available:
        available_chips.append("Bench Boost")
    if my_team.triple_captain_available:
        available_chips.append("Triple Captain")

    if available_chips:
        console.print(f"[dim]Available: {', '.join(available_chips)}[/dim]")
    else:
        console.print("[dim]No chips available[/dim]")

    if chips_to_use or chips_to_consider:

        # Urgent chip recommendations
        if chips_to_use:
            for chip_name, advice in chips_to_use:
                chip_emoji = {
                    "wildcard": "🃏",
                    "free_hit": "💨",
                    "bench_boost": "📈",
                    "triple_captain": "👑",
                }.get(chip_name, "🎯")

                chip_display = chip_name.replace("_", " ").title()
                console.print(
                    f"\n[bold red]{chip_emoji} USE {chip_display.upper()} THIS WEEK[/bold red]"
                )

                # Special display for triple captain - show the player
                if chip_name == "triple_captain" and advice.get("player"):
                    console.print(f"  [bold cyan]→ Captain: {advice['player']}[/bold cyan]")
                    if advice.get("expected_points"):
                        console.print(
                            f"  [cyan]→ Expected points: {advice['expected_points']:.1f}[/cyan]"
                        )

                # Special display for bench boost - show expected bench points
                elif chip_name == "bench_boost" and advice.get("expected_bench_points"):
                    console.print(
                        f"  [cyan]→ Expected bench points: {advice['expected_bench_points']:.1f}[/cyan]"
                    )

                # Display reasons
                for reason in advice.get("reasons", []):
                    console.print(f"  • {reason}")

                # Display strategic advice if available
                if advice.get("strategic_advice"):
                    console.print(f"  [bold yellow]{advice['strategic_advice']}[/bold yellow]")

        # Consider using chips
        if chips_to_consider:
            for chip_name, advice in chips_to_consider:
                chip_emoji = {
                    "wildcard": "🃏",
                    "free_hit": "💨",
                    "bench_boost": "📈",
                    "triple_captain": "👑",
                }.get(chip_name, "🎯")

                chip_display = chip_name.replace("_", " ").title()
                console.print(f"\n[yellow]{chip_emoji} Consider {chip_display}[/yellow]")

                # Special display for triple captain - show the player
                if chip_name == "triple_captain" and advice.get("player"):
                    console.print(f"  [cyan]→ Captain: {advice['player']}[/cyan]")
                    if advice.get("expected_points"):
                        console.print(
                            f"  [dim]→ Expected points: {advice['expected_points']:.1f}[/dim]"
                        )

                # Special display for bench boost - show expected bench points
                elif chip_name == "bench_boost" and advice.get("expected_bench_points"):
                    console.print(
                        f"  [dim]→ Expected bench points: {advice['expected_bench_points']:.1f}[/dim]"
                    )

                # Display reasons
                for reason in advice.get("reasons", []):
                    console.print(f"  • {reason}")

                # Display strategic advice if available
                if advice.get("strategic_advice"):
                    console.print(f"  [bold yellow]{advice['strategic_advice']}[/bold yellow]")
    else:
        # Check for strategic summary
        strategic_summary = all_chip_advice.get("strategic_summary")
        if strategic_summary:
            console.print(f"\n[bold cyan]{strategic_summary}[/bold cyan]")
        else:
            # No chips to use or consider - give hold recommendation
            console.print("\n[green]✅ Recommendation: HOLD all chips for now[/green]")

        console.print("\n[dim]💡 Strategic chip timing tips:[/dim]")
        console.print(
            "  • [bold]Triple Captain[/bold]: SAVE for Double Gameweek with premium captain"
        )
        console.print("  • [bold]Bench Boost[/bold]: SAVE for Double Gameweek after Wildcard")
        console.print("  • [bold]Free Hit[/bold]: SAVE for Blank Gameweek (<8 players)")
        console.print("  • [bold]Wildcard[/bold]: Use when 4+ issues or to prepare for DGW/BGW")

    merger.close()


@cli.command()
def status():
    """Check system status and API limits"""
    console.print(Panel.fit("[bold cyan]System Status[/bold cyan]"))

    # Check database
    merger = DataMerger()
    data = merger.load_from_database()

    table = Table(title="Status Report")
    table.add_column("Component", style="cyan")
    table.add_column("Status", style="green")
    table.add_column("Details", style="yellow")

    # Database status
    if not data.empty:
        latest_gw = data["gameweek"].max()
        player_count = data["player_id"].nunique()
        table.add_row(
            "Database", "✓ Connected", f"{len(data)} records, {player_count} players, GW{latest_gw}"
        )
    else:
        table.add_row("Database", "✗ Empty", "Run 'fetch-data' to populate")

    # Check .env file
    env_path = Path(".env")
    if env_path.exists():
        table.add_row(".env file", "✓ Found", "API keys configured")
    else:
        table.add_row(".env file", "✗ Missing", "Copy .env.example to .env")

    # Check cache directory
    cache_path = Path("cache")
    if cache_path.exists():
        cache_files = list(cache_path.rglob("*.json"))
        table.add_row("Cache", "✓ Active", f"{len(cache_files)} cached files")
    else:
        table.add_row("Cache", "✗ Missing", "Will be created on first run")

    console.print(table)

    # Show quick tips
    tips = Panel.fit(
        "[bold]Quick Start:[/bold]\n\n"
        "1. Run [cyan]uv run fpl.py fetch-data[/cyan] to get latest data\n"
        "2. Run [cyan]uv run fpl.py recommend[/cyan] for player suggestions\n"
        "3. Run [cyan]uv run fpl.py build-team[/cyan] to build optimal team\n"
        "4. Run [cyan]uv run fpl.py backtest[/cyan] to test on historical data",
        title="Getting Started",
    )
    console.print(tips)

    merger.close()


@cli.command()
@click.option("--load-ids", "-l", help="Load existing team from comma-separated player IDs")
@click.option("--budget", "-b", type=float, default=100.0, help="Team budget (default: 100.0)")
def build_team(load_ids, budget):
    """Interactive team builder with user-friendly interface

    Build your FPL team using an intuitive selection interface:
    • Visual team formation display
    • Search and filter players
    • Track budget in real-time
    • Validate team requirements

    Examples:
        # Build new team from scratch
        python fpl.py build-team

        # Edit existing team
        python fpl.py build-team -l '1,15,234,567,890...'

        # Build with custom budget
        python fpl.py build-team -b 98.5
    """
    from src.team_builder import TeamBuilder, load_existing_team

    console.print(
        Panel.fit(
            "[bold cyan]⚽ Interactive Team Builder[/bold cyan]\n"
            "[dim]Build your FPL team with an intuitive interface[/dim]",
            border_style="cyan",
        )
    )

    # Initialize database
    merger = DataMerger("data/fpl_data.db")

    # Load player data
    data = merger.load_from_database()
    if data.empty:
        console.print("[red]No data available. Please run 'fetch-data' first.[/red]")
        merger.close()
        return

    # Initialize team builder
    builder = TeamBuilder(data)
    builder.team.budget = budget

    # Load existing team if provided
    if load_ids:
        try:
            team_ids = [int(pid.strip()) for pid in load_ids.split(",")]
            builder.team = load_existing_team(data, team_ids)
            console.print(f"[green]Loaded {len(team_ids)} players from existing team[/green]")
        except ValueError:
            console.print("[red]Invalid player IDs format[/red]")
            merger.close()
            return

    # Build team interactively
    team = builder.build_team_interactive()

    if team:
        # Display final team
        console.print("\n" + "=" * 80)
        console.print("[bold green]✓ Team Built Successfully![/bold green]")
        console.print("=" * 80)

        # Show player IDs for use with other commands
        player_ids_str = ",".join(str(pid) for pid in team.player_ids)
        console.print(f"\n[bold]Player IDs:[/bold] {player_ids_str}")
        console.print(f"[bold]Captain:[/bold] Player ID {team.captain}")
        console.print(f"[bold]Vice-Captain:[/bold] Player ID {team.vice_captain}")

        # Offer to analyze team
        console.print("\n[bold]Next steps:[/bold]")
        console.print(
            f"• Analyze this team: [cyan]python fpl.py my-team -p '{player_ids_str}'[/cyan]"
        )
        console.print(
            f"• Get transfer recommendations: [cyan]python fpl.py recommend -p '{player_ids_str}'[/cyan]"
        )

        # Save team to file for easy reuse
        if Confirm.ask("\nSave team to file for easy access?"):
            team_data = {
                "player_ids": team.player_ids,
                "captain": team.captain,
                "vice_captain": team.vice_captain,
                "formation": {
                    "GK": [p["player_id"] for p in team.goalkeepers],
                    "DEF": [p["player_id"] for p in team.defenders],
                    "MID": [p["player_id"] for p in team.midfielders],
                    "FWD": [p["player_id"] for p in team.forwards],
                },
                "budget": team.budget,
                "cost": team.total_cost,
                "saved_at": datetime.now().isoformat(),
            }

            import json
            from pathlib import Path

            # Create teams directory if it doesn't exist
            teams_dir = Path("teams")
            teams_dir.mkdir(exist_ok=True)

            # Save team
            team_name = Prompt.ask("Team name", default="my_team")
            filename = teams_dir / f"{team_name}.json"

            with open(filename, "w") as f:
                json.dump(team_data, f, indent=2)

            console.print(f"[green]✓ Team saved to {filename}[/green]")
            console.print(f"Load it later with: [cyan]python fpl.py load-team {team_name}[/cyan]")
    else:
        console.print("[yellow]Team building cancelled[/yellow]")

    merger.close()


@cli.command()
@click.argument("team_name")
def load_team(team_name):
    """Load a saved team and display options

    Args:
        team_name: Name of saved team file (without .json extension)

    Example:
        python fpl.py load-team my_team
    """
    from pathlib import Path

    teams_dir = Path("teams")
    filename = teams_dir / f"{team_name}.json"

    if not filename.exists():
        console.print(f"[red]Team file not found: {filename}[/red]")

        # Show available teams
        if teams_dir.exists():
            team_files = list(teams_dir.glob("*.json"))
            if team_files:
                console.print("\n[bold]Available teams:[/bold]")
                for tf in team_files:
                    console.print(f"  • {tf.stem}")
        return

    # Load team data
    with open(filename) as f:
        team_data = json.load(f)

    player_ids_str = ",".join(str(pid) for pid in team_data["player_ids"])

    console.print(
        Panel.fit(f"[bold green]Loaded Team: {team_name}[/bold green]", border_style="green")
    )
    console.print(f"\n[bold]Player IDs:[/bold] {player_ids_str}")
    console.print(f"[bold]Captain:[/bold] Player ID {team_data.get('captain', 'Not set')}")
    console.print(
        f"[bold]Vice-Captain:[/bold] Player ID {team_data.get('vice_captain', 'Not set')}"
    )

    # Show formation
    if "formation" in team_data:
        console.print("\n[bold]Formation:[/bold]")

        # Require standard position keys only
        formation = team_data["formation"]

        # Standard position keys required
        if not all(key in formation for key in ["GK", "DEF", "MID", "FWD"]):
            raise ValueError("Formation must contain standard keys: GK, DEF, MID, FWD")

        gk_players = formation["GK"]
        def_players = formation["DEF"]
        mid_players = formation["MID"]
        fwd_players = formation["FWD"]

        console.print(f"  GK: {len(gk_players)} players")
        console.print(f"  DEF: {len(def_players)} players")
        console.print(f"  MID: {len(mid_players)} players")
        console.print(f"  FWD: {len(fwd_players)} players")

    console.print("\n[bold]Commands to use with this team:[/bold]")
    console.print(f"• Edit team: [cyan]python fpl.py build-team -l '{player_ids_str}'[/cyan]")
    console.print(f"• Analyze team: [cyan]python fpl.py my-team -p '{player_ids_str}'[/cyan]")
    console.print(
        f"• Get recommendations: [cyan]python fpl.py recommend -p '{player_ids_str}'[/cyan]"
    )
    console.print(f"• Get optimal lineup: [cyan]python fpl.py lineup {team_name}[/cyan]")


@cli.command()
@click.argument("team_name")
@click.option("--gameweek", "-gw", type=int, help="Gameweek number (defaults to current)")
@click.option(
    "--scorer",
    "-s",
    type=click.Choice(["xgboost", "lstm", "hybrid", "rule-based"]),
    default="xgboost",
    help="Scorer type to use for player evaluation"
)
def lineup(team_name, gameweek, scorer):
    """Get optimal lineup for a saved team

    Args:
        team_name: Name of saved team file (without .json extension)

    Examples:
        uv run fpl.py lineup my_team
        uv run fpl.py lineup my_team --gameweek 15
        uv run fpl.py lineup my_team --scorer lstm
    """
    from pathlib import Path
    import asyncio
    from src.data.fpl_api import FPLAPICollector
    from src.my_team import TeamAnalyzer

    console.print(Panel.fit("[bold cyan]Optimal Lineup Generator[/bold cyan]"))

    # 1. Load team from JSON file
    teams_dir = Path("teams")
    filename = teams_dir / f"{team_name}.json"

    if not filename.exists():
        console.print(f"[red]Team file not found: {filename}[/red]")

        # Show available teams
        if teams_dir.exists():
            team_files = list(teams_dir.glob("*.json"))
            if team_files:
                console.print("\n[bold]Available teams:[/bold]")
                for tf in team_files:
                    console.print(f"  • {tf.stem}")
        return

    # Load team data
    with open(filename) as f:
        team_data = json.load(f)

    player_ids = team_data["player_ids"]
    captain_id = team_data.get("captain")

    console.print(f"[green]✓[/green] Loaded team: [bold]{team_name}[/bold] ({len(player_ids)} players)")

    # 2. Get current gameweek if not specified
    if not gameweek:
        async def get_current_gw():
            async with FPLAPICollector() as collector:
                bootstrap = await collector.get_bootstrap_data()
                for event in bootstrap["events"]:
                    if event["is_current"]:
                        return event["id"]
                # If no current gameweek, find the latest finished one
                for event in reversed(bootstrap["events"]):
                    if event["finished"]:
                        return event["id"]
                return 1  # Default to 1 if can't determine

        gameweek = asyncio.run(get_current_gw())

    console.print(f"[dim]Generating lineup for Gameweek {gameweek}...[/dim]")

    # 3. Load player data from database
    merger = DataMerger("data/fpl_data.db")

    try:
        data = merger.load_from_database(gameweek=gameweek)
    except Exception as e:
        console.print(f"[red]Error loading data: {e}[/red]")
        console.print("\n[yellow]Run 'uv run fpl.py fetch-data' to populate the database[/yellow]")
        return

    if data.empty:
        console.print(f"[red]No data available for gameweek {gameweek}[/red]")
        console.print("[yellow]Run 'uv run fpl.py fetch-data' to populate the database[/yellow]")
        return

    # 4. Initialize scorer
    console.print(f"[dim]Using {scorer} scorer...[/dim]")

    weights = _load_scoring_weights()

    if scorer == "xgboost":
        model_path = Path("models/xgboost")
        if not model_path.exists():
            console.print("[red]XGBoost models not found. Run 'train-xgboost' first.[/red]")
            return
        scorer_obj = XGBoostScorer(weights, model_path=str(model_path))
    elif scorer == "lstm":
        model_path = Path("models/lstm")
        scorer_obj = LSTMScorer(weights, lstm_model_path=str(model_path) if model_path.exists() else None)
    elif scorer == "hybrid":
        model_path = Path("models/lstm")
        scorer_obj = HybridScorer(weights, lstm_model_path=str(model_path) if model_path.exists() else None)
    else:  # rule-based
        scorer_obj = RuleBasedScorer(weights)

    # 5. Score all players
    with console.status("[bold green]Scoring players..."):
        data = scorer_obj.score_all_players(data)

    # 6. Filter to team players only
    team_player_data = data[data["player_id"].isin(player_ids)].copy()

    if len(team_player_data) < 15:
        console.print(
            f"[yellow]Warning: Only found {len(team_player_data)}/15 players in database[/yellow]"
        )

    # 7. Get lineup suggestion
    analyzer = TeamAnalyzer(scorer_obj, data)
    lineup_result = analyzer.get_lineup_suggestion(team_player_data)

    if lineup_result.get("status") == "insufficient_players":
        console.print("[red]Error: Not enough players to form a valid lineup[/red]")
        return

    # 8. Display results
    console.print("\n" + "="*60)
    console.print(f"[bold green]OPTIMAL LINEUP - Gameweek {gameweek}[/bold green]")
    console.print(f"[bold]Formation:[/bold] {lineup_result['formation']}")
    console.print(f"[bold]Total Expected Points:[/bold] {lineup_result['total_expected_points']:.1f}")
    console.print("="*60)

    # Display starting 11 by position
    starting_11 = lineup_result["starting_11"]

    # Group by position
    positions = {"GK": [], "DEF": [], "MID": [], "FWD": []}
    for player in starting_11:
        pos = player["position"]
        if pos in positions:
            positions[pos].append(player)

    console.print("\n[bold cyan]STARTING XI:[/bold cyan]")
    for pos in ["GK", "DEF", "MID", "FWD"]:
        if positions[pos]:
            console.print(f"\n[bold]{pos}:[/bold]")
            for player in positions[pos]:
                console.print(
                    f"  • {player['name']:<25} "
                    f"(xP: {player['expected_points']:>4.1f}, Score: {player['score']:>4.1f})"
                )

    # Display bench
    bench = lineup_result["bench"]
    if bench:
        console.print("\n[bold yellow]BENCH (Auto-sub priority):[/bold yellow]")
        for i, player in enumerate(bench, 1):
            console.print(
                f"  {i}. {player['name']:<25} [{player['position']}] "
                f"(xP: {player['expected_points']:>4.1f}, Score: {player['score']:>4.1f})"
            )

    # Captain recommendation
    console.print("\n[bold magenta]CAPTAIN RECOMMENDATION:[/bold magenta]")

    # Use first non-GK player as default captain if not set
    if not captain_id:
        non_gk_players = team_player_data[team_player_data["position"] != "GK"]
        if not non_gk_players.empty:
            # Use player with highest model_score as default
            best_idx = non_gk_players["model_score"].idxmax()
            captain_id = non_gk_players.loc[best_idx, "player_id"]

    if captain_id:
        captain_analysis = analyzer._analyze_captain(team_player_data, captain_id)

        if captain_analysis.get("status") not in ["insufficient_data", "incomplete_team"]:
            current_cap = captain_analysis.get("current_captain", "Unknown")
            recommended_cap = captain_analysis.get("recommended_captain", {})

            if captain_analysis.get("is_optimal"):
                console.print(f"  [green]✓[/green] Recommended captain: [bold]{current_cap}[/bold]")
            else:
                console.print(f"  [yellow]![/yellow] Current: {current_cap}")
                console.print(
                    f"  [green]→[/green] Recommended: [bold]{recommended_cap.get('player', 'Unknown')}[/bold] "
                    f"(Score: {recommended_cap.get('score', 0):.1f})"
                )

            # Show top 3 options
            top_3 = captain_analysis.get("top_3_options", [])
            if top_3:
                console.print("\n  [dim]Top 3 Captain Options:[/dim]")
                for i, option in enumerate(top_3, 1):
                    console.print(
                        f"    {i}. {option['player']:<20} "
                        f"(xP: {option['expected_points']:>4.1f}, Score: {option['score']:>4.1f})"
                    )
        else:
            console.print(f"  [yellow]Unable to analyze captain: {captain_analysis.get('error', 'Unknown error')}[/yellow]")
    else:
        console.print("  [yellow]No players available for captain selection[/yellow]")

    console.print("\n" + "="*60)


@cli.command(name="train-lstm")
@click.option("--data-path", default="data/FPL Player Stats(2016-2024).csv", help="Path to historical data")
@click.option("--model-dir", default="models/lstm", help="Directory to save models")
@click.option("--position-specific/--single", default=True, help="Train position-specific models")
@click.option("--sequence-length", type=int, default=5, help="Sequence length for LSTM")
def train_lstm(data_path, model_dir, position_specific, sequence_length):
    """Train LSTM models on historical data"""
    console.print(Panel.fit("[bold cyan]LSTM Training[/bold cyan]"))

    # Check if data file exists
    if not Path(data_path).exists():
        console.print(f"[red]Data file not found: {data_path}[/red]")
        console.print("Please ensure the historical data CSV is available.")
        return

    with console.status("[bold green]Training LSTM models..."):
        trainer = LSTMTrainer(
            data_path=data_path,
            model_dir=model_dir,
            sequence_length=sequence_length
        )

        results = trainer.run_training(
            train_position_specific=position_specific
        )

    # Display results
    if position_specific:
        console.print("\n[bold green]✓ Position-Specific Models Trained:[/bold green]")
        for position, result in results.items():
            if 'test_metrics' in result:
                console.print(f"\n[cyan]{position}:[/cyan]")
                console.print(f"  MAE: {result['test_metrics'].get('overall_mae', 0):.4f}")
                console.print(f"  RMSE: {result['test_metrics'].get('overall_rmse', 0):.4f}")
    else:
        console.print("\n[bold green]✓ Single Model Trained[/bold green]")
        if 'test_metrics' in results:
            console.print(f"  MAE: {results['test_metrics'].get('overall_mae', 0):.4f}")
            console.print(f"  RMSE: {results['test_metrics'].get('overall_rmse', 0):.4f}")

    console.print(f"\n[green]Models saved to {model_dir}[/green]")
    console.print("\nYou can now use LSTM scoring with:")
    console.print("  [cyan]python -m src.main recommend --scorer lstm[/cyan]")
    console.print("  [cyan]python -m src.main recommend --scorer hybrid[/cyan]")


@cli.command(name="train-xgboost")
@click.option("--data-path", default="data/FPL Player Stats(2016-2024).csv", help="Path to historical data")
@click.option("--model-dir", default="models/xgboost", help="Directory to save models")
@click.option("--positions", "-p", multiple=True, default=["GK", "DEF", "MID", "FWD"], help="Positions to train (can specify multiple)")
def train_xgboost(data_path, model_dir, positions):
    """Train XGBoost models on historical data using binary classification"""
    console.print(Panel.fit("[bold cyan]XGBoost Training[/bold cyan]"))

    # Check if data file exists
    if not Path(data_path).exists():
        console.print(f"[red]Data file not found: {data_path}[/red]")
        console.print("Please ensure the historical data CSV is available.")
        return

    console.print("[yellow]Training XGBoost with binary classification to fix sparse data issues[/yellow]")
    console.print(f"Positions to train: {', '.join(positions)}")

    with console.status("[bold green]Training XGBoost models..."):
        from src.models.train_xgboost import XGBoostTrainer

        trainer = XGBoostTrainer(
            data_path=data_path,
            model_dir=model_dir
        )

        results, test_results = trainer.run(positions=list(positions))

    # Display results
    console.print(f"\n[green]✓ Models trained successfully![/green]")
    console.print(f"[green]Models saved to {model_dir}[/green]")

    # Show test results
    if test_results:
        console.print("\n[bold]Test Set Performance:[/bold]")
        for model_key, metrics in test_results.items():
            position, target = model_key.rsplit('_', 1)
            console.print(f"\n{position} - {target}:")
            console.print(f"  F1 Score: {metrics['f1_score']:.3f}")
            console.print(f"  Precision: {metrics['precision']:.3f}")
            console.print(f"  Recall: {metrics['recall']:.3f}")

    console.print("\nYou can now use XGBoost scoring with:")
    console.print("  [cyan]python -m src.main recommend --scorer xgboost[/cyan]")
    console.print("  [cyan]python -m src.main my-team --scorer xgboost[/cyan]")


# =============================================================================
# V2 Monte Carlo Commands
# =============================================================================

@cli.command(name="v2-fetch")
def v2_fetch():
    """[V2] Fetch latest FPL data and train Dixon-Coles model"""
    if not V2_AVAILABLE:
        console.print("[red]V2 system not available. Check imports.[/red]")
        return

    console.print(Panel.fit("[bold cyan]FPL Tips v2 - Data Fetch[/bold cyan]"))

    with console.status("[bold green]Fetching data and training models..."):
        orchestrator = FPLOrchestrator(n_simulations=1000)
        orchestrator.initialize(force_refresh=True)

    console.print("[green]✓[/green] Data fetched and models initialized")
    console.print(f"[dim]Players loaded: {len(orchestrator.data_loader.players)}[/dim]")
    console.print(f"[dim]Teams loaded: {len(orchestrator.data_loader.teams)}[/dim]")


@cli.command(name="v2-quick")
@click.option("--simulations", "-s", type=int, default=10000, help="Number of simulations")
def v2_quick(simulations):
    """[V2] Quick analysis with Monte Carlo simulation (top picks only)"""
    if not V2_AVAILABLE:
        console.print("[red]V2 system not available. Check imports.[/red]")
        return

    console.print(Panel.fit("[bold cyan]FPL Tips v2 - Quick Analysis[/bold cyan]"))
    console.print(f"[dim]Running {simulations:,} Monte Carlo simulations...[/dim]")

    orchestrator = FPLOrchestrator(n_simulations=simulations)
    orchestrator.initialize()

    try:
        analysis = orchestrator.analyze_gameweek()
        orchestrator.print_summary(analysis)
    except ValueError as e:
        if "No fixtures" in str(e):
            console.print("[yellow]No fixtures found for current gameweek[/yellow]")
        else:
            raise


@cli.command(name="v2-analyze")
@click.argument("team_id", type=int)
@click.option("--simulations", "-s", type=int, default=20000, help="Number of simulations")
@click.option("--num-transfers", "-n", type=int, default=5, help="Number of transfers to recommend")
def v2_analyze(team_id, simulations, num_transfers):
    """[V2] Weekly all-in-one: transfers → lineup → captain recommendation"""
    if not V2_AVAILABLE:
        console.print("[red]V2 system not available. Check imports.[/red]")
        return

    import requests
    import numpy as np

    console.print(Panel.fit("[bold cyan]FPL Tips v2 - Weekly Analysis[/bold cyan]"))
    console.print(f"[dim]Team ID: {team_id}[/dim]")

    # Get current gameweek
    bootstrap = requests.get("https://fantasy.premierleague.com/api/bootstrap-static/").json()
    current_gw = next((e["id"] for e in bootstrap["events"] if e["is_current"]), 1)

    # Get team picks
    picks_url = f"https://fantasy.premierleague.com/api/entry/{team_id}/event/{current_gw}/picks/"
    picks_response = requests.get(picks_url)
    if picks_response.status_code != 200:
        console.print(f"[red]Could not fetch team {team_id}. Check if the team exists and is public.[/red]")
        return

    picks = picks_response.json()
    squad = [p["element"] for p in picks["picks"]]

    # Get team info
    entry_url = f"https://fantasy.premierleague.com/api/entry/{team_id}/"
    entry = requests.get(entry_url).json()
    console.print(f"[green]✓[/green] Team: {entry.get('name', 'Unknown')}")
    console.print(f"[dim]Running {simulations:,} Monte Carlo simulations...[/dim]")

    # Run analysis
    orchestrator = FPLOrchestrator(n_simulations=simulations)
    orchestrator.initialize()

    try:
        analysis = orchestrator.analyze_gameweek()
    except ValueError as e:
        if "No fixtures" in str(e):
            console.print("[yellow]No fixtures found for current gameweek[/yellow]")
            return
        raise

    players = orchestrator.data_loader.players

    # =================================================================
    # SECTION 1: TRANSFERS TO MAKE
    # =================================================================
    console.print(f"\n[bold]{'='*60}[/bold]")
    console.print(f"[bold cyan]TRANSFERS TO MAKE - GW{analysis.gameweek}[/bold cyan]")
    console.print(f"[bold]{'='*60}[/bold]")

    # Get squad data with xPts
    squad_data = []
    for pid in squad:
        if pid in analysis.simulations and pid in players:
            sim = analysis.simulations[pid]
            player = players[pid]
            squad_data.append({
                "id": pid,
                "name": player.web_name,
                "pos": player.position,
                "price": player.price,
                "xPts": sim.expected_points
            })

    # Sort by xPts (worst first)
    squad_data.sort(key=lambda x: x["xPts"])

    # Build transfer recommendations
    transfers = []
    already_recommended = set()
    post_transfer_squad = list(squad)  # Copy of squad to modify

    # Track team counts for 3-player-per-team rule
    team_counts = {}
    for pid in squad:
        if pid in players:
            team = players[pid].team
            team_counts[team] = team_counts.get(team, 0) + 1

    table = Table(title=f"Recommended Transfers ({num_transfers})")
    table.add_column("", style="dim", width=3)
    table.add_column("Out", style="red")
    table.add_column("Pos")
    table.add_column("xPts", justify="right")
    table.add_column("→", style="dim")
    table.add_column("In", style="green")
    table.add_column("xPts", justify="right", style="green")
    table.add_column("Price", justify="right")

    total_gain = 0
    for i, weak in enumerate(squad_data[:num_transfers], 1):
        # Get the team of the player being transferred out
        out_team = players[weak["id"]].team if weak["id"] in players else None

        # Find best replacement that:
        # 1. Same position
        # 2. Not already in squad
        # 3. Not already recommended
        # 4. Doesn't violate 3-player-per-team rule
        targets = analysis.top_picks[
            (analysis.top_picks["position"] == weak["pos"]) &
            (~analysis.top_picks["player_id"].isin(squad)) &
            (~analysis.top_picks["player_id"].isin(already_recommended))
        ]

        # Filter for team constraint
        valid_target = None
        for _, target in targets.iterrows():
            target_pid = target["player_id"]
            if target_pid in players:
                target_team = players[target_pid].team
                # Check if adding this player would exceed 3 from their team
                # Account for the player being removed
                current_count = team_counts.get(target_team, 0)
                if target_team == out_team:
                    # Same team swap - no net change
                    valid_target = target
                    break
                elif current_count < 3:
                    # Can add this player
                    valid_target = target
                    break
                # else: skip this player, would exceed 3 from team

        if valid_target is not None:
            best = valid_target
            gain = best["xPts"] - weak["xPts"]
            total_gain += gain
            already_recommended.add(best["player_id"])

            # Update team counts
            if out_team:
                team_counts[out_team] = team_counts.get(out_team, 1) - 1
            target_team = players[best["player_id"]].team if best["player_id"] in players else None
            if target_team:
                team_counts[target_team] = team_counts.get(target_team, 0) + 1

            # Update post-transfer squad
            post_transfer_squad.remove(weak["id"])
            post_transfer_squad.append(best["player_id"])

            transfers.append({
                "out_id": weak["id"],
                "out_name": weak["name"],
                "in_id": best["player_id"],
                "in_name": best["name"],
                "in_xPts": best["xPts"],
                "pos": weak["pos"]
            })

            table.add_row(
                str(i),
                weak["name"],
                weak["pos"],
                f"{weak['xPts']:.1f}",
                "→",
                best["name"],
                f"{best['xPts']:.1f}",
                f"£{best['price']:.1f}m"
            )

    console.print(table)
    console.print(f"[bold cyan]Total xPts gain: +{total_gain:.1f}[/bold cyan]")

    # =================================================================
    # SECTION 2: POST-TRANSFER LINEUP
    # =================================================================
    console.print(f"\n[bold]{'='*60}[/bold]")
    console.print(f"[bold cyan]YOUR LINEUP (after transfers)[/bold cyan]")
    console.print(f"[bold]{'='*60}[/bold]")

    # Build lineup data for post-transfer squad
    lineup_data = []
    for pid in post_transfer_squad:
        if pid in analysis.simulations and pid in players:
            sim = analysis.simulations[pid]
            player = players[pid]
            lineup_data.append({
                "id": pid,
                "name": player.web_name,
                "pos": player.position,
                "xPts": sim.expected_points
            })

    # Sort by position for selection
    by_pos = {"GK": [], "DEF": [], "MID": [], "FWD": []}
    for p in lineup_data:
        by_pos[p["pos"]].append(p)

    # Sort each position by xPts descending
    for pos in by_pos:
        by_pos[pos].sort(key=lambda x: x["xPts"], reverse=True)

    # Pick best lineup using valid formation
    formations = [
        (3, 4, 3), (3, 5, 2), (4, 4, 2), (4, 3, 3), (4, 5, 1), (5, 4, 1), (5, 3, 2)
    ]

    best_lineup = None
    best_formation = None
    best_total = 0

    for n_def, n_mid, n_fwd in formations:
        if len(by_pos["DEF"]) >= n_def and len(by_pos["MID"]) >= n_mid and len(by_pos["FWD"]) >= n_fwd:
            lineup = (
                by_pos["GK"][:1] +
                by_pos["DEF"][:n_def] +
                by_pos["MID"][:n_mid] +
                by_pos["FWD"][:n_fwd]
            )
            total = sum(p["xPts"] for p in lineup)
            if total > best_total:
                best_total = total
                best_lineup = lineup
                best_formation = f"{n_def}-{n_mid}-{n_fwd}"

    if best_lineup:
        console.print(f"\n[bold]Formation: {best_formation}[/bold]")
        console.print(f"[bold green]Starting XI Total: {best_total:.1f} xPts[/bold green]")

        starting_ids = {p["id"] for p in best_lineup}

        console.print("\n[bold]Starting XI:[/bold]")
        for pos in ["GK", "DEF", "MID", "FWD"]:
            pos_players = [p for p in best_lineup if p["pos"] == pos]
            if pos_players:
                names = ", ".join([p["name"] for p in pos_players])
                console.print(f"  [cyan]{pos}:[/cyan] {names}")

        # Bench
        bench = [p for p in lineup_data if p["id"] not in starting_ids]
        bench.sort(key=lambda x: x["xPts"], reverse=True)

        console.print("\n[bold]Bench:[/bold]")
        bench_names = ", ".join([f"{p['name']} ({p['pos']})" for p in bench])
        console.print(f"  {bench_names}")

    # =================================================================
    # SECTION 3: CAPTAIN RECOMMENDATION
    # =================================================================
    console.print(f"\n[bold]{'='*60}[/bold]")
    console.print(f"[bold cyan]CAPTAIN[/bold cyan]")
    console.print(f"[bold]{'='*60}[/bold]")

    # Get top captain candidates from post-transfer squad (starting XI only)
    if best_lineup:
        cap_candidates = sorted(best_lineup, key=lambda x: x["xPts"], reverse=True)[:3]
    else:
        cap_candidates = sorted(lineup_data, key=lambda x: x["xPts"], reverse=True)[:3]

    # Check if captain choice is close (within 0.5 xPts)
    captain_is_close = False
    if len(cap_candidates) >= 2:
        diff = cap_candidates[0]["xPts"] - cap_candidates[1]["xPts"]
        captain_is_close = diff < 0.5

    if captain_is_close:
        console.print(f"\n[yellow]⚠ Captain choice is close! Running deep analysis (50k sims)...[/yellow]")

        # Run deep analysis
        deep_orchestrator = FPLOrchestrator(n_simulations=50000)
        deep_orchestrator.initialize()
        deep_analysis = deep_orchestrator.analyze_gameweek()

        # Get top 2 candidates
        top2_ids = [c["id"] for c in cap_candidates[:2]]

        console.print(f"\n[bold]Deep Captain Analysis (50,000 simulations):[/bold]")

        # Count wins
        n_sims = 50000
        distributions = {}
        for pid in top2_ids:
            if pid in deep_analysis.simulations:
                distributions[pid] = deep_analysis.simulations[pid].points_distribution * 2

        win_counts = {pid: 0 for pid in top2_ids}
        for i in range(n_sims):
            scores = {pid: distributions[pid][i] for pid in top2_ids if pid in distributions}
            if scores:
                best_pid = max(scores.items(), key=lambda x: x[1])[0]
                win_counts[best_pid] += 1

        for pid in top2_ids:
            if pid in deep_analysis.simulations:
                sim = deep_analysis.simulations[pid]
                player = players[pid]
                win_pct = win_counts[pid] / n_sims * 100
                dist = sim.points_distribution * 2
                p_10 = np.mean(dist >= 10) * 100
                p_15 = np.mean(dist >= 15) * 100
                p_20 = np.mean(dist >= 20) * 100

                console.print(f"\n  [cyan]{player.web_name}[/cyan]")
                console.print(f"    Wins {win_pct:.1f}% of simulations")
                console.print(f"    xPts (2x): {sim.expected_points*2:.1f}")
                console.print(f"    P(10+): {p_10:.0f}% | P(15+): {p_15:.0f}% | P(20+): {p_20:.0f}%")

        # Recommendation
        best_wins_pid = max(win_counts.items(), key=lambda x: x[1])[0]
        best_ev_pid = top2_ids[0]

        if best_wins_pid == best_ev_pid:
            console.print(f"\n[bold green]👑 CAPTAIN: {players[best_ev_pid].web_name}[/bold green]")
            console.print(f"   Highest EV and wins most simulations")
        else:
            console.print(f"\n[bold yellow]Split decision:[/bold yellow]")
            console.print(f"  • Safe: [green]{players[best_ev_pid].web_name}[/green] (highest EV)")
            console.print(f"  • Ceiling: [cyan]{players[best_wins_pid].web_name}[/cyan] (wins most sims)")
    else:
        # Clear captain choice
        best_cap = cap_candidates[0]
        sim = analysis.simulations[best_cap["id"]]
        dist = sim.points_distribution * 2
        p_10 = np.mean(dist >= 10) * 100
        p_20 = np.mean(dist >= 20) * 100

        console.print(f"\n[bold green]👑 CAPTAIN: {best_cap['name']}[/bold green]")
        console.print(f"   xPts (2x): {best_cap['xPts']*2:.1f}")
        console.print(f"   P(10+): {p_10:.0f}% | P(20+): {p_20:.0f}%")

        if len(cap_candidates) >= 2:
            vc = cap_candidates[1]
            console.print(f"\n[bold]Vice Captain: {vc['name']}[/bold]")

    # Summary
    console.print(f"\n[bold]{'='*60}[/bold]")
    console.print(f"[bold green]SUMMARY[/bold green]")
    console.print(f"[bold]{'='*60}[/bold]")
    console.print(f"  1. Make {len(transfers)} transfers (gain +{total_gain:.1f} xPts)")
    console.print(f"  2. Set lineup: {best_formation}")
    console.print(f"  3. Captain: {cap_candidates[0]['name'] if cap_candidates else 'N/A'}")
    console.print(f"\n[dim]Done! You're ready for GW{analysis.gameweek}.[/dim]")


@cli.command(name="v2-deep")
@click.argument("team_id", type=int)
@click.option("--simulations", "-s", type=int, default=50000, help="Number of simulations")
def v2_deep(team_id, simulations):
    """[V2] Deep analysis with 50k simulations for captain decisions"""
    if not V2_AVAILABLE:
        console.print("[red]V2 system not available. Check imports.[/red]")
        return

    import requests
    import numpy as np

    console.print(Panel.fit("[bold cyan]FPL Tips v2 - Deep Analysis[/bold cyan]"))
    console.print(f"[dim]Team ID: {team_id}[/dim]")
    console.print(f"[dim]Running {simulations:,} Monte Carlo simulations...[/dim]")
    console.print("[dim]This may take a few minutes...[/dim]")

    # Get current gameweek
    bootstrap = requests.get("https://fantasy.premierleague.com/api/bootstrap-static/").json()
    current_gw = next((e["id"] for e in bootstrap["events"] if e["is_current"]), 1)

    # Get team picks
    picks_url = f"https://fantasy.premierleague.com/api/entry/{team_id}/event/{current_gw}/picks/"
    picks_response = requests.get(picks_url)
    if picks_response.status_code != 200:
        console.print(f"[red]Could not fetch team {team_id}[/red]")
        return

    picks = picks_response.json()
    squad = [p["element"] for p in picks["picks"]]
    captain_id = next((p["element"] for p in picks["picks"] if p["is_captain"]), squad[0])

    # Run deep analysis
    orchestrator = FPLOrchestrator(n_simulations=simulations)
    orchestrator.initialize()

    try:
        analysis = orchestrator.analyze_gameweek()
    except ValueError as e:
        if "No fixtures" in str(e):
            console.print("[yellow]No fixtures found for current gameweek[/yellow]")
            return
        raise

    players = orchestrator.data_loader.players

    # Deep captain analysis
    console.print(f"\n[bold]{'='*60}[/bold]")
    console.print(f"[bold cyan]DEEP CAPTAIN ANALYSIS - GW{analysis.gameweek}[/bold cyan]")
    console.print(f"[bold]{'='*60}[/bold]")

    squad_sims = {pid: analysis.simulations[pid] for pid in squad if pid in analysis.simulations}
    top_caps = sorted(squad_sims.items(), key=lambda x: x[1].expected_points, reverse=True)[:5]

    # Simulation win rates
    console.print(f"\n[bold]Simulation Win Rates ({simulations:,} sims):[/bold]")

    # Count wins for each player
    n_sims = simulations
    win_counts = {pid: 0 for pid, _ in top_caps}

    # Get distributions
    distributions = {pid: sim.points_distribution * 2 for pid, sim in top_caps}

    for i in range(n_sims):
        best_pid = max(top_caps, key=lambda x: distributions[x[0]][i])[0]
        win_counts[best_pid] += 1

    for pid, sim in top_caps:
        player = players[pid]
        win_pct = win_counts[pid] / n_sims * 100
        dist = distributions[pid]
        p_10 = np.mean(dist >= 10) * 100
        p_15 = np.mean(dist >= 15) * 100
        p_20 = np.mean(dist >= 20) * 100

        is_current = " 👑" if pid == captain_id else ""
        console.print(f"\n  [cyan]{player.web_name}[/cyan]{is_current}")
        console.print(f"    Wins {win_pct:.1f}% of simulations")
        console.print(f"    xPts (2x): {sim.expected_points*2:.1f}")
        console.print(f"    P(10+): {p_10:.0f}% | P(15+): {p_15:.0f}% | P(20+): {p_20:.0f}%")

    # Recommendation
    best_ev = top_caps[0]
    best_wins = max(win_counts.items(), key=lambda x: x[1])

    console.print(f"\n[bold green]RECOMMENDATION:[/bold green]")
    if best_ev[0] == best_wins[0]:
        player = players[best_ev[0]]
        console.print(f"  {player.web_name} - Clear captain choice")
        console.print(f"  Highest EV and wins most simulations")
    else:
        ev_player = players[best_ev[0]]
        wins_player = players[best_wins[0]]
        console.print(f"  [yellow]Split decision:[/yellow]")
        console.print(f"  • Safe pick: {ev_player.web_name} (highest expected value)")
        console.print(f"  • Ceiling pick: {wins_player.web_name} (wins most simulations)")


@cli.command(name="v2-captain")
@click.argument("team_id", type=int)
@click.option("--simulations", "-s", type=int, default=20000, help="Number of simulations")
def v2_captain(team_id, simulations):
    """[V2] Captain recommendation for your team"""
    if not V2_AVAILABLE:
        console.print("[red]V2 system not available. Check imports.[/red]")
        return

    import requests
    import numpy as np

    console.print(Panel.fit("[bold cyan]FPL Tips v2 - Captain Selector[/bold cyan]"))

    # Get current gameweek
    bootstrap = requests.get("https://fantasy.premierleague.com/api/bootstrap-static/").json()
    current_gw = next((e["id"] for e in bootstrap["events"] if e["is_current"]), 1)

    # Get team picks
    picks_url = f"https://fantasy.premierleague.com/api/entry/{team_id}/event/{current_gw}/picks/"
    picks = requests.get(picks_url).json()
    squad = [p["element"] for p in picks["picks"]]

    # Run analysis
    orchestrator = FPLOrchestrator(n_simulations=simulations)
    orchestrator.initialize()
    analysis = orchestrator.analyze_gameweek()
    players = orchestrator.data_loader.players

    # Get captain recommendation
    squad_in_analysis = [p for p in squad if p in analysis.simulations]
    selector = CaptainSelector(mode="expected")
    rec = selector.select(squad_in_analysis, analysis.simulations)

    console.print(f"\n[bold green]Captain: {rec.captain_name}[/bold green]")
    console.print(f"  Expected points (2x): {rec.captain_xpts:.1f}")
    console.print(f"\n[bold]Vice Captain: {rec.vice_captain_name}[/bold]")
    console.print(f"\n[dim]Reasoning: {rec.reasoning}[/dim]")


@cli.command(name="v2-transfers")
@click.argument("team_id", type=int)
@click.option("--simulations", "-s", type=int, default=15000, help="Number of simulations")
@click.option("--num-transfers", "-n", type=int, default=5, help="Number of transfer suggestions")
def v2_transfers(team_id, simulations, num_transfers):
    """[V2] Transfer suggestions for your team"""
    if not V2_AVAILABLE:
        console.print("[red]V2 system not available. Check imports.[/red]")
        return

    import requests

    console.print(Panel.fit("[bold cyan]FPL Tips v2 - Transfer Planner[/bold cyan]"))

    # Get current gameweek
    bootstrap = requests.get("https://fantasy.premierleague.com/api/bootstrap-static/").json()
    current_gw = next((e["id"] for e in bootstrap["events"] if e["is_current"]), 1)

    # Get team picks
    picks_url = f"https://fantasy.premierleague.com/api/entry/{team_id}/event/{current_gw}/picks/"
    picks = requests.get(picks_url).json()
    squad = [p["element"] for p in picks["picks"]]

    # Run analysis
    orchestrator = FPLOrchestrator(n_simulations=simulations)
    orchestrator.initialize()
    analysis = orchestrator.analyze_gameweek()
    players = orchestrator.data_loader.players

    # Get all squad players with xPts
    squad_data = []
    for pid in squad:
        if pid in analysis.simulations and pid in players:
            sim = analysis.simulations[pid]
            player = players[pid]
            squad_data.append({
                "id": pid,
                "name": player.web_name,
                "pos": player.position,
                "price": player.price,
                "xPts": sim.expected_points
            })

    # Sort by xPts (worst first)
    squad_data.sort(key=lambda x: x["xPts"])

    # Show bottom N weakest players
    console.print(f"\n[bold red]YOUR {num_transfers} WEAKEST PLAYERS:[/bold red]")

    table = Table()
    table.add_column("Rank", style="dim")
    table.add_column("Out", style="red")
    table.add_column("Pos")
    table.add_column("xPts", justify="right")
    table.add_column("→", style="dim")
    table.add_column("In", style="green")
    table.add_column("xPts", justify="right", style="green")
    table.add_column("Price", justify="right")
    table.add_column("Gain", justify="right", style="cyan")

    total_gain = 0
    already_recommended = set()  # Track players we've already recommended

    for i, weak in enumerate(squad_data[:num_transfers], 1):
        # Find best replacement not in squad AND not already recommended
        targets = analysis.top_picks[
            (analysis.top_picks["position"] == weak["pos"]) &
            (~analysis.top_picks["player_id"].isin(squad)) &
            (~analysis.top_picks["player_id"].isin(already_recommended))
        ]

        if not targets.empty:
            best = targets.iloc[0]
            gain = best["xPts"] - weak["xPts"]
            total_gain += gain
            already_recommended.add(best["player_id"])
            table.add_row(
                str(i),
                weak["name"],
                weak["pos"],
                f"{weak['xPts']:.1f}",
                "→",
                best["name"],
                f"{best['xPts']:.1f}",
                f"£{best['price']:.1f}m",
                f"+{gain:.1f}"
            )
        else:
            table.add_row(
                str(i),
                weak["name"],
                weak["pos"],
                f"{weak['xPts']:.1f}",
                "→",
                "No target",
                "-",
                "-",
                "-"
            )

    console.print(table)
    console.print(f"\n[bold cyan]Total xPts gain this GW: +{total_gain:.1f}[/bold cyan]")

    # Show top targets by position for more options
    console.print(f"\n[bold]Alternative Targets by Position:[/bold]")
    for pos in ["DEF", "MID", "FWD"]:
        targets = analysis.top_picks[
            (analysis.top_picks["position"] == pos) &
            (~analysis.top_picks["player_id"].isin(squad))
        ].head(5)

        console.print(f"\n[cyan]{pos}:[/cyan]")
        for _, t in targets.iterrows():
            console.print(f"  • {t['name']:<15} £{t['price']:.1f}m - {t['xPts']:.1f} xPts")


def main():
    """Main entry point"""
    cli()


if __name__ == "__main__":
    cli()
