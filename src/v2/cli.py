"""
FPL Tips v2 CLI

Command-line interface for the v2 prediction system.
"""

import click
import logging
from typing import Optional

from . import FPLOrchestrator

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@click.group()
@click.option('--debug/--no-debug', default=False, help='Enable debug logging')
def cli(debug: bool):
    """FPL Tips v2 - Monte Carlo prediction system."""
    if debug:
        logging.getLogger().setLevel(logging.DEBUG)


@cli.command()
@click.option('--force-refresh', is_flag=True, help='Force refresh data from APIs')
def fetch(force_refresh: bool):
    """Fetch latest FPL data and initialize models."""
    orchestrator = FPLOrchestrator()
    orchestrator.initialize(force_refresh=force_refresh)
    click.echo("✅ Data fetched and models initialized")


@cli.command()
@click.option('--gameweek', '-g', type=int, default=None, help='Gameweek to analyze')
@click.option('--simulations', '-s', type=int, default=10000, help='Number of simulations')
def analyze(gameweek: Optional[int], simulations: int):
    """Run full gameweek analysis."""
    orchestrator = FPLOrchestrator(n_simulations=simulations)
    orchestrator.initialize()

    analysis = orchestrator.analyze_gameweek(gameweek=gameweek)
    orchestrator.print_summary(analysis)


@cli.command()
@click.argument('team_id', type=int)
@click.option('--gameweek', '-g', type=int, default=None, help='Gameweek to analyze')
@click.option('--simulations', '-s', type=int, default=10000, help='Number of simulations')
def my_team(team_id: int, gameweek: Optional[int], simulations: int):
    """Analyze your FPL team and get recommendations."""
    click.echo(f"Analyzing team {team_id}...")

    orchestrator = FPLOrchestrator(n_simulations=simulations)
    orchestrator.initialize()

    # Would need to fetch team from FPL API
    # For now, just run general analysis
    analysis = orchestrator.analyze_gameweek(gameweek=gameweek)
    orchestrator.print_summary(analysis)


@cli.command()
@click.option('--position', '-p', type=click.Choice(['GK', 'DEF', 'MID', 'FWD']), default=None)
@click.option('--max-price', type=float, default=None, help='Maximum price filter')
@click.option('--top', type=int, default=10, help='Number of players to show')
@click.option('--simulations', '-s', type=int, default=10000, help='Number of simulations')
def recommend(position: Optional[str], max_price: Optional[float], top: int, simulations: int):
    """Get player recommendations."""
    orchestrator = FPLOrchestrator(n_simulations=simulations)
    orchestrator.initialize()

    analysis = orchestrator.analyze_gameweek()

    df = analysis.top_picks.copy()

    if position:
        df = df[df['position'] == position]

    if max_price:
        df = df[df['price'] <= max_price]

    click.echo(f"\n🎯 Top {top} Recommendations")
    click.echo(df.head(top)[['name', 'team', 'position', 'price', 'xPts', 'floor', 'ceiling', 'p_haul']].to_string(index=False))


@cli.command()
@click.option('--simulations', '-s', type=int, default=10000, help='Number of simulations')
def captain(simulations: int):
    """Get captain recommendations."""
    orchestrator = FPLOrchestrator(n_simulations=simulations)
    orchestrator.initialize()

    analysis = orchestrator.analyze_gameweek()

    # Sort by xPts for captain candidates
    df = analysis.top_picks.copy()
    df['2x_xPts'] = df['xPts'] * 2

    click.echo("\n🎯 Captain Candidates")
    click.echo(df.head(10)[['name', 'team', 'position', 'xPts', '2x_xPts', 'floor', 'ceiling', 'p_haul']].to_string(index=False))


@cli.command()
@click.option('--simulations', '-s', type=int, default=10000, help='Number of simulations')
def differentials(simulations: int):
    """Find differential picks (low ownership, high upside)."""
    orchestrator = FPLOrchestrator(n_simulations=simulations)
    orchestrator.initialize()

    analysis = orchestrator.analyze_gameweek()

    if analysis.differentials.empty:
        click.echo("No strong differentials found this gameweek")
    else:
        click.echo("\n💎 Differential Picks")
        click.echo(analysis.differentials[['name', 'team', 'position', 'price', 'xPts', 'ceiling', 'p_haul']].to_string(index=False))


@cli.command()
def status():
    """Check system status and cache stats."""
    from .data import CacheManager

    cache = CacheManager()
    stats = cache.get_stats()

    click.echo("\n📊 System Status")
    click.echo(f"  Memory cache: {stats['memory_entries']} entries")
    click.echo(f"  Disk cache: {stats['disk_entries']} entries")

    if stats['namespaces']:
        click.echo("\n  Cache by namespace:")
        for ns, data in stats['namespaces'].items():
            click.echo(f"    {ns}: {data['count']} entries, {data['hits']} hits")


@cli.command()
def clear_cache():
    """Clear all cached data."""
    from .data import CacheManager

    cache = CacheManager()
    cache.clear_all()
    click.echo("✅ Cache cleared")


def main():
    """Main entry point."""
    cli()


if __name__ == '__main__':
    main()
