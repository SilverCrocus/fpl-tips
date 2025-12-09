"""
End-to-end integration test with live FPL API data.

This test actually fetches data from the FPL API and runs the full pipeline.
Run with: uv run pytest tests/test_v2_live.py -v --tb=short
"""

import pytest
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TestV2LiveIntegration:
    """End-to-end tests with live FPL API data."""

    @pytest.fixture
    def orchestrator(self):
        """Create orchestrator with minimal simulations for speed."""
        from src.v2 import FPLOrchestrator
        return FPLOrchestrator(n_simulations=1000)  # Fewer for test speed

    @pytest.mark.integration
    def test_data_loader_fetches_live_data(self):
        """Test that DataLoader can fetch live FPL data."""
        from src.v2.data import DataLoader

        loader = DataLoader()
        loader.load_all()

        # Should have players
        assert len(loader.players) > 0, "Should have loaded players"
        logger.info(f"Loaded {len(loader.players)} players")

        # Should have teams
        assert len(loader.teams) > 0, "Should have loaded teams"
        assert len(loader.teams) == 20, "Should have 20 EPL teams"
        logger.info(f"Loaded {len(loader.teams)} teams")

        # Should have fixtures
        fixtures_df = loader.get_fixtures_df()
        assert len(fixtures_df) > 0, "Should have loaded fixtures"
        logger.info(f"Loaded {len(fixtures_df)} fixtures")

        # Check player data quality
        players_df = loader.get_players_df()
        assert 'player_id' in players_df.columns
        assert 'team' in players_df.columns
        assert 'position' in players_df.columns
        assert 'price' in players_df.columns

        # Check for expected positions
        positions = players_df['position'].unique()
        assert set(positions) == {'GK', 'DEF', 'MID', 'FWD'}

    @pytest.mark.integration
    def test_historical_data_fetcher(self):
        """Test historical data fetching from football-data.co.uk."""
        from src.v2.data.historical_data import HistoricalDataFetcher

        fetcher = HistoricalDataFetcher()
        df = fetcher.fetch_season_matches('2324')

        if not df.empty:
            assert 'home_team' in df.columns
            assert 'away_team' in df.columns
            assert 'home_goals' in df.columns
            assert 'away_goals' in df.columns
            logger.info(f"Fetched {len(df)} historical matches")
        else:
            pytest.skip("Could not fetch historical data (network issue)")

    @pytest.mark.integration
    def test_dixon_coles_training_on_live_data(self):
        """Test Dixon-Coles model training with real historical data."""
        from src.v2.data.historical_data import HistoricalDataFetcher
        from src.v2.models.dixon_coles import DixonColesModel

        fetcher = HistoricalDataFetcher()
        df = fetcher.get_training_data(n_seasons=2)

        if df.empty:
            pytest.skip("No historical data available")

        model = DixonColesModel()
        model.fit(df)

        assert model.is_fitted
        assert len(model.team_strengths) >= 15  # At least 15 teams

        # Make a prediction
        teams = list(model.team_strengths.keys())[:2]
        pred = model.predict_match(teams[0], teams[1])

        assert pred.home_expected_goals > 0
        assert pred.away_expected_goals > 0
        assert 0 < pred.home_win_prob < 1
        assert abs(pred.home_win_prob + pred.draw_prob + pred.away_win_prob - 1) < 0.01

        logger.info(f"Dixon-Coles prediction: {teams[0]} vs {teams[1]}")
        logger.info(f"  Home xG: {pred.home_expected_goals:.2f}, Away xG: {pred.away_expected_goals:.2f}")
        logger.info(f"  H/D/A: {pred.home_win_prob:.1%}/{pred.draw_prob:.1%}/{pred.away_win_prob:.1%}")

    @pytest.mark.integration
    def test_full_orchestrator_pipeline(self, orchestrator):
        """Test full pipeline from data loading to recommendations."""
        # Initialize
        orchestrator.initialize()

        # Check data loaded
        assert len(orchestrator.data_loader.players) > 0
        assert len(orchestrator.data_loader.teams) > 0

        # Run analysis (may fail if no fixtures this GW)
        try:
            analysis = orchestrator.analyze_gameweek()

            # Check outputs
            assert analysis.gameweek > 0
            assert len(analysis.simulations) > 0
            assert not analysis.top_picks.empty

            logger.info(f"\n📊 GW{analysis.gameweek} Analysis Results:")
            logger.info(f"   Simulated {len(analysis.simulations)} players")
            logger.info(f"   Top pick: {analysis.top_picks.iloc[0]['name']} ({analysis.top_picks.iloc[0]['xPts']:.2f} xPts)")

            # Print top 5
            logger.info("\n   Top 5 picks:")
            for _, row in analysis.top_picks.head(5).iterrows():
                logger.info(f"   - {row['name']} ({row['team']}) - {row['xPts']:.2f} xPts")

        except ValueError as e:
            if "No fixtures" in str(e):
                pytest.skip("No fixtures for current gameweek")
            raise

    @pytest.mark.integration
    def test_simulation_output_quality(self, orchestrator):
        """Test that simulation outputs are reasonable."""
        orchestrator.initialize()

        try:
            analysis = orchestrator.analyze_gameweek()

            # Check simulation outputs are reasonable
            for pid, sim in list(analysis.simulations.items())[:10]:
                # Expected points should be positive
                assert sim.expected_points >= 0

                # Probabilities should be valid
                assert 0 <= sim.p_haul <= 1
                assert 0 <= sim.p_blank <= 1
                assert 0 <= sim.p_start <= 1

                # Floor should be <= expected <= ceiling
                assert sim.floor_10 <= sim.expected_points <= sim.ceiling_90

                # Distribution should have right size
                assert len(sim.points_distribution) == orchestrator.n_simulations

        except ValueError as e:
            if "No fixtures" in str(e):
                pytest.skip("No fixtures for current gameweek")
            raise

    @pytest.mark.integration
    def test_captain_selection_works(self, orchestrator):
        """Test captain selection on live data."""
        from src.v2.optimizer import CaptainSelector

        orchestrator.initialize()

        try:
            analysis = orchestrator.analyze_gameweek()

            # Get top 11 players as mock starting XI
            top_11 = analysis.top_picks.head(11)['player_id'].tolist()

            # Select captain
            selector = CaptainSelector(mode='expected')
            rec = selector.select(top_11, analysis.simulations)

            assert rec.captain_id in top_11
            assert rec.vice_captain_id in top_11
            assert rec.captain_id != rec.vice_captain_id
            assert rec.captain_xpts > 0

            logger.info(f"\n🎯 Captain recommendation:")
            logger.info(f"   Captain: {rec.captain_name} ({rec.captain_xpts:.2f} xPts)")
            logger.info(f"   Vice: {rec.vice_captain_name}")
            logger.info(f"   Reasoning: {rec.reasoning}")

        except ValueError as e:
            if "No fixtures" in str(e):
                pytest.skip("No fixtures for current gameweek")
            raise

    @pytest.mark.integration
    def test_model_training_pipeline(self):
        """Test the model training pipeline."""
        from src.v2.training import ModelTrainer
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = ModelTrainer(model_dir=tmpdir)

            # Train Dixon-Coles with limited data
            metrics = trainer.train_dixon_coles(n_seasons=1, save=True)

            if 'error' not in metrics:
                assert metrics['n_matches'] > 0
                assert metrics['n_teams'] > 0
                assert 0 < metrics['home_advantage'] < 0.5

                logger.info(f"\n📈 Training metrics:")
                logger.info(f"   Matches: {metrics['n_matches']}")
                logger.info(f"   Teams: {metrics['n_teams']}")
                logger.info(f"   Home advantage: {metrics['home_advantage']:.3f}")
                logger.info(f"   In-sample accuracy: {metrics['in_sample_accuracy']:.1%}")
            else:
                pytest.skip("Could not fetch training data")


# Quick test runner
if __name__ == '__main__':
    pytest.main([__file__, '-v', '-k', 'test_data_loader'])
