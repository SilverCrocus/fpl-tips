"""
Integration tests for FPL Tips v2.

Tests the full pipeline from data loading to recommendations.
"""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import Mock, patch
import tempfile
import os

# Import v2 components
from src.v2.data import DataLoader, CacheManager
from src.v2.models.dixon_coles import DixonColesModel, MatchPrediction
from src.v2.models.event_models import (
    GoalShareModel, AssistShareModel, MinutesModel,
    CardsModel, SavesModel
)
from src.v2.simulator.monte_carlo import (
    MonteCarloSimulator, PlayerContext, FixtureContext, SimulationOutput
)
from src.v2.odds import OddsIntegrator, OddsData
from src.v2.optimizer import (
    CaptainSelector, SquadOptimizer, TransferRanker,
    OptimizationMode
)


class TestCacheManager:
    """Test cache manager functionality."""

    def test_cache_set_get(self):
        """Test basic cache set and get."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = CacheManager(cache_dir=tmpdir)

            cache.set('test', 'key1', {'data': 123})
            result = cache.get('test', 'key1')

            assert result == {'data': 123}

    def test_cache_miss(self):
        """Test cache miss returns default."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = CacheManager(cache_dir=tmpdir)

            result = cache.get('test', 'nonexistent', default='default')
            assert result == 'default'

    def test_cache_namespace_clear(self):
        """Test clearing a namespace."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = CacheManager(cache_dir=tmpdir)

            cache.set('ns1', 'key1', 'value1')
            cache.set('ns2', 'key2', 'value2')

            cache.clear_namespace('ns1')

            assert cache.get('ns1', 'key1') is None
            assert cache.get('ns2', 'key2') == 'value2'


class TestDixonColes:
    """Test Dixon-Coles match prediction model."""

    @pytest.fixture
    def sample_matches(self):
        """Create sample match data."""
        return pd.DataFrame({
            'home_team': ['Arsenal', 'Chelsea', 'Liverpool', 'Man City'] * 20,
            'away_team': ['Chelsea', 'Liverpool', 'Man City', 'Arsenal'] * 20,
            'home_goals': np.random.poisson(1.5, 80),
            'away_goals': np.random.poisson(1.1, 80),
        })

    def test_model_fitting(self, sample_matches):
        """Test model can fit to historical data."""
        model = DixonColesModel()
        model.fit(sample_matches)

        assert model.is_fitted
        assert len(model.team_strengths) == 4

    def test_match_prediction(self, sample_matches):
        """Test match prediction output."""
        model = DixonColesModel()
        model.fit(sample_matches)

        pred = model.predict_match('Arsenal', 'Chelsea')

        assert isinstance(pred, MatchPrediction)
        assert pred.home_expected_goals > 0
        assert pred.away_expected_goals > 0
        assert abs(pred.home_win_prob + pred.draw_prob + pred.away_win_prob - 1.0) < 0.01

    def test_probability_matrix(self, sample_matches):
        """Test probability matrix sums to 1."""
        model = DixonColesModel()
        model.fit(sample_matches)

        pred = model.predict_match('Arsenal', 'Chelsea')

        assert abs(pred.prob_matrix.sum() - 1.0) < 0.01

    def test_score_sampling(self, sample_matches):
        """Test vectorized score sampling."""
        model = DixonColesModel()
        model.fit(sample_matches)

        pred = model.predict_match('Arsenal', 'Chelsea')
        home_goals, away_goals = model.sample_scores_vectorized(pred, n_samples=1000)

        assert len(home_goals) == 1000
        assert len(away_goals) == 1000
        assert home_goals.min() >= 0
        assert away_goals.min() >= 0


class TestMonteCarloSimulator:
    """Test Monte Carlo simulation engine."""

    @pytest.fixture
    def sample_players(self):
        """Create sample player contexts."""
        return [
            PlayerContext(
                player_id=1, name='Salah', team='Liverpool', position='MID',
                price=13.0, goal_share=0.4, assist_share=0.3,
                minutes_probs=np.array([0.05, 0.1, 0.15, 0.7]),
            ),
            PlayerContext(
                player_id=2, name='Haaland', team='Man City', position='FWD',
                price=14.0, goal_share=0.5, assist_share=0.1,
                minutes_probs=np.array([0.05, 0.05, 0.1, 0.8]),
            ),
            PlayerContext(
                player_id=3, name='Saka', team='Arsenal', position='MID',
                price=10.0, goal_share=0.3, assist_share=0.35,
                minutes_probs=np.array([0.1, 0.1, 0.2, 0.6]),
            ),
            PlayerContext(
                player_id=4, name='Raya', team='Arsenal', position='GK',
                price=5.5, goal_share=0.0, assist_share=0.0,
                minutes_probs=np.array([0.05, 0.05, 0.05, 0.85]),
            ),
        ]

    @pytest.fixture
    def sample_fixtures(self):
        """Create sample fixture contexts."""
        # Create simple probability matrix
        prob_matrix = np.zeros((11, 11))
        for i in range(11):
            for j in range(11):
                prob_matrix[i, j] = 0.01
        prob_matrix[1, 1] = 0.2  # 1-1 draw most likely for test
        prob_matrix /= prob_matrix.sum()

        pred1 = MatchPrediction(
            home_team='Arsenal', away_team='Liverpool',
            home_expected_goals=1.5, away_expected_goals=1.8,
            prob_matrix=prob_matrix,
            home_win_prob=0.35, draw_prob=0.25, away_win_prob=0.40,
        )

        return [
            FixtureContext(
                fixture_id=1, home_team='Arsenal', away_team='Liverpool',
                prediction=pred1, home_xg=1.5, away_xg=1.8,
                home_sot=5.0, away_sot=6.0,
            ),
        ]

    def test_simulation_runs(self, sample_players, sample_fixtures):
        """Test simulation completes without error."""
        sim = MonteCarloSimulator(n_simulations=100, seed=42)
        outputs = sim.simulate_gameweek(sample_players, sample_fixtures)

        assert len(outputs) == len(sample_players)
        assert all(isinstance(out, SimulationOutput) for out in outputs.values())

    def test_simulation_output_fields(self, sample_players, sample_fixtures):
        """Test simulation outputs have expected fields."""
        sim = MonteCarloSimulator(n_simulations=100, seed=42)
        outputs = sim.simulate_gameweek(sample_players, sample_fixtures)

        for out in outputs.values():
            assert out.expected_points >= 0
            assert 0 <= out.p_haul <= 1
            assert 0 <= out.p_blank <= 1
            assert 0 <= out.p_start <= 1
            assert len(out.points_distribution) == 100

    def test_simulation_to_dataframe(self, sample_players, sample_fixtures):
        """Test conversion to DataFrame."""
        sim = MonteCarloSimulator(n_simulations=100, seed=42)
        outputs = sim.simulate_gameweek(sample_players, sample_fixtures)

        df = sim.to_dataframe(outputs)

        assert len(df) == len(sample_players)
        assert 'xPts' in df.columns
        assert 'floor' in df.columns
        assert 'ceiling' in df.columns


class TestOddsIntegrator:
    """Test odds integration logic."""

    def test_odds_to_probability(self):
        """Test decimal odds to probability conversion."""
        integrator = OddsIntegrator()

        # 2.0 odds = 50% implied, ~42.5% after margin
        prob = integrator.odds_to_probability(2.0, 'anytime_scorer')
        assert 0.4 < prob < 0.5

        # 10.0 odds = 10% implied, ~8.5% after margin
        prob = integrator.odds_to_probability(10.0, 'anytime_scorer')
        assert 0.07 < prob < 0.1

    def test_logit_blending(self):
        """Test logit-space probability blending."""
        integrator = OddsIntegrator()

        # 50/50 blend of 0.3 and 0.4 (difference < 0.15, no big delta)
        blended, weight, big_delta = integrator.blend_probabilities(0.3, 0.4, weight=0.5)

        # Result should be between inputs
        assert 0.3 < blended < 0.4
        assert weight == 0.5
        assert not big_delta

    def test_big_delta_detection(self):
        """Test big delta heuristic triggers."""
        integrator = OddsIntegrator()

        # Large difference should trigger big delta
        blended, weight, big_delta = integrator.blend_probabilities(0.1, 0.5)

        assert big_delta
        assert weight < 0.5  # Should trust odds more

    def test_minutes_adjustment(self):
        """Test goalscorer odds adjustment for minutes."""
        integrator = OddsIntegrator()

        p_full = integrator.adjust_for_minutes(0.2, expected_minutes=90)
        p_partial = integrator.adjust_for_minutes(0.2, expected_minutes=45)
        p_minimal = integrator.adjust_for_minutes(0.2, expected_minutes=5)

        assert p_full > p_partial > p_minimal


class TestCaptainSelector:
    """Test captain selection logic."""

    @pytest.fixture
    def sample_simulations(self):
        """Create sample simulation outputs."""
        return {
            1: SimulationOutput(
                player_id=1, name='Salah', team='Liverpool', position='MID',
                price=13.0, expected_points=8.5, floor_10=4.0, ceiling_90=15.0,
                p_haul=0.25, p_blank=0.10, p_start=0.95, p_60_plus=0.90,
                expected_goals=0.8, expected_assists=0.4, expected_clean_sheet=0.1,
                expected_bonus=1.2, points_distribution=np.random.normal(8.5, 3, 1000),
            ),
            2: SimulationOutput(
                player_id=2, name='Haaland', team='Man City', position='FWD',
                price=14.0, expected_points=9.0, floor_10=3.0, ceiling_90=18.0,
                p_haul=0.30, p_blank=0.15, p_start=0.98, p_60_plus=0.95,
                expected_goals=1.2, expected_assists=0.1, expected_clean_sheet=0.0,
                expected_bonus=1.5, points_distribution=np.random.normal(9.0, 4, 1000),
            ),
            3: SimulationOutput(
                player_id=3, name='Saka', team='Arsenal', position='MID',
                price=10.0, expected_points=7.0, floor_10=3.5, ceiling_90=12.0,
                p_haul=0.18, p_blank=0.12, p_start=0.92, p_60_plus=0.88,
                expected_goals=0.5, expected_assists=0.5, expected_clean_sheet=0.2,
                expected_bonus=0.8, points_distribution=np.random.normal(7.0, 2.5, 1000),
            ),
        }

    def test_captain_selection_expected(self, sample_simulations):
        """Test captain selection by expected points."""
        selector = CaptainSelector(mode='expected')
        rec = selector.select([1, 2, 3], sample_simulations)

        # Haaland has highest expected
        assert rec.captain_id == 2
        assert rec.captain_name == 'Haaland'
        assert rec.vice_captain_id == 1  # Salah second

    def test_captain_selection_floor(self, sample_simulations):
        """Test captain selection by floor (conservative)."""
        selector = CaptainSelector(mode='floor')
        rec = selector.select([1, 2, 3], sample_simulations)

        # Salah has highest floor
        assert rec.captain_id == 1
        assert rec.captain_name == 'Salah'


class TestSquadOptimizer:
    """Test squad optimization."""

    @pytest.fixture
    def sample_players_df(self):
        """Create sample player DataFrame."""
        np.random.seed(42)
        return pd.DataFrame({
            'player_id': list(range(1, 31)),
            'name': [f'Player{i}' for i in range(1, 31)],
            'team': ['Team A'] * 10 + ['Team B'] * 10 + ['Team C'] * 10,
            'position': ['GK'] * 4 + ['DEF'] * 10 + ['MID'] * 10 + ['FWD'] * 6,
            'price': [4.5, 4.0, 5.0, 4.5] + [5.0] * 10 + [7.0] * 10 + [8.0] * 6,
            'xPts': np.random.uniform(3, 8, 30),  # Expected points for lineup building
            'floor': np.random.uniform(1, 4, 30),
            'ceiling': np.random.uniform(8, 15, 30),
        })

    @pytest.fixture
    def sample_sim_outputs(self):
        """Create sample simulation outputs."""
        outputs = {}
        for i in range(1, 31):
            outputs[i] = SimulationOutput(
                player_id=i, name=f'Player{i}', team='Team', position='MID',
                price=6.0, expected_points=5.0 + np.random.random() * 3,
                floor_10=2.0, ceiling_90=10.0, p_haul=0.15, p_blank=0.20,
                p_start=0.90, p_60_plus=0.85, expected_goals=0.3,
                expected_assists=0.2, expected_clean_sheet=0.3,
                expected_bonus=0.5, points_distribution=np.random.normal(5, 2, 100),
            )
        return outputs

    def test_lineup_building(self, sample_players_df, sample_sim_outputs):
        """Test starting XI selection from squad."""
        optimizer = SquadOptimizer()

        # Manual squad with proper positions: 2 GK, 5 DEF, 5 MID, 3 FWD = 15 players
        # GKs: 1, 2 (positions 1-4 are GK)
        # DEFs: 5, 6, 7, 8, 9 (positions 5-14 are DEF)
        # MIDs: 15, 16, 17, 18, 19 (positions 15-24 are MID)
        # FWDs: 25, 26, 27 (positions 25-30 are FWD)
        squad = [1, 2] + [5, 6, 7, 8, 9] + [15, 16, 17, 18, 19] + [25, 26, 27]
        squad_df = sample_players_df[sample_players_df['player_id'].isin(squad)]

        xi, bench, formation = optimizer._build_lineup(squad_df)

        assert len(xi) == 11
        assert len(bench) == 4
        assert formation in optimizer.constraints.valid_formations


class TestMinutesModel:
    """Test minutes prediction model."""

    def test_minutes_categories(self):
        """Test minute categorization."""
        model = MinutesModel()

        assert model._categorize_minutes(0) == 0
        assert model._categorize_minutes(30) == 1
        assert model._categorize_minutes(70) == 2
        assert model._categorize_minutes(90) == 3

    def test_manager_rotation(self):
        """Test manager rotation coefficients."""
        model = MinutesModel()

        assert model._get_manager_coef('Guardiola') < 1.0  # Heavy rotation
        assert model._get_manager_coef('Dyche') > 1.0  # Predictable
        assert model._get_manager_coef('Unknown') == 1.0  # Default


class TestIntegrationPipeline:
    """Test full integration pipeline."""

    @pytest.mark.integration
    def test_full_pipeline_mock(self):
        """Test full pipeline with mocked data."""
        # This test would require mocking the FPL API
        # For now, just verify imports work
        from src.v2 import FPLOrchestrator

        orchestrator = FPLOrchestrator(n_simulations=100)
        assert orchestrator.n_simulations == 100


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
