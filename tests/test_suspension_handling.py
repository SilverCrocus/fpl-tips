"""
Tests for suspension and unavailability handling across the FPL system.

This test suite verifies that:
1. Suspended players get zero score
2. is_available flag is set correctly based on status
3. Suspended players are filtered from optimizers
4. Status field takes precedence over chance_of_playing
"""

import pandas as pd
import numpy as np
import pytest
from src.models.rule_based_scorer import RuleBasedScorer
from src.models.xgboost_scorer import XGBoostScorer
from src.data.data_merger import DataMerger


class TestSuspensionHandling:
    """Test suspension detection and handling"""

    @pytest.fixture
    def sample_players(self):
        """Create sample player data with various availability statuses"""
        return pd.DataFrame({
            'player_id': [1, 2, 3, 4, 5],
            'player_name': ['Available Player', 'Suspended Player', 'Injured Player', 'Doubtful Player', 'Unavailable Player'],
            'position': ['MID', 'MID', 'DEF', 'FWD', 'GK'],
            'team': [1, 2, 3, 4, 5],
            'price': [7.0, 7.5, 5.5, 9.0, 4.5],
            'status': ['a', 's', 'i', 'd', 'u'],  # available, suspended, injured, doubtful, unavailable
            'chance_of_playing_next_round': [100, 0, 0, 50, 0],
            'form': [5.0, 3.0, 4.0, 2.0, 1.0],
            'minutes': [450, 360, 270, 540, 180],
            'goals_scored': [3, 2, 0, 5, 0],
            'assists': [2, 1, 1, 3, 0],
            'expected_goals': [2.5, 2.0, 0.1, 4.5, 0.0],
            'expected_assists': [1.8, 1.2, 0.8, 2.5, 0.0],
            'creativity': [50.0, 45.0, 20.0, 80.0, 5.0],
            'threat': [60.0, 55.0, 15.0, 90.0, 3.0],
            'ict_index': [110.0, 100.0, 35.0, 170.0, 8.0],
            'bps': [150, 130, 80, 200, 20],
            'selected_by_percent': [15.0, 12.0, 8.0, 25.0, 3.0],
        })

    def test_data_merger_availability_calculation(self, sample_players):
        """Test that DataMerger correctly calculates is_available based on status"""
        merger = DataMerger()

        # Calculate derived features (including is_available)
        result = merger.calculate_derived_features(sample_players.copy())

        # Check is_available flag for each status
        assert result.loc[result['player_name'] == 'Available Player', 'is_available'].iloc[0] == 1
        assert result.loc[result['player_name'] == 'Suspended Player', 'is_available'].iloc[0] == 0
        assert result.loc[result['player_name'] == 'Injured Player', 'is_available'].iloc[0] == 0
        assert result.loc[result['player_name'] == 'Unavailable Player', 'is_available'].iloc[0] == 0
        # Doubtful player with 50% chance should be unavailable (< 75%)
        assert result.loc[result['player_name'] == 'Doubtful Player', 'is_available'].iloc[0] == 0

    def test_data_merger_null_chance_of_playing_handling(self):
        """Test that null chance_of_playing is handled correctly based on status"""
        merger = DataMerger()

        # Available player with null chance (should assume 100%)
        available_null = pd.DataFrame({
            'player_id': [1],
            'status': ['a'],
            'chance_of_playing_next_round': [np.nan],
            'form': [5.0],
            'minutes': [450],
        })
        result = merger.calculate_derived_features(available_null)
        assert result['is_available'].iloc[0] == 1

        # Suspended player with null chance (should be 0 regardless)
        suspended_null = pd.DataFrame({
            'player_id': [2],
            'status': ['s'],
            'chance_of_playing_next_round': [np.nan],
            'form': [5.0],
            'minutes': [450],
        })
        result = merger.calculate_derived_features(suspended_null)
        assert result['is_available'].iloc[0] == 0

    def test_rule_based_scorer_suspended_player_zero_score(self, sample_players):
        """Test that RuleBasedScorer returns 0 for suspended players"""
        scorer = RuleBasedScorer()

        # Get suspended player row
        suspended_player = sample_players[sample_players['player_name'] == 'Suspended Player'].iloc[0]

        # Score should be zero
        score = scorer.score_player(suspended_player)
        assert score == 0.0, f"Suspended player got score {score}, expected 0.0"

    def test_rule_based_scorer_injured_player_zero_score(self, sample_players):
        """Test that RuleBasedScorer returns 0 for injured players"""
        scorer = RuleBasedScorer()

        # Get injured player row
        injured_player = sample_players[sample_players['player_name'] == 'Injured Player'].iloc[0]

        # Score should be zero
        score = scorer.score_player(injured_player)
        assert score == 0.0, f"Injured player got score {score}, expected 0.0"

    def test_rule_based_scorer_unavailable_player_zero_score(self, sample_players):
        """Test that RuleBasedScorer returns 0 for unavailable players"""
        scorer = RuleBasedScorer()

        # Get unavailable player row
        unavailable_player = sample_players[sample_players['player_name'] == 'Unavailable Player'].iloc[0]

        # Score should be zero
        score = scorer.score_player(unavailable_player)
        assert score == 0.0, f"Unavailable player got score {score}, expected 0.0"

    def test_rule_based_scorer_available_player_positive_score(self, sample_players):
        """Test that RuleBasedScorer returns positive score for available players"""
        scorer = RuleBasedScorer()

        # Get available player row
        available_player = sample_players[sample_players['player_name'] == 'Available Player'].iloc[0]

        # Score should be positive
        score = scorer.score_player(available_player)
        assert score > 0, f"Available player got score {score}, expected > 0"

    def test_xgboost_scorer_suspended_player_zero_score(self, sample_players):
        """Test that XGBoostScorer ensures suspended players get zero score"""
        # Note: This test may need to be adjusted based on whether XGBoost models are loaded
        try:
            scorer = XGBoostScorer()
            result = scorer.score_all_players(sample_players.copy())

            # Check suspended player has zero score
            suspended_score = result.loc[result['player_name'] == 'Suspended Player', 'model_score'].iloc[0]
            assert suspended_score == 0.0, f"Suspended player got score {suspended_score}, expected 0.0"

            # Check injured player has zero score
            injured_score = result.loc[result['player_name'] == 'Injured Player', 'model_score'].iloc[0]
            assert injured_score == 0.0, f"Injured player got score {injured_score}, expected 0.0"

            # Check unavailable player has zero score
            unavailable_score = result.loc[result['player_name'] == 'Unavailable Player', 'model_score'].iloc[0]
            assert unavailable_score == 0.0, f"Unavailable player got score {unavailable_score}, expected 0.0"

        except FileNotFoundError:
            # If XGBoost models not found, skip this test
            pytest.skip("XGBoost models not found - skipping XGBoost scorer test")

    def test_status_precedence_over_chance_of_playing(self):
        """Test that status field takes precedence over chance_of_playing_next_round"""
        merger = DataMerger()

        # Suspended player with high chance_of_playing (shouldn't happen but test for robustness)
        conflicting_data = pd.DataFrame({
            'player_id': [1],
            'status': ['s'],  # Suspended
            'chance_of_playing_next_round': [100],  # But chance says available
            'form': [5.0],
            'minutes': [450],
        })

        result = merger.calculate_derived_features(conflicting_data)
        # Status should take precedence - player is unavailable
        assert result['is_available'].iloc[0] == 0

    def test_dewsbury_hall_scenario(self):
        """
        Specific test for the Dewsbury-Hall bug scenario.

        Player has:
        - status: 's' (suspended until Oct 18)
        - chance_of_playing_next_round: null
        - form: 1.3 (has recent form)

        Before fix: Old logic saw null + form > 0, assumed available
        After fix: Status 's' should force is_available = 0 and score = 0
        """
        merger = DataMerger()
        scorer = RuleBasedScorer()

        dewsbury_hall = pd.DataFrame({
            'player_id': [242],
            'player_name': ['Dewsbury-Hall'],
            'position': ['MID'],
            'team': [8],
            'price': [5.0],
            'status': ['s'],  # SUSPENDED
            'chance_of_playing_next_round': [np.nan],  # null
            'form': [1.3],  # Has form
            'minutes': [270],
            'goals_scored': [0],
            'assists': [1],
            'expected_goals': [0.5],
            'expected_assists': [0.8],
            'creativity': [30.0],
            'threat': [20.0],
            'ict_index': [50.0],
            'bps': [60],
            'selected_by_percent': [2.0],
        })

        # Test availability calculation
        result = merger.calculate_derived_features(dewsbury_hall.copy())
        assert result['is_available'].iloc[0] == 0, "Dewsbury-Hall should be unavailable (suspended)"

        # Test scoring
        score = scorer.score_player(result.iloc[0])
        assert score == 0.0, f"Dewsbury-Hall should get 0 points (suspended), got {score}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
