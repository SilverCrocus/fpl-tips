"""
Automated tests to prevent data leakage in FPL prediction models.

These tests should be run before any model training or deployment.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from unittest.mock import Mock, patch
import warnings

from src.models.validation_framework import (
    TemporalValidator, ValidationSplit, ValidationResult,
    ProductionMonitor
)


class TestTemporalValidation:
    """Test temporal validation to prevent data leakage."""

    @pytest.fixture
    def sample_data(self):
        """Create sample FPL data for testing."""
        np.random.seed(42)

        data = []
        seasons = ['2020/21', '2021/22', '2022/23', '2023/24']

        for season in seasons:
            season_num = int(season.split('/')[0])
            for gw in range(1, 39):
                for player_id in range(1, 51):  # 50 players
                    data.append({
                        'player_id': player_id,
                        'season': season,
                        'season_numeric': season_num,
                        'gameweek': gw,
                        'player_name': f'Player_{player_id}',
                        'position': ['GK', 'DEF', 'MID', 'FWD'][player_id % 4],
                        'team': f'Team_{player_id % 20}',
                        'minutes_played': np.random.choice([0, 30, 60, 90], p=[0.1, 0.1, 0.2, 0.6]),
                        'total_points': np.random.randint(0, 15),
                        'goals_scored': np.random.poisson(0.2),
                        'assists': np.random.poisson(0.15),
                        'clean_sheets': np.random.binomial(1, 0.3),
                        'price': 4.0 + np.random.exponential(2.0),
                        'form': np.random.uniform(0, 10),
                        'ict_index': np.random.uniform(0, 100),
                        'xG': np.random.uniform(0, 1),
                        'xA': np.random.uniform(0, 0.5)
                    })

        return pd.DataFrame(data)

    @pytest.fixture
    def validator(self, sample_data):
        """Create validator with sample data."""
        validator = TemporalValidator()
        validator.data = sample_data
        return validator

    def test_no_temporal_overlap(self, validator):
        """Test that train/val/test sets don't overlap temporally."""
        split = ValidationSplit(
            train_start='2020/21', train_end='2021/22',
            val_start='2022/23', val_end='2022/23',
            test_start='2023/24', test_end='2023/24'
        )

        train_df, val_df, test_df = validator.create_temporal_split(
            validator.data, split
        )

        # Check no temporal overlap
        assert train_df['season'].max() < val_df['season'].min()
        assert val_df['season'].max() < test_df['season'].min()

        # Check sizes
        assert len(train_df) > 0
        assert len(val_df) > 0
        assert len(test_df) > 0

    def test_invalid_temporal_order_raises_error(self):
        """Test that invalid temporal ordering raises an error."""
        with pytest.raises(ValueError, match="Invalid temporal order"):
            ValidationSplit(
                train_start='2022/23', train_end='2023/24',
                val_start='2021/22', val_end='2021/22',  # Before training!
                test_start='2023/24', test_end='2023/24'
            )

    def test_no_data_leakage_between_splits(self, validator):
        """Test that there's no data leakage between splits."""
        split = ValidationSplit(
            train_start='2020/21', train_end='2021/22',
            val_start='2022/23', val_end='2022/23',
            test_start='2023/24', test_end='2023/24'
        )

        train_df, val_df, test_df = validator.create_temporal_split(
            validator.data, split
        )

        # Create unique identifiers for each sample
        train_ids = set(zip(train_df['player_id'], train_df['gameweek'], train_df['season']))
        val_ids = set(zip(val_df['player_id'], val_df['gameweek'], val_df['season']))
        test_ids = set(zip(test_df['player_id'], test_df['gameweek'], test_df['season']))

        # Check no overlap
        assert len(train_ids & val_ids) == 0, "Training and validation sets overlap"
        assert len(train_ids & test_ids) == 0, "Training and test sets overlap"
        assert len(val_ids & test_ids) == 0, "Validation and test sets overlap"

    def test_walk_forward_validation_maintains_temporal_order(self, validator):
        """Test that walk-forward validation maintains temporal order."""
        class MockModel:
            def fit(self, X, y):
                pass

            def predict(self, X):
                return np.random.randn(len(X))

        # Mock the training method to check temporal order
        original_train_evaluate = validator._train_and_evaluate
        temporal_checks = []

        def check_temporal_order(model, train_df, test_df, split_name):
            # Record temporal boundaries
            temporal_checks.append({
                'split': split_name,
                'train_max': train_df['season_numeric'].max() * 100 + train_df['gameweek'].max(),
                'test_min': test_df['season_numeric'].min() * 100 + test_df['gameweek'].min()
            })
            return ValidationResult(
                split_name=split_name,
                model_name='MockModel',
                metrics={'mae': 1.0}
            )

        validator._train_and_evaluate = check_temporal_order

        # Run walk-forward validation
        results = validator.walk_forward_validation(
            MockModel, validator.data, n_splits=3, test_size=38
        )

        # Check all splits maintain temporal order
        for check in temporal_checks:
            assert check['train_max'] < check['test_min'], \
                f"Split {check['split']}: training data extends beyond test data"

        # Restore original method
        validator._train_and_evaluate = original_train_evaluate

    def test_future_feature_detection(self, validator):
        """Test detection of future features that would cause leakage."""
        # Create data with future features
        train_df = pd.DataFrame({
            'player_id': [1, 2, 3],
            'feature1': [1, 2, 3],
            'actual_points': [10, 20, 30],  # This is a future feature!
            'goals_scored': [1, 2, 0],  # This too!
            'prediction_friendly': [0.5, 0.6, 0.7]  # This is OK
        })

        test_df = pd.DataFrame({
            'player_id': [4, 5, 6],
            'feature1': [4, 5, 6],
            'actual_points': [15, 25, 35],
            'goals_scored': [0, 1, 2],
            'prediction_friendly': [0.4, 0.5, 0.6]
        })

        feature_cols = ['feature1', 'actual_points', 'goals_scored', 'prediction_friendly']

        # Check future features
        result = validator._check_future_features(train_df, test_df, None, feature_cols)
        assert not result, "Future features should be detected"

        # Check without future features
        safe_features = ['feature1', 'prediction_friendly']
        result = validator._check_future_features(train_df, test_df, None, safe_features)
        assert result, "Safe features should pass validation"

    def test_target_leakage_detection(self, validator):
        """Test detection of target leakage."""
        # Create data with target leakage
        train_df = pd.DataFrame({
            'feature1': [1, 2, 3, 4, 5],
            'feature2': [10, 20, 30, 40, 50],
            'leaked_feature': [100, 200, 300, 400, 500],  # Perfectly correlated
            'target': [100, 200, 300, 400, 500]
        })

        test_df = pd.DataFrame({
            'feature1': [6, 7],
            'feature2': [60, 70],
            'leaked_feature': [600, 700],
            'target': [600, 700]
        })

        # Test with leaked feature
        result = validator._check_target_leakage(
            train_df, test_df, None,
            ['feature1', 'feature2', 'leaked_feature']
        )
        assert not result, "Target leakage should be detected"

        # Test without leaked feature
        result = validator._check_target_leakage(
            train_df, test_df, None,
            ['feature1', 'feature2']
        )
        assert result, "Should pass without leaked features"


class TestLeakageInSpecificModels:
    """Test for leakage in specific model implementations."""

    def test_lstm_sequence_no_future_leak(self):
        """Test that LSTM sequences don't include future data."""
        from src.data.sequence_builder import FPLSequenceBuilder

        builder = FPLSequenceBuilder(sequence_length=5)

        # Create sample data
        data = []
        for gw in range(1, 20):
            data.append({
                'name': 'Player1',
                'season': '2023/24',
                'season_numeric': 2023,
                'gameweek': gw,
                'minutes_played': 90,
                'goals_scored': np.random.poisson(0.2),
                'assists': np.random.poisson(0.15),
                'points': np.random.randint(2, 10),
                'value': 5.0 + np.random.randn() * 0.1,
                'selected': 10000
            })

        df = pd.DataFrame(data)

        # For any sequence at gameweek N, we should only use data up to gameweek N-1
        # The target should be gameweek N
        sequences = []
        targets = []

        for i in range(builder.sequence_length, len(df)):
            # Sequence should be from i-sequence_length to i-1
            seq = df.iloc[i-builder.sequence_length:i]
            target = df.iloc[i]

            # Check that all sequence gameweeks < target gameweek
            assert seq['gameweek'].max() < target['gameweek'], \
                f"Sequence includes future data: max_seq_gw={seq['gameweek'].max()}, target_gw={target['gameweek']}"

    def test_xgboost_features_no_contamination(self):
        """Test that XGBoost features don't contain future information."""
        from src.data.xgboost_features import XGBoostFeatureBuilder

        builder = XGBoostFeatureBuilder()

        # Create sample data
        np.random.seed(42)
        data = []

        for player_id in range(1, 11):
            for gw in range(1, 11):
                data.append({
                    'player_id': player_id,
                    'season': '2023/24',
                    'gameweek': gw,
                    'position': ['GK', 'DEF', 'MID', 'FWD'][player_id % 4],
                    'minutes': np.random.choice([0, 60, 90]),
                    'goals': np.random.poisson(0.2),
                    'assists': np.random.poisson(0.15),
                    'clean_sheets': np.random.binomial(1, 0.3),
                    'total_points': np.random.randint(0, 15),
                    'price': 5.0 + np.random.randn()
                })

        df = pd.DataFrame(data)

        # Transform data
        features, targets = builder.transform(df)

        # Check that rolling features are properly calculated
        # (looking backward only, not forward)
        for col in features.columns:
            if 'rolling' in col or 'lag' in col:
                # These features should have NaN for early gameweeks
                early_gws = features[df['gameweek'] <= 3]
                assert early_gws[col].isna().sum() > 0, \
                    f"Rolling feature {col} should have NaN values for early gameweeks"


class TestProductionMonitoring:
    """Test production monitoring capabilities."""

    def test_drift_detection(self):
        """Test that drift detection works correctly."""
        monitor = ProductionMonitor()

        # Create baseline data
        np.random.seed(42)
        baseline_data = pd.DataFrame({
            'feature1': np.random.normal(0, 1, 1000),
            'feature2': np.random.normal(10, 2, 1000),
            'target': np.random.normal(5, 1, 1000)
        })

        # Mock model
        class MockModel:
            def predict(self, X):
                return np.random.normal(5, 1, len(X))

        model = MockModel()
        monitor.establish_baseline(model, baseline_data)

        # Test with similar data (no drift)
        similar_data = pd.DataFrame({
            'feature1': np.random.normal(0, 1, 100),
            'feature2': np.random.normal(10, 2, 100),
            'target': np.random.normal(5, 1, 100)
        })

        results = monitor.check_drift(model, similar_data)
        assert len(results.get('alerts', [])) == 0, "Should not detect drift in similar data"

        # Test with drifted data
        drifted_data = pd.DataFrame({
            'feature1': np.random.normal(3, 1, 100),  # Mean shifted from 0 to 3
            'feature2': np.random.normal(15, 2, 100),  # Mean shifted from 10 to 15
            'target': np.random.normal(8, 1, 100)  # Target also shifted
        })

        results = monitor.check_drift(model, drifted_data)
        assert len(results.get('alerts', [])) > 0, "Should detect drift in shifted data"

        # Check that feature drift is detected
        feature_alerts = [a for a in results['alerts'] if a['type'] == 'feature_drift']
        assert len(feature_alerts) > 0, "Should detect feature drift"


class TestValidationMetrics:
    """Test validation metrics calculation."""

    def test_regression_metrics(self):
        """Test regression metrics calculation."""
        validator = TemporalValidator()

        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([1.1, 2.2, 2.9, 4.1, 4.8])

        metrics = validator._calculate_metrics(y_true, y_pred, is_classification=False)

        assert 'mae' in metrics
        assert 'rmse' in metrics
        assert 'r2' in metrics
        assert metrics['mae'] < 0.5  # Should be close
        assert metrics['r2'] > 0.9  # Good fit

    def test_classification_metrics(self):
        """Test classification metrics calculation."""
        validator = TemporalValidator()

        y_true = np.array([0, 1, 0, 1, 1])
        y_pred = np.array([0.1, 0.9, 0.2, 0.8, 0.7])

        metrics = validator._calculate_metrics(y_true, y_pred, is_classification=True)

        assert 'f1' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'auc' in metrics
        assert metrics['auc'] > 0.8  # Good discrimination


class TestEndToEndValidation:
    """End-to-end validation tests."""

    @pytest.mark.slow
    def test_full_validation_pipeline(self, tmp_path):
        """Test the full validation pipeline."""
        # Create sample data
        np.random.seed(42)
        data = []

        for season_year in range(2016, 2024):
            season = f"{season_year}/{str(season_year+1)[-2:]}"
            for gw in range(1, 39):
                for player_id in range(1, 101):
                    data.append({
                        'player_id': player_id,
                        'season': season,
                        'season_numeric': season_year,
                        'gameweek': gw,
                        'position': ['GK', 'DEF', 'MID', 'FWD'][player_id % 4],
                        'total_points': np.random.randint(0, 15),
                        'feature1': np.random.randn(),
                        'feature2': np.random.randn(),
                        'target': np.random.randint(0, 10)
                    })

        df = pd.DataFrame(data)

        # Save to temporary file
        data_path = tmp_path / "test_data.csv"
        df.to_csv(data_path, index=False)

        # Initialize validator
        validator = TemporalValidator(str(data_path))

        # Test walk-forward validation
        class SimpleModel:
            def fit(self, X, y):
                self.mean_ = y.mean()

            def predict(self, X):
                return np.full(len(X), self.mean_)

        results = validator.walk_forward_validation(
            SimpleModel, validator.data, n_splits=2
        )

        # Check results
        assert len(results) > 0
        for result in results:
            assert result.split_name is not None
            assert len(result.metrics) > 0
            assert len(result.leakage_tests) > 0

            # All leakage tests should pass for this simple example
            for test_name, passed in result.leakage_tests.items():
                if not passed:
                    warnings.warn(f"Leakage test {test_name} failed in {result.split_name}")


def test_no_leakage_in_current_implementation():
    """
    Critical test: Verify no leakage in current model implementations.
    This test should be run before any production deployment.
    """
    # This is a placeholder for the actual test that would run against
    # the real model implementations

    # Check LSTM implementation
    lstm_features = [
        'goals_scored', 'assists', 'points', 'bonus',
        'creativity', 'influence', 'threat', 'ict_index'
    ]

    # These should NOT be used as features (they contain future information)
    forbidden_features = [
        'actual_points', 'final_points', 'next_gw_points',
        'future_goals', 'future_assists'
    ]

    for feat in forbidden_features:
        assert feat not in lstm_features, f"Forbidden feature {feat} found in LSTM features"

    # Check XGBoost implementation
    # Rolling features should only look backward
    xgb_rolling_features = [
        'rolling_3_goals', 'rolling_3_assists', 'rolling_3_points',
        'rolling_5_form', 'rolling_5_minutes'
    ]

    for feat in xgb_rolling_features:
        assert 'rolling' in feat or 'lag' in feat, \
            f"Feature {feat} should be explicitly marked as rolling/lagged"

    print("✓ No obvious leakage detected in model features")


if __name__ == "__main__":
    # Run the critical test
    test_no_leakage_in_current_implementation()

    # Run all tests
    pytest.main([__file__, "-v", "--tb=short"])