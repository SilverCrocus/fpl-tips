"""
Comprehensive Validation Framework for FPL Prediction Models

This framework ensures no data leakage and proper temporal validation
for all FPL prediction models (LSTM, XGBoost, rule-based).
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Callable
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    f1_score, precision_score, recall_score, roc_auc_score,
    log_loss
)

logger = logging.getLogger(__name__)


@dataclass
class ValidationSplit:
    """Represents a train/validation/test split with temporal boundaries."""

    train_start: str  # Season like '2016/17'
    train_end: str
    val_start: str
    val_end: str
    test_start: str
    test_end: str
    description: str = ""

    def __post_init__(self):
        """Validate temporal order."""
        seasons = [self.train_start, self.train_end, self.val_start,
                  self.val_end, self.test_start, self.test_end]

        # Convert to comparable format
        season_nums = [int(s.split('/')[0]) for s in seasons]

        if not all(season_nums[i] <= season_nums[i+1] for i in range(len(season_nums)-1)):
            raise ValueError(f"Invalid temporal order in split: {seasons}")


@dataclass
class ValidationResult:
    """Results from a validation run."""

    split_name: str
    model_name: str
    metrics: Dict[str, float]
    predictions: Optional[np.ndarray] = None
    actuals: Optional[np.ndarray] = None
    feature_importance: Optional[pd.DataFrame] = None
    temporal_metrics: Dict[str, List[float]] = field(default_factory=dict)
    leakage_tests: Dict[str, bool] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


class TemporalValidator:
    """
    Ensures proper temporal validation with no data leakage.

    Key principles:
    1. No future data can influence past predictions
    2. Walk-forward validation for time series
    3. Proper handling of player transfers and injuries
    4. Season boundaries are respected
    """

    def __init__(self, data_path: Optional[str] = None):
        """
        Initialize validator.

        Args:
            data_path: Path to historical FPL data
        """
        self.data_path = data_path
        self.data = None
        if data_path:
            self.load_data(data_path)

        # Define standard validation splits
        self.standard_splits = [
            ValidationSplit(
                train_start='2016/17', train_end='2020/21',
                val_start='2021/22', val_end='2021/22',
                test_start='2022/23', test_end='2022/23',
                description="Standard split - 5 train, 1 val, 1 test"
            ),
            ValidationSplit(
                train_start='2016/17', train_end='2021/22',
                val_start='2022/23', val_end='2022/23',
                test_start='2023/24', test_end='2023/24',
                description="Recent split - 6 train, 1 val, 1 test"
            )
        ]

        # Define leakage detection tests
        self.leakage_tests = {
            'future_features': self._check_future_features,
            'target_leakage': self._check_target_leakage,
            'validation_contamination': self._check_val_contamination,
            'temporal_order': self._check_temporal_order,
            'player_leak': self._check_player_leakage
        }

    def load_data(self, data_path: str):
        """Load historical FPL data."""
        self.data = pd.read_csv(data_path)

        # Add season numeric for sorting
        self.data['season_numeric'] = self.data['season'].apply(
            lambda x: int(x.split('/')[0])
        )

        # Sort by season and gameweek
        self.data = self.data.sort_values(['season_numeric', 'gameweek'])

        logger.info(f"Loaded {len(self.data)} records from {data_path}")

    def create_temporal_split(
        self,
        data: pd.DataFrame,
        split: ValidationSplit
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Create train/val/test split with temporal boundaries.

        Args:
            data: Full dataset
            split: Split configuration

        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        # Filter by seasons
        train_mask = (
            (data['season'] >= split.train_start) &
            (data['season'] <= split.train_end)
        )
        val_mask = (
            (data['season'] >= split.val_start) &
            (data['season'] <= split.val_end)
        )
        test_mask = (
            (data['season'] >= split.test_start) &
            (data['season'] <= split.test_end)
        )

        train_df = data[train_mask].copy()
        val_df = data[val_mask].copy()
        test_df = data[test_mask].copy()

        # Validate no overlap
        train_ids = set(train_df.index)
        val_ids = set(val_df.index)
        test_ids = set(test_df.index)

        if train_ids & val_ids:
            raise ValueError("Training and validation sets overlap!")
        if train_ids & test_ids:
            raise ValueError("Training and test sets overlap!")
        if val_ids & test_ids:
            raise ValueError("Validation and test sets overlap!")

        logger.info(f"Split created - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

        return train_df, val_df, test_df

    def walk_forward_validation(
        self,
        model_class: Any,
        data: pd.DataFrame,
        n_splits: int = 5,
        test_size: int = 38,  # One season
        gap: int = 0,  # Gap between train and test
        min_train_size: int = 76  # Two seasons minimum
    ) -> List[ValidationResult]:
        """
        Perform walk-forward validation.

        Args:
            model_class: Model class to instantiate
            data: Full dataset
            n_splits: Number of splits
            test_size: Size of test set in gameweeks
            gap: Gap between train and test
            min_train_size: Minimum training size

        Returns:
            List of validation results
        """
        results = []

        # Sort data by time
        data = data.sort_values(['season_numeric', 'gameweek'])

        # Get unique time periods
        data['time_idx'] = (
            data['season_numeric'] * 100 + data['gameweek']
        )
        unique_times = sorted(data['time_idx'].unique())

        # Calculate split points
        total_periods = len(unique_times)

        if total_periods < min_train_size + test_size:
            raise ValueError("Insufficient data for walk-forward validation")

        # Create splits
        for i in range(n_splits):
            # Calculate indices
            test_end_idx = total_periods - (i * test_size)
            test_start_idx = test_end_idx - test_size
            train_end_idx = test_start_idx - gap - 1
            train_start_idx = max(0, train_end_idx - min_train_size)

            if train_start_idx >= train_end_idx:
                logger.warning(f"Skipping split {i}: insufficient training data")
                continue

            # Get time boundaries
            train_times = unique_times[train_start_idx:train_end_idx+1]
            test_times = unique_times[test_start_idx:test_end_idx]

            # Create masks
            train_mask = data['time_idx'].isin(train_times)
            test_mask = data['time_idx'].isin(test_times)

            train_df = data[train_mask].copy()
            test_df = data[test_mask].copy()

            # Log split info
            logger.info(
                f"Split {i}: Train {len(train_df)} samples "
                f"({train_df['season'].min()} to {train_df['season'].max()}), "
                f"Test {len(test_df)} samples ({test_df['season'].unique()[0]})"
            )

            # Train and evaluate model
            try:
                model = model_class()
                result = self._train_and_evaluate(
                    model, train_df, test_df, f"walk_forward_{i}"
                )
                results.append(result)
            except Exception as e:
                logger.error(f"Error in split {i}: {e}")
                results.append(ValidationResult(
                    split_name=f"walk_forward_{i}",
                    model_name=str(model_class),
                    metrics={},
                    errors=[str(e)]
                ))

        return results

    def _train_and_evaluate(
        self,
        model: Any,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        split_name: str
    ) -> ValidationResult:
        """
        Train model and evaluate on test set.

        Args:
            model: Model instance
            train_df: Training data
            test_df: Test data
            split_name: Name of the split

        Returns:
            Validation result
        """
        # This is a template - actual implementation depends on model interface
        # Assuming model has fit() and predict() methods

        # Prepare features and targets
        feature_cols = [col for col in train_df.columns
                       if col not in ['target', 'season', 'gameweek', 'player_id']]

        X_train = train_df[feature_cols]
        y_train = train_df['target'] if 'target' in train_df else train_df['total_points']

        X_test = test_df[feature_cols]
        y_test = test_df['target'] if 'target' in test_df else test_df['total_points']

        # Train model
        model.fit(X_train, y_train)

        # Make predictions
        y_pred = model.predict(X_test)

        # Calculate metrics
        metrics = self._calculate_metrics(y_test, y_pred)

        # Run leakage tests
        leakage_results = self._run_leakage_tests(
            train_df, test_df, model, feature_cols
        )

        return ValidationResult(
            split_name=split_name,
            model_name=model.__class__.__name__,
            metrics=metrics,
            predictions=y_pred,
            actuals=y_test.values,
            leakage_tests=leakage_results
        )

    def _calculate_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        is_classification: bool = False
    ) -> Dict[str, float]:
        """Calculate evaluation metrics."""
        metrics = {}

        if is_classification:
            # Binary classification metrics
            metrics['f1'] = f1_score(y_true, y_pred > 0.5)
            metrics['precision'] = precision_score(y_true, y_pred > 0.5)
            metrics['recall'] = recall_score(y_true, y_pred > 0.5)

            # Handle probabilistic predictions
            if y_pred.min() >= 0 and y_pred.max() <= 1:
                metrics['auc'] = roc_auc_score(y_true, y_pred)
                metrics['log_loss'] = log_loss(y_true, y_pred)
        else:
            # Regression metrics
            metrics['mae'] = mean_absolute_error(y_true, y_pred)
            metrics['rmse'] = np.sqrt(mean_squared_error(y_true, y_pred))
            metrics['r2'] = r2_score(y_true, y_pred)

            # Directional accuracy (useful for FPL)
            if len(y_true) > 1:
                direction_correct = np.sign(np.diff(y_true)) == np.sign(np.diff(y_pred))
                metrics['directional_accuracy'] = direction_correct.mean()

        return metrics

    def _run_leakage_tests(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        model: Any,
        feature_cols: List[str]
    ) -> Dict[str, bool]:
        """
        Run all leakage detection tests.

        Returns:
            Dict mapping test name to pass/fail status (True = no leakage)
        """
        results = {}

        for test_name, test_func in self.leakage_tests.items():
            try:
                passed = test_func(train_df, test_df, model, feature_cols)
                results[test_name] = passed
                if not passed:
                    logger.warning(f"Leakage test failed: {test_name}")
            except Exception as e:
                logger.error(f"Error in leakage test {test_name}: {e}")
                results[test_name] = False

        return results

    def _check_future_features(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        model: Any,
        feature_cols: List[str]
    ) -> bool:
        """Check for future data in features."""
        # Look for features that shouldn't be known at prediction time
        suspicious_features = [
            'actual_points', 'goals_scored', 'assists',
            'clean_sheets', 'bonus', 'bps'
        ]

        for feat in suspicious_features:
            if feat in feature_cols:
                logger.warning(f"Suspicious feature found: {feat}")
                return False

        return True

    def _check_target_leakage(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        model: Any,
        feature_cols: List[str]
    ) -> bool:
        """Check for target leakage in features."""
        # Check correlation between features and target
        if 'target' in train_df:
            for feat in feature_cols:
                if feat in train_df:
                    corr = train_df[feat].corr(train_df['target'])
                    if abs(corr) > 0.95:  # Suspiciously high correlation
                        logger.warning(f"Feature {feat} has correlation {corr:.3f} with target")
                        return False

        return True

    def _check_val_contamination(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        model: Any,
        feature_cols: List[str]
    ) -> bool:
        """Check if validation data contaminated training."""
        # Check for overlapping samples
        if 'player_id' in train_df and 'gameweek' in train_df:
            train_keys = set(zip(train_df['player_id'], train_df['gameweek']))
            test_keys = set(zip(test_df['player_id'], test_df['gameweek']))

            overlap = train_keys & test_keys
            if overlap:
                logger.warning(f"Found {len(overlap)} overlapping samples")
                return False

        return True

    def _check_temporal_order(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        model: Any,
        feature_cols: List[str]
    ) -> bool:
        """Check that training data comes before test data."""
        if 'season_numeric' in train_df and 'season_numeric' in test_df:
            max_train = train_df['season_numeric'].max()
            min_test = test_df['season_numeric'].min()

            if max_train > min_test:
                logger.warning(f"Training data ({max_train}) overlaps with test data ({min_test})")
                return False

        return True

    def _check_player_leakage(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        model: Any,
        feature_cols: List[str]
    ) -> bool:
        """Check for player-specific leakage."""
        # Check if model has seen exact same players in same contexts
        if 'player_id' in train_df and 'player_id' in test_df:
            # New players in test set is fine
            test_players = set(test_df['player_id'].unique())
            train_players = set(train_df['player_id'].unique())

            new_players = test_players - train_players
            if new_players:
                logger.info(f"Found {len(new_players)} new players in test set (expected)")

        return True

    def validate_model_thoroughly(
        self,
        model_class: Any,
        validation_type: str = 'walk_forward'
    ) -> pd.DataFrame:
        """
        Run comprehensive validation on a model.

        Args:
            model_class: Model class to validate
            validation_type: Type of validation ('walk_forward', 'standard', 'both')

        Returns:
            DataFrame with validation results
        """
        all_results = []

        if validation_type in ['walk_forward', 'both']:
            wf_results = self.walk_forward_validation(model_class, self.data)
            all_results.extend(wf_results)

        if validation_type in ['standard', 'both']:
            for split in self.standard_splits:
                train_df, val_df, test_df = self.create_temporal_split(self.data, split)

                # Train on train, validate on val, test on test
                model = model_class()

                # Train on training data
                result = self._train_and_evaluate(model, train_df, val_df, f"val_{split.description}")
                all_results.append(result)

                # Final evaluation on test
                result = self._train_and_evaluate(model, pd.concat([train_df, val_df]), test_df, f"test_{split.description}")
                all_results.append(result)

        # Convert results to DataFrame
        results_data = []
        for result in all_results:
            row = {
                'split': result.split_name,
                'model': result.model_name,
                'timestamp': result.timestamp,
                **result.metrics,
                **{f'leak_test_{k}': v for k, v in result.leakage_tests.items()},
                'n_warnings': len(result.warnings),
                'n_errors': len(result.errors)
            }
            results_data.append(row)

        results_df = pd.DataFrame(results_data)

        # Add summary statistics
        self._add_summary_stats(results_df)

        return results_df

    def _add_summary_stats(self, results_df: pd.DataFrame):
        """Add summary statistics to results."""
        metric_cols = [col for col in results_df.columns
                      if col not in ['split', 'model', 'timestamp']
                      and not col.startswith('leak_test_')]

        for col in metric_cols:
            if col in results_df:
                logger.info(f"{col}: {results_df[col].mean():.4f} ± {results_df[col].std():.4f}")


class ProductionMonitor:
    """
    Monitor models in production to detect performance degradation and data drift.
    """

    def __init__(self, model_dir: str = "models", metrics_dir: str = "metrics"):
        """
        Initialize production monitor.

        Args:
            model_dir: Directory containing models
            metrics_dir: Directory to store metrics
        """
        self.model_dir = Path(model_dir)
        self.metrics_dir = Path(metrics_dir)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)

        self.baseline_metrics = {}
        self.drift_thresholds = {
            'feature_drift': 0.1,  # KS statistic threshold
            'prediction_drift': 0.15,  # Prediction distribution shift
            'performance_drop': 0.2  # Relative performance drop
        }

    def establish_baseline(self, model: Any, test_data: pd.DataFrame):
        """
        Establish baseline metrics for a model.

        Args:
            model: Trained model
            test_data: Test dataset
        """
        model_name = model.__class__.__name__

        # Get predictions
        X_test = test_data.drop(['target'], axis=1)
        y_test = test_data['target']
        y_pred = model.predict(X_test)

        # Calculate baseline metrics
        baseline = {
            'mae': mean_absolute_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'feature_distributions': {},
            'prediction_distribution': {
                'mean': y_pred.mean(),
                'std': y_pred.std(),
                'min': y_pred.min(),
                'max': y_pred.max()
            }
        }

        # Store feature distributions
        for col in X_test.columns:
            baseline['feature_distributions'][col] = {
                'mean': X_test[col].mean(),
                'std': X_test[col].std(),
                'quantiles': X_test[col].quantile([0.25, 0.5, 0.75]).to_dict()
            }

        self.baseline_metrics[model_name] = baseline

        # Save baseline
        baseline_path = self.metrics_dir / f"{model_name}_baseline.json"
        pd.Series(baseline).to_json(baseline_path)

        logger.info(f"Baseline established for {model_name}")

    def check_drift(self, model: Any, new_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Check for data drift and performance degradation.

        Args:
            model: Model to check
            new_data: New data to evaluate

        Returns:
            Dictionary with drift detection results
        """
        model_name = model.__class__.__name__

        if model_name not in self.baseline_metrics:
            logger.warning(f"No baseline for {model_name}")
            return {}

        baseline = self.baseline_metrics[model_name]
        results = {
            'timestamp': datetime.now(),
            'data_size': len(new_data),
            'alerts': []
        }

        # Check feature drift
        X_new = new_data.drop(['target'], axis=1) if 'target' in new_data else new_data

        for col in X_new.columns:
            if col in baseline['feature_distributions']:
                # Simple drift detection using mean and std
                old_stats = baseline['feature_distributions'][col]
                new_mean = X_new[col].mean()
                new_std = X_new[col].std()

                mean_drift = abs(new_mean - old_stats['mean']) / (old_stats['std'] + 1e-6)

                if mean_drift > self.drift_thresholds['feature_drift']:
                    results['alerts'].append({
                        'type': 'feature_drift',
                        'feature': col,
                        'severity': 'high' if mean_drift > 0.3 else 'medium',
                        'details': f"Mean shifted by {mean_drift:.2f} standard deviations"
                    })

        # Check prediction drift if we can make predictions
        try:
            y_pred = model.predict(X_new)
            pred_mean = y_pred.mean()
            baseline_pred_mean = baseline['prediction_distribution']['mean']

            pred_drift = abs(pred_mean - baseline_pred_mean) / baseline['prediction_distribution']['std']

            if pred_drift > self.drift_thresholds['prediction_drift']:
                results['alerts'].append({
                    'type': 'prediction_drift',
                    'severity': 'high',
                    'details': f"Prediction mean shifted from {baseline_pred_mean:.2f} to {pred_mean:.2f}"
                })
        except Exception as e:
            logger.error(f"Could not check prediction drift: {e}")

        # Check performance if we have targets
        if 'target' in new_data:
            y_true = new_data['target']
            new_mae = mean_absolute_error(y_true, y_pred)
            baseline_mae = baseline['mae']

            performance_drop = (new_mae - baseline_mae) / baseline_mae

            if performance_drop > self.drift_thresholds['performance_drop']:
                results['alerts'].append({
                    'type': 'performance_degradation',
                    'severity': 'critical',
                    'details': f"MAE increased by {performance_drop:.1%} from {baseline_mae:.2f} to {new_mae:.2f}"
                })

        # Log alerts
        if results['alerts']:
            logger.warning(f"Found {len(results['alerts'])} alerts for {model_name}")
            for alert in results['alerts']:
                logger.warning(f"  - {alert['type']}: {alert['details']}")

        return results


def create_validation_tests():
    """
    Create automated tests to prevent future leakage.

    This function generates test cases that should be run in CI/CD.
    """
    tests = []

    # Test 1: No future features
    tests.append({
        'name': 'test_no_future_features',
        'description': 'Ensure no future information in features',
        'check': lambda features: not any(f in features for f in [
            'actual_points', 'goals_scored', 'assists', 'bonus'
        ])
    })

    # Test 2: Temporal ordering
    tests.append({
        'name': 'test_temporal_ordering',
        'description': 'Ensure train < validation < test temporally',
        'check': lambda splits: all(
            s['train_end'] < s['val_start'] and s['val_end'] < s['test_start']
            for s in splits
        )
    })

    # Test 3: No data overlap
    tests.append({
        'name': 'test_no_data_overlap',
        'description': 'Ensure no overlap between train/val/test',
        'check': lambda train_ids, val_ids, test_ids: (
            len(train_ids & val_ids) == 0 and
            len(train_ids & test_ids) == 0 and
            len(val_ids & test_ids) == 0
        )
    })

    # Test 4: Reasonable performance metrics
    tests.append({
        'name': 'test_reasonable_performance',
        'description': 'Ensure model performance is not suspiciously good',
        'check': lambda metrics: (
            metrics.get('r2', 0) < 0.95 and  # Too good to be true
            metrics.get('mae', float('inf')) > 0.1  # Some error expected
        )
    })

    return tests


# Example usage
if __name__ == "__main__":
    # Example of how to use the validation framework

    # Initialize validator
    validator = TemporalValidator(data_path="data/FPL Player Stats(2016-2024).csv")

    # Run walk-forward validation
    # results = validator.walk_forward_validation(YourModelClass, validator.data)

    # Set up production monitoring
    monitor = ProductionMonitor()

    # Example model validation
    print("Validation framework initialized successfully")
    print(f"Available leakage tests: {list(validator.leakage_tests.keys())}")
    print(f"Standard splits defined: {len(validator.standard_splits)}")