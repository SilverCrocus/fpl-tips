#!/usr/bin/env python3
"""Train XGBoost models for FPL player performance prediction."""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
import json
from typing import Dict, Tuple, List
import click

from src.data.xgboost_features import XGBoostFeatureBuilder
from src.models.xgboost_predictor import XGBoostPredictor

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class XGBoostTrainer:
    """Training pipeline for XGBoost FPL models."""

    def __init__(self, data_path: str, model_dir: str = "models/xgboost"):
        """
        Initialize trainer.

        Args:
            data_path: Path to FPL data CSV
            model_dir: Directory to save trained models
        """
        self.data_path = Path(data_path)
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)

        self.feature_builder = XGBoostFeatureBuilder()
        self.predictor = XGBoostPredictor()

        # Train/val/test split seasons
        self.train_seasons = ['2016/17', '2017/18', '2018/19', '2019/20', '2020/21', '2021/22']
        self.val_season = '2022/23'
        self.test_season = '2023/24'

    def load_data(self) -> pd.DataFrame:
        """Load FPL data from CSV."""
        logger.info(f"Loading data from {self.data_path}")

        # Check if file exists
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.data_path}")

        # Load data
        df = pd.read_csv(self.data_path)
        logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns")

        # Handle column name differences in historical data
        column_mapping = {
            'element': 'player_id',
            'points': 'total_points',
            'minutes_played': 'minutes',
            'goals_scored': 'goals',
            'round': 'gameweek'  # In case it's named 'round' instead of 'gameweek'
        }

        # Rename columns if they exist
        for old_name, new_name in column_mapping.items():
            if old_name in df.columns and new_name not in df.columns:
                df[new_name] = df[old_name]

        # Basic data validation
        required_cols = ['player_id', 'season', 'gameweek', 'position', 'total_points']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        return df

    def prepare_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        Prepare data for XGBoost training.

        Args:
            df: Raw FPL data

        Returns:
            Tuple of (features DataFrame, targets dictionary)
        """
        logger.info("Preparing data for XGBoost...")

        # Remove rows with insufficient history (need at least 3 games for rolling features)
        df = df.sort_values(['player_id', 'season', 'gameweek'])

        # Create features and targets
        features, targets = self.feature_builder.transform(df)

        # Remove rows with NaN in features (from rolling calculations)
        valid_idx = ~features.isnull().any(axis=1)
        features = features[valid_idx]
        targets = {k: v[valid_idx] for k, v in targets.items()}

        logger.info(f"Prepared {len(features)} samples with {len(features.columns)} features")
        return features, targets

    def split_data(
        self,
        features: pd.DataFrame,
        targets: Dict
    ) -> Dict[str, Dict]:
        """
        Split data into train/validation/test sets.

        Args:
            features: Feature DataFrame
            targets: Dictionary of target variables

        Returns:
            Dictionary with train/val/test splits
        """
        logger.info("Splitting data by season...")

        # Split by season
        train_mask = features['season'].isin(self.train_seasons)
        val_mask = features['season'] == self.val_season
        test_mask = features['season'] == self.test_season

        # Get feature columns (exclude metadata)
        feature_cols = [col for col in features.columns
                       if col not in ['player_id', 'gameweek', 'season', 'position']]

        splits = {
            'train': {
                'X': features.loc[train_mask, feature_cols],
                'y': {k: v[train_mask] for k, v in targets.items()},
                'metadata': features.loc[train_mask, ['player_id', 'gameweek', 'season', 'position']]
            },
            'val': {
                'X': features.loc[val_mask, feature_cols],
                'y': {k: v[val_mask] for k, v in targets.items()},
                'metadata': features.loc[val_mask, ['player_id', 'gameweek', 'season', 'position']]
            },
            'test': {
                'X': features.loc[test_mask, feature_cols],
                'y': {k: v[test_mask] for k, v in targets.items()},
                'metadata': features.loc[test_mask, ['player_id', 'gameweek', 'season', 'position']]
            }
        }

        # Log split sizes
        for split_name, split_data in splits.items():
            logger.info(f"{split_name}: {len(split_data['X'])} samples")

        # Store feature columns in predictor
        self.predictor.feature_columns = feature_cols

        return splits

    def train_position_models(
        self,
        splits: Dict,
        positions: List[str] = ['MID', 'FWD'],
        target_names: List[str] = ['has_return', 'will_score']
    ) -> Dict:
        """
        Train position-specific models.

        Args:
            splits: Data splits
            positions: Positions to train models for
            target_names: Targets to predict

        Returns:
            Dictionary of training results
        """
        results = {}

        for position in positions:
            logger.info(f"\n{'='*60}")
            logger.info(f"Training models for {position}")
            logger.info(f"{'='*60}")

            # Filter data for position
            pos_mask_train = splits['train']['metadata']['position'] == position
            pos_mask_val = splits['val']['metadata']['position'] == position

            X_train = splits['train']['X'][pos_mask_train]
            X_val = splits['val']['X'][pos_mask_val]

            position_results = {}

            for target_name in target_names:
                if target_name not in splits['train']['y']:
                    logger.warning(f"Target {target_name} not found, skipping...")
                    continue

                y_train = splits['train']['y'][target_name][pos_mask_train]
                y_val = splits['val']['y'][target_name][pos_mask_val]

                # Skip if target has no positive samples
                if y_train.sum() == 0:
                    logger.warning(f"No positive samples for {position} - {target_name}, skipping...")
                    continue

                logger.info(f"\nTraining {position} model for {target_name}...")
                logger.info(f"Training samples: {len(X_train)} ({y_train.sum()} positive)")
                logger.info(f"Validation samples: {len(X_val)} ({y_val.sum()} positive)")

                # Train model
                result = self.predictor.train_position_model(
                    X_train, y_train,
                    X_val, y_val,
                    position=position,
                    target_name=target_name
                )

                position_results[target_name] = result

                # Log top features
                logger.info(f"\nTop 5 features for {position} - {target_name}:")
                top_features = result['feature_importance'].head(5)
                for _, row in top_features.iterrows():
                    logger.info(f"  {row['feature']}: {row['importance']:.4f}")

            results[position] = position_results

        return results

    def train_all_positions(
        self,
        splits: Dict,
        focus_positions: List[str] = None
    ) -> Dict:
        """
        Train models for all positions with appropriate targets.

        Args:
            splits: Data splits
            focus_positions: Specific positions to train (default: MID, FWD first)

        Returns:
            Dictionary of training results
        """
        if focus_positions is None:
            # Train all positions including GK and DEF with proper handling for sparse data
            focus_positions = ['GK', 'DEF', 'MID', 'FWD']

        # Position-specific targets
        position_targets = {
            'MID': ['has_return', 'will_score', 'will_assist'],
            'FWD': ['has_return', 'will_score', 'is_haul'],
            'DEF': ['has_return', 'clean_sheet'],
            'GK': ['has_return', 'clean_sheet']
        }

        all_results = {}

        for position in focus_positions:
            targets = position_targets.get(position, ['has_return'])
            results = self.train_position_models(splits, [position], targets)
            all_results.update(results)

        return all_results

    def evaluate_on_test(self, splits: Dict) -> Dict:
        """
        Evaluate models on test set.

        Args:
            splits: Data splits

        Returns:
            Test set metrics
        """
        logger.info("\n" + "="*60)
        logger.info("Evaluating on test set (2023/24 season)")
        logger.info("="*60)

        test_results = {}

        for model_key in self.predictor.models.keys():
            # Parse model key - position is first part, rest is target name
            parts = model_key.split('_')
            position = parts[0]  # First part is always the position
            target_name = '_'.join(parts[1:])  # Rest is the target name

            # Get test data for position
            pos_mask = splits['test']['metadata']['position'] == position
            X_test = splits['test']['X'][pos_mask]
            y_test = splits['test']['y'][target_name][pos_mask]

            if len(X_test) == 0 or y_test.sum() == 0:
                continue

            # Make predictions
            y_pred = self.predictor.predict(X_test, position, target_name)
            y_pred_proba = self.predictor.predict_proba(X_test, position, target_name)

            # Calculate metrics
            from sklearn.metrics import f1_score, precision_score, recall_score, log_loss

            metrics = {
                'f1_score': f1_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred, zero_division=0),
                'recall': recall_score(y_test, y_pred, zero_division=0),
                'log_loss': log_loss(y_test, y_pred_proba),
                'n_samples': len(y_test),
                'n_positive': y_test.sum()
            }

            test_results[model_key] = metrics

            logger.info(f"\n{model_key}:")
            logger.info(f"  F1 Score: {metrics['f1_score']:.3f}")
            logger.info(f"  Precision: {metrics['precision']:.3f}")
            logger.info(f"  Recall: {metrics['recall']:.3f}")
            logger.info(f"  Samples: {metrics['n_samples']} ({metrics['n_positive']} positive)")

        return test_results

    def save_results(self, results: Dict, test_results: Dict):
        """
        Save training results and models.

        Args:
            results: Training results
            test_results: Test set evaluation results
        """
        # Save models
        self.predictor.save_models(str(self.model_dir))

        # Save training results
        results_path = self.model_dir / "training_results.json"
        with open(results_path, 'w') as f:
            # Convert numpy types to native Python types for JSON serialization
            json_results = {
                'training': self._convert_to_json_serializable(results),
                'test': self._convert_to_json_serializable(test_results),
                'config': self._convert_to_json_serializable({
                    'train_seasons': self.train_seasons,
                    'val_season': self.val_season,
                    'test_season': self.test_season,
                    'model_params': self.predictor.model_params
                })
            }
            json.dump(json_results, f, indent=2)

        logger.info(f"\nModels saved to {self.model_dir}")
        logger.info(f"Results saved to {results_path}")

    def _convert_to_json_serializable(self, obj):
        """Convert numpy types to native Python types for JSON serialization."""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: self._convert_to_json_serializable(v) for k, v in obj.items()
                   if k not in ['model', 'feature_importance']}  # Skip non-serializable
        elif isinstance(obj, list):
            return [self._convert_to_json_serializable(item) for item in obj]
        else:
            return obj

    def run(self, positions: List[str] = None):
        """
        Run complete training pipeline.

        Args:
            positions: Positions to train (default: MID, FWD)
        """
        logger.info("Starting XGBoost training pipeline...")

        # Load and prepare data
        df = self.load_data()
        features, targets = self.prepare_data(df)

        # Split data
        splits = self.split_data(features, targets)

        # Train models
        results = self.train_all_positions(splits, positions)

        # Evaluate on test set
        test_results = self.evaluate_on_test(splits)

        # Save everything
        self.save_results(results, test_results)

        logger.info("\n" + "="*60)
        logger.info("Training complete!")
        logger.info("="*60)

        return results, test_results


@click.command()
@click.option(
    '--data-path',
    default='data/FPL Player Stats(2016-2024).csv',
    help='Path to FPL data CSV'
)
@click.option(
    '--model-dir',
    default='models/xgboost',
    help='Directory to save models'
)
@click.option(
    '--positions',
    multiple=True,
    default=['GK', 'DEF', 'MID', 'FWD'],
    help='Positions to train (can specify multiple)'
)
def main(data_path: str, model_dir: str, positions: Tuple[str]):
    """Train XGBoost models for FPL prediction."""
    trainer = XGBoostTrainer(data_path, model_dir)
    trainer.run(list(positions))


if __name__ == "__main__":
    main()