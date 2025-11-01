"""
Training pipeline for LSTM models.
Trains position-specific models on historical FPL data.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List
import numpy as np
import torch

from src.data.sequence_builder import FPLSequenceBuilder
from src.models.lstm_predictor import LSTMPredictor, PositionSpecificLSTM

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class LSTMTrainer:
    """Training pipeline for LSTM models."""

    def __init__(
        self,
        data_path: str = "data/FPL Player Stats(2016-2024).csv",
        model_dir: str = "models/lstm",
        sequence_length: int = 5,
        device: str = None
    ):
        """
        Initialize trainer.

        Args:
            data_path: Path to historical CSV data
            model_dir: Directory to save trained models
            sequence_length: Length of input sequences
            device: Device to train on (auto-detect if None)
        """
        self.data_path = data_path
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)

        self.sequence_builder = FPLSequenceBuilder(
            sequence_length=sequence_length
        )

        # Auto-detect device
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device

        logger.info(f"Using device: {self.device}")

    def validate_data(self, X: np.ndarray, y: np.ndarray, metadata: List[Dict], split_name: str) -> bool:
        """
        Validate data for contamination and other issues.

        Args:
            X: Input sequences
            y: Target values
            metadata: Metadata for each sample
            split_name: Name of the data split (train/val/test)

        Returns:
            True if validation passes

        Raises:
            ValueError if validation fails
        """
        issues = []

        # Check target ranges
        if len(y) > 0:
            # Check for contamination values
            if (y < -1).any() or (y > 3).any():
                contaminated_indices = np.where((y < -1) | (y > 3))[0]
                contaminated_positions = [metadata[i]['position'] for i in contaminated_indices[:5]]
                issues.append(
                    f"{split_name}: Found {len(contaminated_indices)} contaminated targets "
                    f"(values < -1 or > 3). Sample positions: {contaminated_positions}"
                )

            # Check each component's valid range
            if (y[:, 0] < 0).any() or (y[:, 0] > 2).any():  # xG
                issues.append(f"{split_name}: xG values out of range [0, 2]")

            if (y[:, 1] < 0).any() or (y[:, 1] > 1).any():  # xA
                issues.append(f"{split_name}: xA values out of range [0, 1]")

            if (y[:, 2] < 0).any() or (y[:, 2] > 1).any():  # xCS
                issues.append(f"{split_name}: xCS values out of range [0, 1]")

            if (y[:, 3] < 0).any() or (y[:, 3] > 1).any():  # minutes
                issues.append(f"{split_name}: minutes values out of range [0, 1]")

        # Check for NaN/Inf in features
        if np.isnan(X).any() or np.isinf(X).any():
            nan_count = np.isnan(X).sum()
            inf_count = np.isinf(X).sum()
            issues.append(f"{split_name}: Found {nan_count} NaN and {inf_count} Inf in features")

        # Check position-specific statistics
        positions = [m['position'] for m in metadata]
        for pos in ['GK', 'DEF', 'MID', 'FWD']:
            pos_mask = np.array([p == pos for p in positions])
            if pos_mask.sum() > 0:
                pos_y = y[pos_mask]

                # Log position-specific stats
                logger.info(f"{split_name} - {pos}: {pos_mask.sum()} samples")
                logger.info(f"  xG range: [{pos_y[:, 0].min():.3f}, {pos_y[:, 0].max():.3f}]")
                logger.info(f"  xA range: [{pos_y[:, 1].min():.3f}, {pos_y[:, 1].max():.3f}]")
                logger.info(f"  xCS range: [{pos_y[:, 2].min():.3f}, {pos_y[:, 2].max():.3f}]")
                logger.info(f"  minutes range: [{pos_y[:, 3].min():.3f}, {pos_y[:, 3].max():.3f}]")

                # Check for clean sheet rate in defensive positions
                if pos in ['GK', 'DEF']:
                    cs_rate = pos_y[:, 2].mean()
                    if cs_rate < 0.05 or cs_rate > 0.5:
                        logger.warning(
                            f"{split_name} - {pos}: Unusual CS rate {cs_rate:.2%} "
                            f"(expected 5-50%)"
                        )

        if issues:
            error_msg = f"Data validation failed:\n" + "\n".join(issues)
            logger.error(error_msg)
            raise ValueError(error_msg)

        logger.info(f"{split_name} data validation passed!")
        return True

    def prepare_data(self, validate: bool = True) -> Dict:
        """
        Prepare training data with proper splits.

        Args:
            validate: Whether to validate data for contamination

        Returns:
            Dictionary with train/val/test data
        """
        logger.info("Preparing training data...")

        # Define seasons for splits
        train_seasons = [
            '2016/17', '2017/18', '2018/19',
            '2019/20', '2020/21', '2021/22'
        ]
        val_season = '2022/23'
        test_season = '2023/24'

        # Create sequences
        data = self.sequence_builder.prepare_training_data(
            csv_path=self.data_path,
            train_seasons=train_seasons,
            val_season=val_season,
            test_season=test_season
        )

        # Validate data if requested
        if validate and len(data['X_train']) > 0:
            logger.info("\nValidating data quality...")
            self.validate_data(data['X_train'], data['y_train'],
                              data['meta_train'], 'Training')
            self.validate_data(data['X_val'], data['y_val'],
                              data['meta_val'], 'Validation')
            self.validate_data(data['X_test'], data['y_test'],
                              data['meta_test'], 'Test')

        # Log data statistics
        self._log_data_stats(data)

        return data

    def _log_data_stats(self, data: Dict):
        """Log statistics about the prepared data."""
        logger.info("Data statistics:")
        logger.info(f"  Training samples: {len(data['X_train'])}")
        logger.info(f"  Validation samples: {len(data['X_val'])}")
        logger.info(f"  Test samples: {len(data['X_test'])}")

        # Position distribution in training
        if data['meta_train']:
            positions = [m['position'] for m in data['meta_train']]
            for pos in ['GK', 'DEF', 'MID', 'FWD']:
                count = positions.count(pos)
                pct = count / len(positions) * 100
                logger.info(f"  Training {pos}: {count} ({pct:.1f}%)")

    def train_single_model(self, data: Dict) -> Dict:
        """
        Train a single LSTM model on all positions.

        Args:
            data: Prepared data dictionary

        Returns:
            Training results
        """
        logger.info("Training single LSTM model...")

        # Create predictor
        predictor = LSTMPredictor(device=self.device)

        # Train model
        history = predictor.train_model(
            X_train=data['X_train'],
            y_train=data['y_train'],
            X_val=data['X_val'],
            y_val=data['y_val'],
            epochs=100,
            batch_size=32,
            learning_rate=0.0001,  # Reduced for stability
            patience=10,
            save_path=str(self.model_dir / "lstm_single.pt")
        )

        # Evaluate on test set
        test_metrics = predictor.evaluate(
            data['X_test'],
            data['y_test']
        )

        # Log results
        logger.info("Test set metrics:")
        for metric, value in test_metrics.items():
            logger.info(f"  {metric}: {value:.4f}")

        return {
            'history': history,
            'test_metrics': test_metrics
        }

    def train_position_specific_models(self, data: Dict) -> Dict:
        """
        Train separate models for each position.

        Args:
            data: Prepared data dictionary

        Returns:
            Training results for all positions
        """
        logger.info("Training position-specific LSTM models...")

        results = {}
        positions = ['GK', 'DEF', 'MID', 'FWD']

        for position in positions:
            logger.info(f"\n{'='*50}")
            logger.info(f"Training model for {position}")
            logger.info(f"{'='*50}")

            # Filter data for this position
            train_mask = np.array([
                m['position'] == position for m in data['meta_train']
            ])
            val_mask = np.array([
                m['position'] == position for m in data['meta_val']
            ])
            test_mask = np.array([
                m['position'] == position for m in data['meta_test']
            ])

            X_train_pos = data['X_train'][train_mask]
            y_train_pos = data['y_train'][train_mask]
            X_val_pos = data['X_val'][val_mask]
            y_val_pos = data['y_val'][val_mask]
            X_test_pos = data['X_test'][test_mask]
            y_test_pos = data['y_test'][test_mask]

            # Skip if insufficient data
            if len(X_train_pos) < 100:
                logger.warning(
                    f"Insufficient training data for {position} "
                    f"({len(X_train_pos)} samples), skipping"
                )
                continue

            logger.info(f"Training data: {len(X_train_pos)} samples")
            logger.info(f"Validation data: {len(X_val_pos)} samples")
            logger.info(f"Test data: {len(X_test_pos)} samples")

            # Create and train model
            predictor = LSTMPredictor(device=self.device)

            history = predictor.train_model(
                X_train=X_train_pos,
                y_train=y_train_pos,
                X_val=X_val_pos,
                y_val=y_val_pos,
                epochs=100,
                batch_size=32,
                learning_rate=0.0001,  # Reduced for stability
                patience=10,
                save_path=str(self.model_dir / f"lstm_{position.lower()}.pt")
            )

            # Evaluate on test set
            if len(X_test_pos) > 0:
                test_metrics = predictor.evaluate(X_test_pos, y_test_pos)

                # Log results
                logger.info(f"\n{position} Test Metrics:")
                for metric, value in test_metrics.items():
                    logger.info(f"  {metric}: {value:.4f}")

                results[position] = {
                    'history': history,
                    'test_metrics': test_metrics,
                    'n_train': len(X_train_pos),
                    'n_test': len(X_test_pos)
                }

        return results

    def run_training(
        self,
        train_position_specific: bool = True,
        save_results: bool = True,
        validate_data: bool = True
    ) -> Dict:
        """
        Run the complete training pipeline.

        Args:
            train_position_specific: Whether to train position-specific models
            save_results: Whether to save training results
            validate_data: Whether to validate data for contamination

        Returns:
            Training results dictionary
        """
        logger.info("\n" + "="*60)
        logger.info("Starting LSTM Training Pipeline")
        logger.info("="*60 + "\n")

        # Prepare data with validation
        data = self.prepare_data(validate=validate_data)

        # Train models
        if train_position_specific:
            results = self.train_position_specific_models(data)
        else:
            results = self.train_single_model(data)

        # Save results
        if save_results:
            self._save_results(results, train_position_specific)

        logger.info("\n" + "="*60)
        logger.info("Training Complete!")
        logger.info("="*60 + "\n")

        return results

    def _save_results(self, results: Dict, position_specific: bool):
        """Save training results to JSON."""
        results_path = self.model_dir / "training_results.json"

        # Convert numpy arrays and tensors to lists for JSON serialization
        def convert_to_json_serializable(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, torch.Tensor):
                return obj.cpu().numpy().tolist()
            elif isinstance(obj, (np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, (np.int32, np.int64)):
                return int(obj)
            elif isinstance(obj, dict):
                return {k: convert_to_json_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_json_serializable(item) for item in obj]
            return obj

        serializable_results = convert_to_json_serializable(results)

        # Add metadata
        serializable_results['metadata'] = {
            'position_specific': position_specific,
            'device': self.device,
            'model_dir': str(self.model_dir)
        }

        with open(results_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)

        logger.info(f"Results saved to {results_path}")

    def evaluate_ensemble(self, data: Dict) -> Dict:
        """
        Evaluate ensemble of position-specific models.

        Args:
            data: Prepared data dictionary

        Returns:
            Ensemble evaluation metrics
        """
        logger.info("Evaluating ensemble performance...")

        # Load position-specific models
        pos_models = PositionSpecificLSTM(device=self.device)

        for position in ['GK', 'DEF', 'MID', 'FWD']:
            model_path = self.model_dir / f"lstm_{position.lower()}.pt"
            if model_path.exists():
                predictor = LSTMPredictor(device=self.device)
                predictor.load_model(str(model_path))
                pos_models.models[position] = predictor

        # Make ensemble predictions
        all_predictions = []
        all_targets = []

        for i, meta in enumerate(data['meta_test']):
            position = meta['position']
            if position in pos_models.models:
                X = data['X_test'][i:i+1]
                pred = pos_models.models[position].predict(X)
                all_predictions.append(pred[0])
                all_targets.append(data['y_test'][i])

        if all_predictions:
            predictions = np.array(all_predictions)
            targets = np.array(all_targets)

            # Calculate ensemble metrics
            ensemble_metrics = {}
            component_names = ['xG', 'xA', 'xCS_prob', 'minutes']

            for i, name in enumerate(component_names):
                mae = np.mean(np.abs(predictions[:, i] - targets[:, i]))
                rmse = np.sqrt(np.mean((predictions[:, i] - targets[:, i]) ** 2))
                ensemble_metrics[f'ensemble_{name}_mae'] = mae
                ensemble_metrics[f'ensemble_{name}_rmse'] = rmse

            # Overall metrics
            ensemble_metrics['ensemble_overall_mae'] = np.mean(
                np.abs(predictions - targets)
            )
            ensemble_metrics['ensemble_overall_rmse'] = np.sqrt(
                np.mean((predictions - targets) ** 2)
            )

            logger.info("Ensemble metrics:")
            for metric, value in ensemble_metrics.items():
                logger.info(f"  {metric}: {value:.4f}")

            return ensemble_metrics

        return {}


def main():
    """Main training script."""
    parser = argparse.ArgumentParser(
        description="Train LSTM models for FPL prediction"
    )
    parser.add_argument(
        "--data-path",
        default="data/FPL Player Stats(2016-2024).csv",
        help="Path to historical data CSV"
    )
    parser.add_argument(
        "--model-dir",
        default="models/lstm",
        help="Directory to save trained models"
    )
    parser.add_argument(
        "--position-specific",
        action="store_true",
        default=True,
        help="Train position-specific models"
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=5,
        help="Length of input sequences"
    )
    parser.add_argument(
        "--device",
        choices=['cpu', 'cuda'],
        default=None,
        help="Device to train on (auto-detect if not specified)"
    )

    args = parser.parse_args()

    # Create trainer
    trainer = LSTMTrainer(
        data_path=args.data_path,
        model_dir=args.model_dir,
        sequence_length=args.sequence_length,
        device=args.device
    )

    # Run training
    results = trainer.run_training(
        train_position_specific=args.position_specific
    )

    # Evaluate ensemble if position-specific
    if args.position_specific:
        data = trainer.prepare_data()
        trainer.evaluate_ensemble(data)


if __name__ == "__main__":
    main()