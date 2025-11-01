"""
LSTM model for predicting FPL player performance components.
Simple 2-layer architecture predicting xG, xA, xCS_prob, and minutes.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from typing import Tuple, Dict, Optional, List
import logging
from pathlib import Path
import json

logger = logging.getLogger(__name__)


class ComponentLSTM(nn.Module):
    """
    Simple 2-layer LSTM for predicting player performance components.

    Predicts: [xG, xA, xCS_prob, minutes_played]
    """

    def __init__(
        self,
        input_size: int = 17,
        hidden_size: int = 50,
        num_layers: int = 2,
        dropout: float = 0.2
    ):
        """
        Initialize LSTM model.

        Args:
            input_size: Number of input features
            hidden_size: Number of LSTM hidden units
            num_layers: Number of LSTM layers
            dropout: Dropout rate between layers
        """
        super(ComponentLSTM, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # Dropout layer
        self.dropout = nn.Dropout(dropout)

        # Output layers for each component
        self.fc_xg = nn.Linear(hidden_size, 1)      # Expected goals [0-2]
        self.fc_xa = nn.Linear(hidden_size, 1)      # Expected assists [0-1]
        self.fc_cs = nn.Linear(hidden_size, 1)      # Clean sheet prob [0-1]
        self.fc_minutes = nn.Linear(hidden_size, 1)  # Minutes played [0-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.

        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_size)

        Returns:
            Output tensor of shape (batch_size, 4) with component predictions
        """
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(x)

        # Use the output from the last timestep
        last_hidden = lstm_out[:, -1, :]

        # Apply dropout
        last_hidden = self.dropout(last_hidden)

        # Predict components with appropriate scaling
        xg = torch.sigmoid(self.fc_xg(last_hidden)) * 2.0      # Scale to [0, 2]
        xa = torch.sigmoid(self.fc_xa(last_hidden))            # Scale to [0, 1]
        cs = torch.sigmoid(self.fc_cs(last_hidden))            # Probability [0, 1]
        minutes = torch.sigmoid(self.fc_minutes(last_hidden))  # Normalized [0, 1]

        # Concatenate predictions
        output = torch.cat([xg, xa, cs, minutes], dim=1)

        return output


class LSTMPredictor:
    """
    LSTM predictor for FPL player performance.
    Handles training, evaluation, and prediction.
    """

    def __init__(
        self,
        model: Optional[ComponentLSTM] = None,
        device: str = 'cpu'
    ):
        """
        Initialize predictor.

        Args:
            model: Pre-trained model (optional)
            device: Device to run on ('cpu' or 'cuda')
        """
        self.device = torch.device(device)
        self.model = model or ComponentLSTM()
        self.model.to(self.device)

        # Component weights for loss calculation
        self.loss_weights = torch.tensor([1.0, 0.8, 0.6, 0.5]).to(self.device)

    def weighted_mse_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Calculate weighted MSE loss for components.

        Args:
            pred: Predicted values (batch_size, 4)
            target: Target values (batch_size, 4)

        Returns:
            Weighted MSE loss
        """
        mse_per_component = (pred - target) ** 2
        weighted_mse = mse_per_component * self.loss_weights
        return weighted_mse.mean()

    def train_model(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 100,
        batch_size: int = 32,
        learning_rate: float = 0.001,
        patience: int = 10,
        save_path: Optional[str] = None
    ) -> Dict:
        """
        Train the LSTM model.

        Args:
            X_train: Training sequences
            y_train: Training targets
            X_val: Validation sequences
            y_val: Validation targets
            epochs: Number of training epochs
            batch_size: Batch size for training
            learning_rate: Learning rate
            patience: Early stopping patience
            save_path: Path to save best model

        Returns:
            Training history dict
        """
        # Convert to tensors
        X_train_tensor = torch.FloatTensor(X_train).to(self.device)
        y_train_tensor = torch.FloatTensor(y_train).to(self.device)
        X_val_tensor = torch.FloatTensor(X_val).to(self.device)
        y_val_tensor = torch.FloatTensor(y_val).to(self.device)

        # Create data loaders
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        # Initialize optimizer
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

        # Learning rate scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )

        # Training history
        history = {
            'train_loss': [],
            'val_loss': [],
            'val_mae': []
        }

        # Early stopping
        best_val_loss = float('inf')
        patience_counter = 0

        logger.info(f"Starting training for {epochs} epochs")

        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_losses = []

            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()

                # Forward pass
                outputs = self.model(batch_X)

                # Calculate loss
                loss = self.weighted_mse_loss(outputs, batch_y)

                # Backward pass with gradient clipping
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()

                train_losses.append(loss.item())

            # Validation phase
            self.model.eval()
            with torch.no_grad():
                val_outputs = self.model(X_val_tensor)
                val_loss = self.weighted_mse_loss(val_outputs, y_val_tensor)
                val_mae = torch.abs(val_outputs - y_val_tensor).mean()

            # Update history
            avg_train_loss = np.mean(train_losses)
            history['train_loss'].append(avg_train_loss)
            history['val_loss'].append(val_loss.item())
            history['val_mae'].append(val_mae.item())

            # Learning rate scheduling
            scheduler.step(val_loss)

            # Logging
            if epoch % 10 == 0:
                logger.info(
                    f"Epoch {epoch}/{epochs} - "
                    f"Train Loss: {avg_train_loss:.4f}, "
                    f"Val Loss: {val_loss.item():.4f}, "
                    f"Val MAE: {val_mae.item():.4f}"
                )

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0

                # Save best model
                if save_path:
                    self.save_model(save_path)
                    logger.info(f"Saved best model with val_loss: {best_val_loss:.4f}")
            else:
                patience_counter += 1

            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

        return history

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on new data.

        Args:
            X: Input sequences (n_samples, sequence_length, n_features)

        Returns:
            Predictions array (n_samples, 4)
        """
        self.model.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)

        with torch.no_grad():
            predictions = self.model(X_tensor)

        return predictions.cpu().numpy()

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict[str, float]:
        """
        Evaluate model on test data.

        Args:
            X_test: Test sequences
            y_test: Test targets

        Returns:
            Dictionary of evaluation metrics
        """
        predictions = self.predict(X_test)

        # Calculate metrics for each component
        component_names = ['xG', 'xA', 'xCS_prob', 'minutes']
        metrics = {}

        for i, name in enumerate(component_names):
            mae = np.mean(np.abs(predictions[:, i] - y_test[:, i]))
            rmse = np.sqrt(np.mean((predictions[:, i] - y_test[:, i]) ** 2))

            # Calculate correlation
            if np.std(y_test[:, i]) > 0:
                corr = np.corrcoef(predictions[:, i], y_test[:, i])[0, 1]
            else:
                corr = 0

            metrics[f'{name}_mae'] = mae
            metrics[f'{name}_rmse'] = rmse
            metrics[f'{name}_corr'] = corr

        # Overall metrics
        overall_mae = np.mean(np.abs(predictions - y_test))
        overall_rmse = np.sqrt(np.mean((predictions - y_test) ** 2))

        metrics['overall_mae'] = overall_mae
        metrics['overall_rmse'] = overall_rmse

        return metrics

    def save_model(self, path: str):
        """Save model state and configuration."""
        save_dict = {
            'model_state_dict': self.model.state_dict(),
            'model_config': {
                'input_size': self.model.input_size,
                'hidden_size': self.model.hidden_size,
                'num_layers': self.model.num_layers
            }
        }
        torch.save(save_dict, path)
        logger.info(f"Model saved to {path}")

    def load_model(self, path: str):
        """Load model state and configuration."""
        checkpoint = torch.load(path, map_location=self.device)

        # Recreate model with saved config
        config = checkpoint['model_config']
        self.model = ComponentLSTM(
            input_size=config['input_size'],
            hidden_size=config['hidden_size'],
            num_layers=config['num_layers']
        )

        # Load state
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()

        logger.info(f"Model loaded from {path}")


class PositionSpecificLSTM:
    """
    Position-specific LSTM models for better predictions.
    """

    def __init__(self, device: str = 'cpu'):
        """Initialize position-specific models."""
        self.device = device
        self.models = {}
        self.positions = ['GK', 'DEF', 'MID', 'FWD']

    def train_all_positions(
        self,
        data: Dict,
        save_dir: str
    ):
        """
        Train separate models for each position.

        Args:
            data: Dictionary with train/val/test splits and metadata
            save_dir: Directory to save models
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        for position in self.positions:
            logger.info(f"Training model for position: {position}")

            # Filter data for this position
            train_mask = [
                m['position'] == position for m in data['meta_train']
            ]
            val_mask = [
                m['position'] == position for m in data['meta_val']
            ]

            X_train_pos = data['X_train'][train_mask]
            y_train_pos = data['y_train'][train_mask]
            X_val_pos = data['X_val'][val_mask]
            y_val_pos = data['y_val'][val_mask]

            # Skip if insufficient data
            if len(X_train_pos) < 100:
                logger.warning(f"Insufficient data for {position}, skipping")
                continue

            # Create and train model
            predictor = LSTMPredictor(device=self.device)
            history = predictor.train_model(
                X_train_pos, y_train_pos,
                X_val_pos, y_val_pos,
                save_path=str(save_dir / f"lstm_{position.lower()}.pt")
            )

            self.models[position] = predictor

            # Log results
            final_val_loss = history['val_loss'][-1]
            logger.info(f"{position} model final validation loss: {final_val_loss:.4f}")

    def predict(self, X: np.ndarray, positions: List[str]) -> np.ndarray:
        """
        Make predictions using position-specific models.

        Args:
            X: Input sequences
            positions: List of positions for each sample

        Returns:
            Predictions array
        """
        predictions = np.zeros((len(X), 4))

        for i, (x, pos) in enumerate(zip(X, positions)):
            if pos in self.models:
                pred = self.models[pos].predict(x.reshape(1, *x.shape))
                predictions[i] = pred[0]
            else:
                logger.warning(f"No model for position {pos}, using zeros")

        return predictions