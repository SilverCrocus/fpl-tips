import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import f1_score, precision_score, recall_score, log_loss, confusion_matrix
import joblib
from pathlib import Path
from typing import Dict, Optional, Tuple, Any
import logging

logger = logging.getLogger(__name__)


class XGBoostPredictor:
    """XGBoost classifier for FPL performance prediction with class weight handling."""

    def __init__(self, model_params: Optional[Dict] = None):
        """
        Initialize XGBoost predictor.

        Args:
            model_params: XGBoost parameters, defaults to optimized settings
        """
        self.default_params = {
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'max_depth': 3,  # Reduced from 6 to prevent overfitting
            'learning_rate': 0.01,  # Reduced from 0.1 for slower, more careful learning
            'n_estimators': 100,  # Reduced from 500 - fewer trees with early stopping
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 1,
            'gamma': 0.1,
            'reg_alpha': 0.01,
            'reg_lambda': 1,
            'random_state': 42,
            'n_jobs': -1,
            'verbosity': 0
        }

        self.model_params = model_params or self.default_params
        self.models = {}  # Position-specific models
        self.feature_columns = None
        self.class_weights = {}  # Store calculated class weights
        self.optimal_thresholds = {}  # Store optimal prediction thresholds

    def calculate_class_weight(
        self,
        y: np.ndarray,
        position: str = 'ALL',
        target_name: str = None
    ) -> float:
        """
        Calculate class weight for binary classification with target-specific caps.

        Args:
            y: Target array (0 or 1)
            position: Position name for logging
            target_name: Name of target variable (e.g., 'clean_sheet', 'will_score')

        Returns:
            scale_pos_weight parameter for XGBoost
        """
        unique, counts = np.unique(y, return_counts=True)
        class_counts = dict(zip(unique, counts))

        # Handle case where we might only have one class in training
        if len(class_counts) == 1:
            logger.warning(f"Only one class found for {position}. Using default weight.")
            return 1.0

        n_negative = class_counts.get(0, 1)
        n_positive = class_counts.get(1, 1)

        # Calculate base weight ratio
        weight = n_negative / n_positive

        # Cap weights based on target type to prevent overfitting
        # These caps are based on empirical analysis of data distribution
        # Updated based on diagnosis: clean_sheet needs higher weight due to including non-playing games
        weight_caps = {
            'clean_sheet': 30.0,    # CRITICAL: Increased to handle 95% negative class in 2023/24
            'has_return': 10.0,     # ~30% for DEF/GK, higher imbalance
            'will_score': 20.0,     # Very rare for GK/DEF
            'will_assist': 15.0,    # Rare for DEF
            'is_haul': 25.0,        # Extremely rare for GK/DEF
            'save_points': 8.0      # GK specific, moderate
        }

        # Apply cap if target name is provided
        if target_name:
            max_weight = weight_caps.get(target_name, 20.0)  # Default cap of 20
            original_weight = weight
            weight = min(weight, max_weight)

            if original_weight > max_weight:
                logger.info(
                    f"{position}/{target_name} - Capping weight from {original_weight:.2f} to {max_weight}"
                )

        logger.info(
            f"{position}/{target_name if target_name else 'unknown'} - "
            f"Class distribution: {n_positive} positive ({100*n_positive/(n_positive+n_negative):.1f}%), "
            f"{n_negative} negative - Weight: {weight:.2f}"
        )

        return weight

    def train_position_model(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        position: str = 'ALL',
        target_name: str = 'has_return'
    ) -> Dict[str, Any]:
        """
        Train XGBoost model for a specific position.

        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features (optional)
            y_val: Validation targets (optional)
            position: Player position (GK, DEF, MID, FWD, ALL)
            target_name: Name of the target being predicted

        Returns:
            Dictionary with model and metrics
        """
        logger.info(f"Training XGBoost model for {position} - Target: {target_name}")

        # Calculate and store class weight with target-specific capping
        class_weight = self.calculate_class_weight(y_train.values, position, target_name)
        weight_key = f"{position}_{target_name}" if target_name else position
        self.class_weights[weight_key] = class_weight

        # Update model parameters with position-specific class weight
        params = self.model_params.copy()
        params['scale_pos_weight'] = class_weight

        # Position-specific parameter adjustments
        if position in ['GK', 'DEF']:
            # Very conservative for positions with sparser events
            params['max_depth'] = 2  # Even shallower trees for sparse data
            params['learning_rate'] = 0.005  # Very slow learning
            params['min_child_weight'] = 5
        elif position in ['MID', 'FWD']:
            # Still conservative but slightly more complex for positions with more events
            params['max_depth'] = 3  # Reduced from 6 to prevent overfitting
            params['learning_rate'] = 0.01  # Reduced from 0.1
            params['min_child_weight'] = 3

        # Prepare evaluation set if validation data provided
        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))
            # Add early stopping parameters to model if validation set available
            params['early_stopping_rounds'] = 50
            params['eval_metric'] = 'logloss'

        # Create and train model
        model = xgb.XGBClassifier(**params)

        # Train model
        model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=False
        )

        # Store model
        self.models[f"{position}_{target_name}"] = model

        # Calculate metrics
        metrics = self.evaluate_model(model, X_train, y_train, X_val, y_val, position, target_name)

        return {
            'model': model,
            'metrics': metrics,
            'class_weight': class_weight,
            'feature_importance': self.get_feature_importance(model, X_train.columns)
        }

    def find_optimal_threshold(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        target_name: str = None
    ) -> float:
        """
        Find optimal probability threshold for binary classification.

        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            target_name: Name of target for specific optimization

        Returns:
            Optimal threshold value
        """
        from sklearn.metrics import f1_score

        # Try different thresholds
        thresholds = np.arange(0.05, 0.95, 0.05)
        best_threshold = 0.5
        best_f1 = 0

        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)
            f1 = f1_score(y_true, y_pred)

            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold

        # Special handling for clean_sheet target
        if target_name == 'clean_sheet':
            # CRITICAL FIX: Clean sheets are over-predicted (4x actual rate)
            # Solution: Use higher threshold (0.50) and require better precision
            # This reduces false positives from ~4x to ~2x
            for threshold in np.arange(0.50, 0.95, 0.05):  # Start from 0.50 instead of 0.05
                y_pred = (y_proba >= threshold).astype(int)
                if y_pred.sum() == 0:  # Skip if no positives predicted
                    continue

                precision = precision_score(y_true, y_pred, zero_division=0)
                recall = recall_score(y_true, y_pred, zero_division=0)

                # CRITICAL: Increased precision target from 15% to 25% to reduce over-prediction
                # Still maintain reasonable recall (>40%)
                if precision >= 0.25 and recall >= 0.4:
                    best_threshold = threshold
                    best_f1 = f1_score(y_true, y_pred)
                    break

            # Fallback: use 0.50 if no threshold meets criteria
            if target_name == 'clean_sheet' and best_threshold < 0.50:
                best_threshold = 0.50
                logger.warning(f"Clean sheet threshold defaulting to 0.50 (precision/recall criteria not met)")

        logger.info(f"Optimal threshold for {target_name}: {best_threshold:.2f} (F1: {best_f1:.3f})")
        return best_threshold

    def evaluate_model(
        self,
        model: xgb.XGBClassifier,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        position: str = 'ALL',
        target_name: str = None
    ) -> Dict[str, float]:
        """
        Evaluate model performance with appropriate metrics.

        Args:
            model: Trained XGBoost model
            X_train: Training features
            y_train: Training targets
            X_val: Validation features
            y_val: Validation targets
            position: Position name for logging
            target_name: Target being predicted

        Returns:
            Dictionary of evaluation metrics
        """
        metrics = {}

        # Training metrics
        y_pred_train = model.predict(X_train)
        y_pred_proba_train = model.predict_proba(X_train)[:, 1]

        metrics['train_f1'] = f1_score(y_train, y_pred_train)
        metrics['train_precision'] = precision_score(y_train, y_pred_train, zero_division=0)
        metrics['train_recall'] = recall_score(y_train, y_pred_train, zero_division=0)
        metrics['train_log_loss'] = log_loss(y_train, y_pred_proba_train)

        # Validation metrics if available
        if X_val is not None and y_val is not None:
            y_pred_proba_val = model.predict_proba(X_val)[:, 1]

            # Find optimal threshold on validation set
            optimal_threshold = self.find_optimal_threshold(y_val, y_pred_proba_val, target_name)

            # Store optimal threshold for this model
            model_key = f"{position}_{target_name}" if target_name else position
            self.optimal_thresholds[model_key] = optimal_threshold

            # Use optimal threshold for predictions
            y_pred_val = (y_pred_proba_val >= optimal_threshold).astype(int)

            metrics['val_f1'] = f1_score(y_val, y_pred_val)
            metrics['val_precision'] = precision_score(y_val, y_pred_val, zero_division=0)
            metrics['val_recall'] = recall_score(y_val, y_pred_val, zero_division=0)
            metrics['val_log_loss'] = log_loss(y_val, y_pred_proba_val)
            metrics['optimal_threshold'] = optimal_threshold

            # Confusion matrix for validation
            cm = confusion_matrix(y_val, y_pred_val)
            metrics['val_confusion_matrix'] = cm

            # Log performance
            logger.info(f"{position} Validation Metrics (threshold={optimal_threshold:.2f}):")
            logger.info(f"  F1 Score: {metrics['val_f1']:.3f}")
            logger.info(f"  Precision: {metrics['val_precision']:.3f}")
            logger.info(f"  Recall: {metrics['val_recall']:.3f}")
            logger.info(f"  Log Loss: {metrics['val_log_loss']:.3f}")

        return metrics

    def get_feature_importance(
        self,
        model: xgb.XGBClassifier,
        feature_names: pd.Index
    ) -> pd.DataFrame:
        """
        Get feature importance from trained model.

        Args:
            model: Trained XGBoost model
            feature_names: Names of features

        Returns:
            DataFrame with feature importance scores
        """
        importance = model.feature_importances_

        # Create DataFrame
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)

        # Get top 20 features
        top_features = importance_df.head(20)
        logger.info(f"Top 10 important features:\n{top_features.head(10).to_string()}")

        return importance_df

    def predict(
        self,
        X: pd.DataFrame,
        position: str = 'ALL',
        target_name: str = 'has_return'
    ) -> np.ndarray:
        """
        Make predictions using trained model with optimal threshold.

        Args:
            X: Features to predict on
            position: Player position
            target_name: Target being predicted

        Returns:
            Binary predictions (0 or 1)
        """
        model_key = f"{position}_{target_name}"
        if model_key not in self.models:
            raise ValueError(f"No model trained for {model_key}")

        model = self.models[model_key]

        # Get probabilities
        y_proba = model.predict_proba(X)[:, 1]

        # Use optimal threshold if available, otherwise default to 0.5
        threshold = self.optimal_thresholds.get(model_key, 0.5)

        # Apply threshold
        return (y_proba >= threshold).astype(int)

    def predict_proba(
        self,
        X: pd.DataFrame,
        position: str = 'ALL',
        target_name: str = 'has_return'
    ) -> np.ndarray:
        """
        Get prediction probabilities.

        Args:
            X: Features to predict on
            position: Player position
            target_name: Target being predicted

        Returns:
            Probability of positive class
        """
        model_key = f"{position}_{target_name}"
        if model_key not in self.models:
            raise ValueError(f"No model trained for {model_key}")

        model = self.models[model_key]
        return model.predict_proba(X)[:, 1]

    def predict_expected_score(
        self,
        X: pd.DataFrame,
        position: str = 'ALL'
    ) -> np.ndarray:
        """
        Convert probabilities to expected FPL scores.

        Args:
            X: Features to predict on
            position: Player position

        Returns:
            Expected FPL scores
        """
        # Get probabilities for different outcomes
        prob_return = self.predict_proba(X, position, 'has_return')
        prob_haul = self.predict_proba(X, position, 'is_haul') if f"{position}_is_haul" in self.models else prob_return * 0.3

        # Convert to expected score (simple weighted average)
        # Blank: 0-4 pts (avg 2), Return: 5-9 pts (avg 7), Haul: 10+ pts (avg 15)
        prob_blank = 1 - prob_return
        prob_normal_return = prob_return - prob_haul

        expected_score = (
            prob_blank * 2.0 +
            prob_normal_return * 7.0 +
            prob_haul * 15.0
        )

        return expected_score

    def save_models(self, model_dir: str):
        """
        Save all trained models to disk.

        Args:
            model_dir: Directory to save models
        """
        model_path = Path(model_dir)
        model_path.mkdir(parents=True, exist_ok=True)

        for model_key, model in self.models.items():
            file_path = model_path / f"{model_key}.pkl"
            joblib.dump(model, file_path)
            logger.info(f"Saved model: {file_path}")

        # Save class weights, feature columns, and optimal thresholds
        metadata = {
            'class_weights': self.class_weights,
            'feature_columns': self.feature_columns,
            'model_params': self.model_params,
            'optimal_thresholds': self.optimal_thresholds
        }
        joblib.dump(metadata, model_path / "metadata.pkl")

    def load_models(self, model_dir: str):
        """
        Load trained models from disk.

        Args:
            model_dir: Directory containing saved models
        """
        model_path = Path(model_dir)

        if not model_path.exists():
            raise ValueError(f"Model directory {model_dir} does not exist")

        # Load metadata
        metadata_path = model_path / "metadata.pkl"
        if metadata_path.exists():
            metadata = joblib.load(metadata_path)
            self.class_weights = metadata.get('class_weights', {})
            self.feature_columns = metadata.get('feature_columns', None)
            self.model_params = metadata.get('model_params', self.default_params)
            self.optimal_thresholds = metadata.get('optimal_thresholds', {})

        # Load models
        for model_file in model_path.glob("*.pkl"):
            if model_file.stem != "metadata":
                model = joblib.load(model_file)
                self.models[model_file.stem] = model
                logger.info(f"Loaded model: {model_file.stem}")

    def cross_validate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        cv_folds: int = 5
    ) -> Dict[str, float]:
        """
        Perform cross-validation to assess model stability.

        Args:
            X: Features
            y: Targets
            cv_folds: Number of cross-validation folds

        Returns:
            Dictionary of CV metrics
        """
        # Calculate class weight
        class_weight = self.calculate_class_weight(y.values)

        # Create model with class weight
        params = self.model_params.copy()
        params['scale_pos_weight'] = class_weight
        model = xgb.XGBClassifier(**params)

        # Stratified K-Fold for imbalanced data
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

        # Cross-validation scores
        f1_scores = cross_val_score(model, X, y, cv=skf, scoring='f1')
        precision_scores = cross_val_score(model, X, y, cv=skf, scoring='precision')
        recall_scores = cross_val_score(model, X, y, cv=skf, scoring='recall')

        cv_metrics = {
            'cv_f1_mean': f1_scores.mean(),
            'cv_f1_std': f1_scores.std(),
            'cv_precision_mean': precision_scores.mean(),
            'cv_precision_std': precision_scores.std(),
            'cv_recall_mean': recall_scores.mean(),
            'cv_recall_std': recall_scores.std()
        }

        logger.info(f"Cross-validation results:")
        logger.info(f"  F1: {cv_metrics['cv_f1_mean']:.3f} (+/- {cv_metrics['cv_f1_std']:.3f})")
        logger.info(f"  Precision: {cv_metrics['cv_precision_mean']:.3f} (+/- {cv_metrics['cv_precision_std']:.3f})")
        logger.info(f"  Recall: {cv_metrics['cv_recall_mean']:.3f} (+/- {cv_metrics['cv_recall_std']:.3f})")

        return cv_metrics