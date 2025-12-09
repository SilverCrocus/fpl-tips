"""
Dixon-Coles Match Score Model

Bivariate Poisson model with low-score correction for predicting football match outcomes.
Reference: Dixon & Coles (1997) - "Modelling Association Football Scores and Inefficiencies in the Football Betting Market"
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class TeamStrength:
    """Team attack and defense strength parameters."""
    attack: float
    defense: float


@dataclass
class MatchPrediction:
    """Prediction output for a single match."""
    home_team: str
    away_team: str
    home_expected_goals: float
    away_expected_goals: float
    prob_matrix: np.ndarray  # P(home=i, away=j) for i,j in 0..max_goals
    home_win_prob: float
    draw_prob: float
    away_win_prob: float


class DixonColesModel:
    """
    Dixon-Coles model for predicting football match scores.

    Features:
    - Bivariate Poisson with correlation adjustment for low scores
    - Time decay weighting (recent matches count more)
    - Home advantage parameter
    """

    def __init__(
        self,
        max_goals: int = 10,
        time_decay_days: float = 365.0,
        home_advantage: float = 0.25,
    ):
        """
        Initialize Dixon-Coles model.

        Args:
            max_goals: Maximum goals to consider in probability matrix
            time_decay_days: Half-life for time decay weighting (days)
            home_advantage: Initial home advantage parameter
        """
        self.max_goals = max_goals
        self.time_decay_days = time_decay_days
        self.home_advantage = home_advantage

        # Model parameters (fitted)
        self.team_strengths: Dict[str, TeamStrength] = {}
        self.rho: float = -0.13  # Low-score correlation parameter
        self.is_fitted: bool = False

    def _time_weight(self, days_ago: np.ndarray) -> np.ndarray:
        """Calculate time decay weight using exponential decay."""
        return np.exp(-days_ago / self.time_decay_days)

    def _tau(self, home_goals: int, away_goals: int, lambda_h: float, lambda_a: float, rho: float) -> float:
        """
        Dixon-Coles tau correction factor for low-scoring games.

        Adjusts the probability of 0-0, 1-0, 0-1, and 1-1 results.
        """
        if home_goals == 0 and away_goals == 0:
            return 1 - lambda_h * lambda_a * rho
        elif home_goals == 0 and away_goals == 1:
            return 1 + lambda_h * rho
        elif home_goals == 1 and away_goals == 0:
            return 1 + lambda_a * rho
        elif home_goals == 1 and away_goals == 1:
            return 1 - rho
        else:
            return 1.0

    def _match_log_likelihood(
        self,
        home_goals: int,
        away_goals: int,
        lambda_h: float,
        lambda_a: float,
        rho: float,
        weight: float = 1.0,
    ) -> float:
        """Calculate weighted log-likelihood for a single match."""
        # Poisson probabilities
        prob_h = poisson.pmf(home_goals, lambda_h)
        prob_a = poisson.pmf(away_goals, lambda_a)

        # Dixon-Coles correction
        tau = self._tau(home_goals, away_goals, lambda_h, lambda_a, rho)

        # Combined probability
        prob = prob_h * prob_a * tau

        # Avoid log(0)
        prob = max(prob, 1e-10)

        return weight * np.log(prob)

    def _objective(self, params: np.ndarray, data: pd.DataFrame, teams: list) -> float:
        """
        Negative log-likelihood objective function for optimization.

        Args:
            params: Flattened parameter vector [attacks..., defenses..., home_adv, rho]
            data: Match data with columns [home_team, away_team, home_goals, away_goals, days_ago]
            teams: List of team names
        """
        n_teams = len(teams)

        # Extract parameters
        attacks = params[:n_teams]
        defenses = params[n_teams:2*n_teams]
        home_adv = params[2*n_teams]
        rho = params[2*n_teams + 1]

        # Create team index mapping
        team_idx = {team: i for i, team in enumerate(teams)}

        total_ll = 0.0

        for _, row in data.iterrows():
            home_team = row['home_team']
            away_team = row['away_team']

            if home_team not in team_idx or away_team not in team_idx:
                continue

            h_idx = team_idx[home_team]
            a_idx = team_idx[away_team]

            # Expected goals
            lambda_h = np.exp(attacks[h_idx] + defenses[a_idx] + home_adv)
            lambda_a = np.exp(attacks[a_idx] + defenses[h_idx])

            # Clamp lambda values
            lambda_h = np.clip(lambda_h, 0.1, 10.0)
            lambda_a = np.clip(lambda_a, 0.1, 10.0)

            # Time weight
            weight = self._time_weight(row.get('days_ago', 0))

            # Log-likelihood
            ll = self._match_log_likelihood(
                int(row['home_goals']),
                int(row['away_goals']),
                lambda_h,
                lambda_a,
                rho,
                weight,
            )
            total_ll += ll

        # Return negative (for minimization)
        return -total_ll

    def fit(self, match_data: pd.DataFrame) -> "DixonColesModel":
        """
        Fit the model to historical match data.

        Args:
            match_data: DataFrame with columns:
                - home_team: str
                - away_team: str
                - home_goals: int
                - away_goals: int
                - date: datetime (optional, for time decay)

        Returns:
            Self for chaining
        """
        logger.info(f"Fitting Dixon-Coles model on {len(match_data)} matches")

        # Calculate days ago if date column exists
        if 'date' in match_data.columns:
            max_date = match_data['date'].max()
            match_data = match_data.copy()
            match_data['days_ago'] = (max_date - match_data['date']).dt.days
        else:
            match_data = match_data.copy()
            match_data['days_ago'] = 0

        # Get unique teams
        teams = sorted(set(match_data['home_team'].unique()) | set(match_data['away_team'].unique()))
        n_teams = len(teams)

        logger.info(f"Found {n_teams} unique teams")

        # Initial parameters
        # attacks, defenses, home_advantage, rho
        initial_params = np.zeros(2 * n_teams + 2)
        initial_params[2*n_teams] = 0.25  # home advantage
        initial_params[2*n_teams + 1] = -0.13  # rho

        # Constraints: sum of attacks = 0 (identifiability)
        def attack_sum_constraint(params):
            return np.sum(params[:n_teams])

        constraints = {'type': 'eq', 'fun': attack_sum_constraint}

        # Bounds
        bounds = (
            [(-2, 2)] * n_teams +  # attacks
            [(-2, 2)] * n_teams +  # defenses
            [(0, 0.5)] +  # home advantage
            [(-0.5, 0.5)]  # rho
        )

        # Optimize
        result = minimize(
            self._objective,
            initial_params,
            args=(match_data, teams),
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 500, 'ftol': 1e-6},
        )

        if not result.success:
            logger.warning(f"Optimization did not fully converge: {result.message}")

        # Extract fitted parameters
        attacks = result.x[:n_teams]
        defenses = result.x[n_teams:2*n_teams]
        self.home_advantage = result.x[2*n_teams]
        self.rho = result.x[2*n_teams + 1]

        # Store team strengths
        self.team_strengths = {
            team: TeamStrength(attack=attacks[i], defense=defenses[i])
            for i, team in enumerate(teams)
        }

        self.is_fitted = True

        logger.info(f"Model fitted. Home advantage: {self.home_advantage:.3f}, Rho: {self.rho:.3f}")

        return self

    def predict_match(
        self,
        home_team: str,
        away_team: str,
        neutral_venue: bool = False,
    ) -> MatchPrediction:
        """
        Predict the outcome of a single match.

        Args:
            home_team: Name of home team
            away_team: Name of away team
            neutral_venue: If True, don't apply home advantage

        Returns:
            MatchPrediction with probabilities and expected goals
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        # Get team strengths (use average for unknown teams)
        if home_team in self.team_strengths:
            home_str = self.team_strengths[home_team]
        else:
            logger.warning(f"Unknown team {home_team}, using average strength")
            avg_attack = np.mean([t.attack for t in self.team_strengths.values()])
            avg_defense = np.mean([t.defense for t in self.team_strengths.values()])
            home_str = TeamStrength(attack=avg_attack, defense=avg_defense)

        if away_team in self.team_strengths:
            away_str = self.team_strengths[away_team]
        else:
            logger.warning(f"Unknown team {away_team}, using average strength")
            avg_attack = np.mean([t.attack for t in self.team_strengths.values()])
            avg_defense = np.mean([t.defense for t in self.team_strengths.values()])
            away_str = TeamStrength(attack=avg_attack, defense=avg_defense)

        # Calculate expected goals
        home_adv = 0 if neutral_venue else self.home_advantage
        lambda_h = np.exp(home_str.attack + away_str.defense + home_adv)
        lambda_a = np.exp(away_str.attack + home_str.defense)

        # Clamp
        lambda_h = np.clip(lambda_h, 0.1, 10.0)
        lambda_a = np.clip(lambda_a, 0.1, 10.0)

        # Build probability matrix
        prob_matrix = np.zeros((self.max_goals + 1, self.max_goals + 1))

        for i in range(self.max_goals + 1):
            for j in range(self.max_goals + 1):
                prob_h = poisson.pmf(i, lambda_h)
                prob_a = poisson.pmf(j, lambda_a)
                tau = self._tau(i, j, lambda_h, lambda_a, self.rho)
                prob_matrix[i, j] = prob_h * prob_a * tau

        # Normalize (small adjustments from tau can cause slight deviations)
        prob_matrix /= prob_matrix.sum()

        # Calculate outcome probabilities
        home_win_prob = np.sum(np.tril(prob_matrix, -1))
        draw_prob = np.sum(np.diag(prob_matrix))
        away_win_prob = np.sum(np.triu(prob_matrix, 1))

        return MatchPrediction(
            home_team=home_team,
            away_team=away_team,
            home_expected_goals=lambda_h,
            away_expected_goals=lambda_a,
            prob_matrix=prob_matrix,
            home_win_prob=home_win_prob,
            draw_prob=draw_prob,
            away_win_prob=away_win_prob,
        )

    def sample_score(self, prediction: MatchPrediction) -> Tuple[int, int]:
        """
        Sample a random score from the prediction probability matrix.

        Args:
            prediction: MatchPrediction from predict_match()

        Returns:
            Tuple of (home_goals, away_goals)
        """
        # Flatten probability matrix and sample
        probs = prediction.prob_matrix.flatten()
        idx = np.random.choice(len(probs), p=probs)

        # Convert back to (home, away) scores
        home_goals = idx // (self.max_goals + 1)
        away_goals = idx % (self.max_goals + 1)

        return home_goals, away_goals

    def sample_scores_vectorized(
        self,
        prediction: MatchPrediction,
        n_samples: int = 50000,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Sample multiple scores efficiently using vectorized operations.

        Args:
            prediction: MatchPrediction from predict_match()
            n_samples: Number of samples to generate

        Returns:
            Tuple of (home_goals_array, away_goals_array) each of shape (n_samples,)
        """
        probs = prediction.prob_matrix.flatten()
        indices = np.random.choice(len(probs), size=n_samples, p=probs)

        home_goals = indices // (self.max_goals + 1)
        away_goals = indices % (self.max_goals + 1)

        return home_goals, away_goals

    def get_team_ranking(self) -> pd.DataFrame:
        """Get teams ranked by overall strength (attack - defense penalty)."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")

        data = []
        for team, strength in self.team_strengths.items():
            overall = strength.attack - strength.defense  # Higher attack, lower defense = better
            data.append({
                'team': team,
                'attack': strength.attack,
                'defense': strength.defense,
                'overall': overall,
            })

        df = pd.DataFrame(data)
        return df.sort_values('overall', ascending=False).reset_index(drop=True)
