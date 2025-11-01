"""
Strict data requirements validation for FPL prediction system.
NO FALLBACK VALUES - system must fail if data is incomplete.
"""

import pandas as pd
from typing import Dict, List, Optional, Set
import logging

logger = logging.getLogger(__name__)


# Valid FPL positions
VALID_POSITIONS = {'GK', 'DEF', 'MID', 'FWD'}

# Position aliases for more flexible input
POSITION_ALIASES = {
    'GOALKEEPER': 'GK',
    'DEFENDER': 'DEF',
    'MIDFIELDER': 'MID',
    'FORWARD': 'FWD',
    'GOK': 'GK',
    'D': 'DEF',
    'M': 'MID',
    'F': 'FWD',
    'ATTACK': 'FWD',
    'DEFENCE': 'DEF',
    'DEFENSE': 'DEF'
}

# ELO difference capping to avoid extreme outliers
ELO_DIFF_MIN = -300
ELO_DIFF_MAX = 300


def normalize_position(position: str) -> str:
    """
    Normalize position string to standard format.

    Supports aliases like GOALKEEPER → GK, DEFENDER → DEF, etc.

    Args:
        position: Position string (case-insensitive)

    Returns:
        Normalized position string

    Raises:
        ValueError: If position is not valid
    """
    if pd.isna(position):
        raise ValueError("Position cannot be null/NaN")

    position_upper = str(position).strip().upper()

    # Check if it's already a valid position
    if position_upper in VALID_POSITIONS:
        return position_upper

    # Check if it's a known alias
    if position_upper in POSITION_ALIASES:
        return POSITION_ALIASES[position_upper]

    # Invalid position
    raise ValueError(
        f"Invalid position '{position}'. Must be one of: {VALID_POSITIONS} "
        f"or aliases: {set(POSITION_ALIASES.keys())}"
    )

    return position_upper


def calculate_elo_diff(team_elo: pd.Series, opponent_elo: pd.Series) -> pd.Series:
    """
    Calculate capped ELO difference to avoid extreme outliers.

    Args:
        team_elo: Series of team ELO ratings
        opponent_elo: Series of opponent ELO ratings

    Returns:
        Series of capped ELO differences in range [ELO_DIFF_MIN, ELO_DIFF_MAX]
    """
    elo_diff = team_elo - opponent_elo
    return elo_diff.clip(ELO_DIFF_MIN, ELO_DIFF_MAX)


def validate_positions(df: pd.DataFrame, column: str = 'position') -> None:
    """
    Validate all positions in a DataFrame.

    Args:
        df: DataFrame with position column
        column: Name of position column

    Raises:
        ValueError: If any positions are invalid
    """
    if column not in df.columns:
        raise ValueError(f"DataFrame missing required column: '{column}'")

    # Check for null positions
    null_positions = df[column].isna().sum()
    if null_positions > 0:
        raise ValueError(f"Found {null_positions} rows with null positions")

    # Check for invalid positions
    invalid_mask = ~df[column].str.upper().isin(VALID_POSITIONS)
    invalid_positions = df[invalid_mask]

    if len(invalid_positions) > 0:
        invalid_vals = invalid_positions[column].unique()[:5]
        raise ValueError(
            f"Found {len(invalid_positions)} rows with invalid positions. "
            f"Examples: {list(invalid_vals)}. "
            f"Valid positions: {VALID_POSITIONS}"
        )

    logger.debug(f"Validated {len(df)} positions successfully")


class DataRequirements:
    """
    Enforce strict data requirements for predictions.

    This class ensures all required data is present and valid
    before any predictions are made. NO FALLBACK VALUES.
    """

    # Core fields required for all players
    CORE_FIELDS = {
        'player_id', 'player_name', 'position', 'team_name', 'price',
        'minutes', 'goals_scored', 'assists', 'clean_sheets',
        'selected_by_percent', 'chance_of_playing_next_round'
    }

    # Fields required for odds-based predictions
    ODDS_FIELDS = {
        'odds_goal', 'prob_goal'
    }

    # Fields required for LSTM predictions
    LSTM_FIELDS = {
        'form', 'expected_goals', 'expected_assists',
        'creativity', 'influence', 'threat', 'ict_index',
        'bonus', 'bps', 'total_points'
    }

    # Fields required for team strength assessment
    TEAM_STRENGTH_FIELDS = {
        'team_elo', 'opponent_elo', 'fixture_difficulty'
    }

    # Fields required for captain selection
    CAPTAIN_FIELDS = {
        'model_score', 'prob_goal', 'form', 'fixture_difficulty',
        'chance_of_playing_next_round', 'selected_by_percent'
    }

    # Fields required for transfer evaluation
    TRANSFER_FIELDS = {
        'model_score', 'score', 'position', 'price', 'status',
        'is_available', 'chance_of_playing_next_round',
        'fixture_difficulty'
    }

    # Position-specific requirements
    POSITION_REQUIREMENTS = {
        'GK': {'saves', 'goals_conceded', 'penalties_saved'},
        'DEF': {'clean_sheets', 'goals_conceded'},
        'MID': {'creativity', 'goals_scored', 'assists'},
        'FWD': {'goals_scored', 'threat', 'expected_goals'}
    }

    @classmethod
    def validate_data(
        cls,
        df: pd.DataFrame,
        model_type: str = 'lstm',
        purpose: str = 'general'
    ) -> None:
        """
        Validate that DataFrame meets all data requirements.

        Args:
            df: DataFrame to validate
            model_type: Type of model being used ('lstm', 'rule-based', 'hybrid')
            purpose: Purpose of validation ('general', 'captain', 'transfer')

        Raises:
            ValueError: If any required data is missing or invalid
        """
        if df.empty:
            raise ValueError("DataFrame is empty. Cannot validate empty data.")

        # Determine required fields based on model type and purpose
        required_fields = cls.CORE_FIELDS.copy()

        # Add model-specific fields
        if model_type in ['lstm', 'hybrid']:
            required_fields.update(cls.LSTM_FIELDS)

        # Always require odds fields - no fallback
        required_fields.update(cls.ODDS_FIELDS)

        # Always require team strength - no fallback
        required_fields.update(cls.TEAM_STRENGTH_FIELDS)

        # Add purpose-specific fields
        if purpose == 'captain':
            required_fields.update(cls.CAPTAIN_FIELDS)
        elif purpose == 'transfer':
            required_fields.update(cls.TRANSFER_FIELDS)

        # Check for missing columns
        missing_columns = required_fields - set(df.columns)
        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}. "
                f"Cannot proceed without complete data."
            )

        # Check for null values in required fields
        for field in required_fields:
            null_count = df[field].isna().sum()
            if null_count > 0:
                # Get sample of players with missing data
                missing_players = df[df[field].isna()]['player_name'].tolist()[:5]
                raise ValueError(
                    f"Field '{field}' has {null_count} missing values. "
                    f"Players with missing data: {missing_players}. "
                    f"Cannot proceed with incomplete data."
                )

        # Validate data ranges
        cls._validate_data_ranges(df)

        # Validate position-specific requirements
        cls._validate_position_requirements(df)

        logger.info(f"Data validation passed for {len(df)} players with model_type={model_type}, purpose={purpose}")

    @classmethod
    def _validate_data_ranges(cls, df: pd.DataFrame) -> None:
        """
        Validate that data values are within expected ranges.

        Args:
            df: DataFrame to validate

        Raises:
            ValueError: If data values are outside expected ranges
        """
        # Price must be positive
        if (df['price'] <= 0).any():
            invalid_players = df[df['price'] <= 0]['player_name'].tolist()
            raise ValueError(f"Invalid price (<=0) for players: {invalid_players}")

        # Probabilities must be in [0, 1]
        prob_fields = ['prob_goal']
        for field in prob_fields:
            if field in df.columns:
                if ((df[field] < 0) | (df[field] > 1)).any():
                    invalid_players = df[(df[field] < 0) | (df[field] > 1)]['player_name'].tolist()[:5]
                    raise ValueError(
                        f"Invalid probability values for '{field}' (not in [0,1]) for players: {invalid_players}"
                    )

        # CRITICAL VALIDATION: Detect position-level averaging bug
        # All players in a position should NOT have identical prob_goal (indicates averaging, not player-specific odds)
        if 'prob_goal' in df.columns and 'position' in df.columns:
            for position in ['GK', 'DEF', 'MID', 'FWD']:
                pos_df = df[df['position'] == position]
                if len(pos_df) > 5:  # Only check if we have enough players
                    # Count unique prob_goal values
                    unique_probs = pos_df['prob_goal'].nunique()
                    total_players = len(pos_df)

                    # If all players have identical value, it's position averaging
                    if unique_probs == 1:
                        common_value = pos_df['prob_goal'].iloc[0]
                        raise ValueError(
                            f"POSITION-LEVEL AVERAGING DETECTED for {position}: "
                            f"All {total_players} players have identical prob_goal={common_value:.6f}. "
                            f"This indicates a critical data quality bug where player-specific betting odds "
                            f"have been averaged to position-level values. "
                            f"Check data_merger.py for fillna() or groupby('position') operations. "
                            f"Expected: >30% diversity (at least {int(total_players * 0.3)} unique values)."
                        )

                    # Also warn if diversity is suspiciously low
                    diversity_ratio = unique_probs / total_players
                    if diversity_ratio < 0.30:
                        logger.warning(
                            f"LOW DIVERSITY WARNING for {position}: "
                            f"Only {unique_probs} unique prob_goal values for {total_players} players "
                            f"({diversity_ratio:.1%} diversity). Expected >30% for real betting odds. "
                            f"This may indicate partial position averaging or poor name matching."
                        )

        # Percentages must be in [0, 100]
        pct_fields = ['selected_by_percent', 'chance_of_playing_next_round']
        for field in pct_fields:
            if field in df.columns:
                if ((df[field] < 0) | (df[field] > 100)).any():
                    invalid_players = df[(df[field] < 0) | (df[field] > 100)]['player_name'].tolist()[:5]
                    raise ValueError(
                        f"Invalid percentage values for '{field}' (not in [0,100]) for players: {invalid_players}"
                    )

        # Minutes must be in [0, 90] per game
        if 'minutes' in df.columns:
            # Assuming this is total minutes, check it's not negative
            if (df['minutes'] < 0).any():
                invalid_players = df[df['minutes'] < 0]['player_name'].tolist()
                raise ValueError(f"Invalid minutes (<0) for players: {invalid_players}")

        # Fixture difficulty must be in [1, 5]
        if 'fixture_difficulty' in df.columns:
            if ((df['fixture_difficulty'] < 1) | (df['fixture_difficulty'] > 5)).any():
                invalid_players = df[(df['fixture_difficulty'] < 1) | (df['fixture_difficulty'] > 5)]['player_name'].tolist()[:5]
                raise ValueError(
                    f"Invalid fixture_difficulty (not in [1,5]) for players: {invalid_players}"
                )

        # Model scores must be positive
        score_fields = ['model_score', 'score']
        for field in score_fields:
            if field in df.columns:
                if (df[field] <= 0).any():
                    invalid_players = df[df[field] <= 0]['player_name'].tolist()[:5]
                    raise ValueError(
                        f"Invalid {field} (<=0) for players: {invalid_players}. "
                        f"All scores must be positive."
                    )

    @classmethod
    def _validate_position_requirements(cls, df: pd.DataFrame) -> None:
        """
        Validate position-specific data requirements.

        Args:
            df: DataFrame to validate

        Raises:
            ValueError: If position-specific requirements are not met
        """
        if 'position' not in df.columns:
            return  # Can't validate without position data

        positions = df['position'].unique()

        for position in positions:
            if position not in cls.POSITION_REQUIREMENTS:
                continue  # Skip unknown positions

            position_df = df[df['position'] == position]
            required_fields = cls.POSITION_REQUIREMENTS[position]

            # Check if position-specific fields exist for this position
            for field in required_fields:
                if field in position_df.columns:
                    null_count = position_df[field].isna().sum()
                    if null_count > 0:
                        missing_players = position_df[position_df[field].isna()]['player_name'].tolist()[:3]
                        raise ValueError(
                            f"Position {position} requires field '{field}' but has {null_count} missing values. "
                            f"Players: {missing_players}"
                        )

    @classmethod
    def validate_player(cls, player_data: Dict, purpose: str = 'general') -> None:
        """
        Validate a single player's data.

        Args:
            player_data: Dictionary containing player data
            purpose: Purpose of validation ('general', 'captain', 'transfer')

        Raises:
            ValueError: If required data is missing or invalid
        """
        # Convert to DataFrame for consistent validation
        df = pd.DataFrame([player_data])
        cls.validate_data(df, purpose=purpose)

    @classmethod
    def get_missing_fields(cls, df: pd.DataFrame, model_type: str = 'lstm') -> Set[str]:
        """
        Get list of missing required fields without raising an error.

        Args:
            df: DataFrame to check
            model_type: Type of model being used

        Returns:
            Set of missing field names
        """
        required_fields = cls.CORE_FIELDS.copy()

        if model_type in ['lstm', 'hybrid']:
            required_fields.update(cls.LSTM_FIELDS)

        required_fields.update(cls.ODDS_FIELDS)
        required_fields.update(cls.TEAM_STRENGTH_FIELDS)

        return required_fields - set(df.columns)

    @classmethod
    def check_lstm_readiness(cls, df: pd.DataFrame) -> bool:
        """
        Check if data is ready for LSTM predictions.

        Args:
            df: DataFrame to check

        Returns:
            True if data meets LSTM requirements, False otherwise
        """
        try:
            cls.validate_data(df, model_type='lstm')
            return True
        except ValueError as e:
            logger.warning(f"Data not ready for LSTM: {e}")
            return False


def validate_before_scoring(df: pd.DataFrame, scorer_type: str) -> pd.DataFrame:
    """
    Validate data before applying any scoring model.

    Args:
        df: DataFrame to validate and potentially filter
        scorer_type: Type of scorer being used

    Returns:
        Validated DataFrame (may have fewer rows if invalid players removed)

    Raises:
        ValueError: If no valid players remain after validation
    """
    # Validate the entire dataset
    DataRequirements.validate_data(df, model_type=scorer_type)

    # Additional check: ensure we have enough players for a valid team
    if len(df) < 15:  # Minimum for a full squad
        raise ValueError(
            f"Only {len(df)} valid players remaining after validation. "
            f"Need at least 15 for a valid squad."
        )

    # Check we have players in all positions
    positions = df['position'].value_counts()
    if len(positions) < 4:
        raise ValueError(f"Missing some positions. Found: {positions.to_dict()}")

    if positions.get('GK', 0) < 2:
        raise ValueError(f"Need at least 2 goalkeepers, found {positions.get('GK', 0)}")
    if positions.get('DEF', 0) < 5:
        raise ValueError(f"Need at least 5 defenders, found {positions.get('DEF', 0)}")
    if positions.get('MID', 0) < 5:
        raise ValueError(f"Need at least 5 midfielders, found {positions.get('MID', 0)}")
    if positions.get('FWD', 0) < 3:
        raise ValueError(f"Need at least 3 forwards, found {positions.get('FWD', 0)}")

    return df