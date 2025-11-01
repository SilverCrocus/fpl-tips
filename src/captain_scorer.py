"""
Centralized captain scoring module for consistent scoring across the application
"""
import pandas as pd


def calculate_captain_selection_score(player, consider_effective_ownership: bool = True, scorer=None, data=None) -> dict:
    """Calculate captain-specific scores using VARIANCE for risk assessment

    This function uses variance to penalize volatile players, making captain selection
    favor consistent performers over risky differential picks.

    Args:
        player: Player data (Series or dict)
        consider_effective_ownership: Whether to factor in ownership differential
        scorer: Optional scorer object (unused, kept for backward compatibility)
        data: Optional data DataFrame (unused, kept for backward compatibility)

    Returns:
        Dict with:
            - 'selection_score': Variance-adjusted captain score
            - 'expected_captain_points': Raw expected points * 2
            - 'variance': Points variance (risk metric)
            - 'risk_level': 'low', 'medium', or 'high'

    Raises:
        ValueError: If required fields are missing or player is unsuitable for captaincy
    """
    # Goalkeepers should never be captain
    if "position" in player and player["position"] == "GK":
        raise ValueError(
            f"Goalkeeper {player.get('player_name', 'unknown')} cannot be selected as captain. "
            "Goalkeepers rarely score and are not suitable captain choices."
        )

    # Use unified expected points calculation with variance
    from src.my_team import TeamAnalyzer

    # Calculate expected points with variance
    result = TeamAnalyzer.calculate_expected_points_with_variance(player)

    base_fpl_points = result['expected_points']
    variance = result['variance']

    # Captain gets 2x points in FPL
    captain_points = base_fpl_points * 2
    tc_points = base_fpl_points * 3

    # Variance-adjusted captain score
    # Penalize high-variance (risky) players to avoid captain blanks
    # Lower variance = more consistent = better captain

    # Risk categorization
    if variance < 10:
        risk_level = 'low'
        variance_penalty = 1.0  # No penalty for consistent players
    elif variance < 25:
        risk_level = 'medium'
        variance_penalty = 0.95  # 5% penalty for moderate risk
    else:
        risk_level = 'high'
        variance_penalty = 0.85  # 15% penalty for volatile players

    # Start with captain points
    selection_score = captain_points * variance_penalty

    # Apply ownership adjustments if desired
    if consider_effective_ownership:
        # Ownership differential strategy
        if "selected_by_percent" in player:
            ownership = float(player["selected_by_percent"])

            # Template picks (>50% ownership): small penalty
            # Reasoning: Everyone else has them, less differential value
            if ownership > 50:
                selection_score *= 0.97  # 3% penalty for template picks

            # Differential picks (<10% ownership): bonus for upside
            # BUT: Only if low-medium variance (don't chase risky differentials)
            elif ownership < 10 and risk_level in ['low', 'medium']:
                selection_score *= 1.08  # 8% bonus for safe differential
            elif ownership < 10 and risk_level == 'high':
                # Risky differential: no bonus (already penalized by variance)
                pass

        # Injury doubt penalty
        if "chance_of_playing_next_round" in player:
            chance = float(player["chance_of_playing_next_round"])
            if chance < 75:
                # Exponential penalty for injury risk
                injury_penalty = (chance / 100) ** 1.5  # Squared penalty
                selection_score *= injury_penalty

    # Log validation for key players
    import logging
    logger = logging.getLogger(__name__)
    player_name = player.get('player_name', 'Unknown')

    if player_name in ['Haaland', 'Salah', 'Saka', 'Palmer'] or base_fpl_points > 8:
        logger.info(
            f"Captain scoring for {player_name}: "
            f"base={base_fpl_points:.1f}, captain={captain_points:.1f}, "
            f"variance={variance:.1f} ({risk_level} risk), "
            f"selection_score={selection_score:.1f}"
        )

    # Check invariants
    if abs(captain_points - base_fpl_points * 2) > 0.01:
        logger.warning(f"Captain points invariant violated for {player_name}")
    if abs(tc_points - base_fpl_points * 3) > 0.01:
        logger.warning(f"Triple Captain points invariant violated for {player_name}")

    # Return comprehensive captain evaluation
    return {
        'selection_score': round(selection_score, 2),  # Variance-adjusted score for ranking
        'expected_captain_points': round(captain_points, 2),  # Raw expected points * 2
        'expected_points': round(base_fpl_points, 2),  # Base expected points
        'variance': round(variance, 2),  # Points variance (risk metric)
        'risk_level': risk_level,  # 'low', 'medium', or 'high'
        'data_source': result.get('data_source', 'unknown')  # Where predictions came from
    }


# Keep backward compatibility
def calculate_captain_score(player, consider_effective_ownership: bool = True) -> float:
    """Legacy function for backward compatibility - returns selection score"""
    result = calculate_captain_selection_score(player, consider_effective_ownership)
    return result['selection_score']


def is_premium_captain(player, price_threshold: float = 10.5, ownership_threshold: float = 30.0) -> bool:
    """Determine if a player is considered a premium captain option

    A premium captain is defined by:
    - High price (typically >= £10.5m)
    - High ownership (typically >= 30%)
    - Or being in top price bracket for their position

    Args:
        player: Player data (Series or dict)
        price_threshold: Minimum price to be considered premium
        ownership_threshold: Minimum ownership % to be considered premium

    Returns:
        True if player is a premium captain option
    """
    # Check price
    if "price" in player and float(player["price"]) >= price_threshold:
        return True

    # Check ownership
    if "selected_by_percent" in player and float(player["selected_by_percent"]) >= ownership_threshold:
        return True

    # Position-specific premium thresholds
    position_thresholds = {
        "FWD": 9.0,  # Premium forwards are typically £9m+
        "MID": 10.0,  # Premium mids are typically £10m+
        "DEF": 6.5,  # Premium defenders are typically £6.5m+
        "GK": 5.5    # Premium goalkeepers are typically £5.5m+
    }

    if "position" in player and "price" in player:
        position = player["position"]
        if position in position_thresholds:
            if float(player["price"]) >= position_thresholds[position]:
                # Also check they have decent ownership or form
                if "selected_by_percent" in player and float(player["selected_by_percent"]) >= 15.0:
                    return True
                if "form" in player and float(player["form"]) >= 6.0:
                    return True

    return False


def validate_scoring_invariants(base_score: float, captain_score: float, triple_captain_score: float) -> dict:
    """Validate that scoring invariants are maintained

    Args:
        base_score: Base expected FPL points
        captain_score: Expected points when captained (should be 2x base)
        triple_captain_score: Expected points with Triple Captain (should be 3x base)

    Returns:
        Dict with validation results and any issues found
    """
    issues = []

    # Check captain scoring (should be 2x base)
    expected_captain = base_score * 2
    captain_diff = abs(captain_score - expected_captain)
    if captain_diff > 0.1:  # Allow small floating point differences
        issues.append(
            f"Captain score mismatch: expected {expected_captain:.1f}, got {captain_score:.1f}"
        )

    # Check triple captain scoring (should be 3x base)
    expected_tc = base_score * 3
    tc_diff = abs(triple_captain_score - expected_tc)
    if tc_diff > 0.1:  # Allow small floating point differences
        issues.append(
            f"Triple Captain mismatch: expected {expected_tc:.1f}, got {triple_captain_score:.1f}"
        )

    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "base_score": base_score,
        "captain_score": captain_score,
        "triple_captain_score": triple_captain_score,
        "expected_captain": expected_captain,
        "expected_tc": expected_tc
    }


def get_captain_recommendations(
    team_data: pd.DataFrame,
    top_n: int = 3,
    consider_effective_ownership: bool = True,
    scorer=None,
    data=None
) -> list[dict]:
    """Get top captain recommendations for a team

    Args:
        team_data: DataFrame with team players
        top_n: Number of captain options to return
        consider_effective_ownership: Whether to consider ownership in scoring

    Returns:
        List of captain recommendations with scores
    """
    # Filter out goalkeepers (they should never be captain)
    candidates = team_data[team_data["position"] != "GK"].copy()

    if candidates.empty:
        return []

    # Calculate captain scores for all candidates
    captain_results = candidates.apply(
        lambda row: calculate_captain_selection_score(row, consider_effective_ownership, scorer, data),
        axis=1
    )
    candidates["captain_score"] = captain_results.apply(lambda x: x['selection_score'])
    candidates["expected_captain_points"] = captain_results.apply(lambda x: x['expected_captain_points'])
    candidates["expected_points"] = captain_results.apply(lambda x: x['expected_points'])

    # Get top N candidates - sort by expected captain points for intuitive ranking
    top_candidates = candidates.nlargest(top_n, "expected_captain_points")

    # Format results
    recommendations = []
    for _, player in top_candidates.iterrows():
        # Validate required fields
        required_fields = ['player_id', 'player_name', 'position', 'model_score',
                          'form', 'fixture_difficulty', 'prob_goal', 'selected_by_percent']
        for field in required_fields:
            if field not in player:
                raise ValueError(f"Missing required field '{field}' for player recommendation")

        # Validate scoring invariants
        base_pts = player["expected_points"]
        captain_pts = player["expected_captain_points"]
        tc_pts = base_pts * 3

        validation = validate_scoring_invariants(base_pts, captain_pts, tc_pts)
        if not validation["valid"]:
            import logging
            logger = logging.getLogger(__name__)
            logger.warning(f"Scoring validation failed for {player['player_name']}: {validation['issues']}")

        recommendations.append({
            "player_id": player["player_id"],
            "player_name": player["player_name"],
            "team": player.get("team_name", player.get("team")),  # Allow fallback for team name only
            "position": player["position"],
            "captain_score": player["captain_score"],  # Selection score for ranking
            "selection_score": player["captain_score"],  # More explicit name
            "expected_captain_points": player["expected_captain_points"],  # Actual expected FPL points
            "expected_points": player["expected_points"],  # Base expected points
            "base_score": player["model_score"],
            "form": player["form"],
            "fixture_difficulty": player["fixture_difficulty"],
            "prob_goal": player["prob_goal"],
            "ownership": player["selected_by_percent"]
        })

    return recommendations