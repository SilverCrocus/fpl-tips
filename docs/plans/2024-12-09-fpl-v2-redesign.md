# FPL Tips v2.0 - Complete Redesign

**Date:** 2024-12-09
**Status:** Design Complete, Ready for Implementation
**Approach:** Clean slate rebuild on new branch

---

## Executive Summary

Complete architectural redesign of the FPL prediction system, moving from a fragmented approach (LSTM + XGBoost + rule-based weighted sums) to a unified **Monte Carlo Stacked Ensemble** that:

1. Predicts event probabilities (not points directly)
2. Runs correlated match-level simulations
3. Integrates betting odds at the probability level
4. Outputs probability distributions for risk-aware decisions

**Key Design Decisions:**
- Maximum predictive power (black box acceptable)
- Full FPL simulation backtesting
- All novel features implemented
- Stacked generalization for odds integration

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                      FPL TIPS v2.0                              │
│                "Monte Carlo Stacked Ensemble"                   │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  DATA LAYER                                                     │
│  ├── FPL API (players, fixtures, ownership)                     │
│  ├── Odds API (goalscorer, CS, match odds, Asian handicap)      │
│  ├── Historical CSV (2016-2024)                                 │
│  └── Scraped data (set pieces, lineups)                         │
│                                                                 │
│  FEATURE ENGINE                                                 │
│  ├── Standard: form, xG, xA, fixture difficulty, ICT            │
│  ├── xMins Model (rotation + manager coefficient)               │
│  ├── Set Piece Value (dynamic calculation)                      │
│  ├── Team Weakness by Zone (position-specific FDR)              │
│  ├── Ownership Delta (price prediction)                         │
│  ├── Finishing Skill (xG over/underperformance)                 │
│  └── Early Sub Risk, Fatigue, Referee Strictness                │
│                                                                 │
│  LAYER 1: EVENT MODELS (trained on 2016-2024, no odds)          │
│  ├── Dixon-Coles Match Score Model                              │
│  ├── Hierarchical Goal/Assist Share Models                      │
│  ├── xMins Model (multi-class: 0, 1-59, 60-89, 90)              │
│  ├── Cards Model (Poisson)                                      │
│  ├── Saves Model (Tiered Poisson)                               │
│  └── Rare Events (OG, penalties)                                │
│                                                                 │
│  LAYER 2: ODDS INTEGRATOR (trained on 2024-25 only)             │
│  ├── Logit blending (not linear average)                        │
│  ├── Per-market debiasing (0.85x for goalscorer odds)           │
│  ├── Big delta heuristic (>15% = trust odds 80/20)              │
│  └── Cross-reference with xMins (substitute trap)               │
│                                                                 │
│  MONTE CARLO SIMULATOR (50,000 iterations)                      │
│  ├── Step 1: Simulate match scores (Dixon-Coles)                │
│  ├── Step 2: Derive team events (SoT, saves)                    │
│  ├── Step 3: Simulate base minutes                              │
│  ├── Step 4: Adjust minutes (conditional on goals, red cards)   │
│  ├── Step 5: Distribute goals (hierarchical share model)        │
│  ├── Step 6: Distribute assists (mask scorer)                   │
│  ├── Step 7: Calculate clean sheets                             │
│  ├── Step 8: Calculate BPS (events + baseline + noise)          │
│  ├── Step 9: Award bonus points (rank within match)             │
│  └── Step 10: Sum FPL points                                    │
│                                                                 │
│  OUTPUT LAYER                                                   │
│  ├── Captain Selector (E[pts] primary, floor tiebreaker)        │
│  ├── Squad Optimizer (discounted multi-GW MILP)                 │
│  ├── Transfer Ranker (marginal gain vs bench - FT value)        │
│  └── Chip Strategy (dynamic triggers, not hard-coded)           │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## Component Designs

### 1. Layer 1: Event Probability Models

**Match Score Model: Dixon-Coles**
- Bivariate Poisson with low-score correction
- Time decay on historical results
- Outputs: P(home=X, away=Y) probability matrix
- Derives: Team expected goals, shots on target

**Player Goal Model: Hierarchical Share**
```
Step 1: Match model predicts team scores N goals
Step 2: Share model predicts P(player scored | team scored)
Step 3: P(player goal) = Σ P(team=k) * P(player|team=k)
```
- Negative Binomial for FWD/MID
- Zero-Inflated for DEF (structural zeros)
- Inputs: xG share, position, set pieces, zone matchup

**Player Assist Model: Hierarchical Share**
- Same structure as goals
- ~15% of goals have no assist
- Mask goal scorer when sampling assister

**Minutes Model: Two-Stage Multi-Class**
```
Stage 1: P(starts) - Binary classifier
Stage 2: P(0 | 1-59 | 60-89 | 90) - Multi-class
```
- Critical: 60-minute threshold for CS/appearance points
- Inputs: rotation volatility, manager coefficient, fatigue, injury news

**Other Event Models:**
- Cards: Poisson (can get 2 yellows = red)
- Saves: Tiered Poisson (P(saves >= 3), P(saves >= 6))
- Own Goals: Rare event classifier (affects CS calculation)
- Penalties: P(awarded) × P(taker) × P(scores|takes)

**BPS Baseline Model:**
- Linear regression per position
- Varies by scoreline (0-0 = high DEF BPS, 5-0 = low DEF BPS)
- Add noise term ~ Normal(0, 3) for pass completion variance

---

### 2. Monte Carlo Simulator

**Flow (50,000 iterations per gameweek):**

```python
for sim in range(50_000):
    # MATCH LEVEL
    match_scores = sample_dixon_coles(fixtures)  # {fixture: (home, away)}
    shots_on_target = sample_sot(fixtures)
    own_goals = sample_own_goals(players)

    # Adjust goals for own goals
    for og in own_goals:
        match_scores[og.fixture][og.team] += 1  # Conceded

    # TEAM LEVEL
    saves = {team: sot[opponent] - goals_conceded[team] for team in teams}
    clean_sheets = {team: goals_conceded[team] == 0 for team in teams}

    # PLAYER LEVEL
    minutes = sample_minutes(players)  # 0, 1-59, 60-89, 90

    # Distribute goals to players (hierarchical)
    for fixture, (home_goals, away_goals) in match_scores.items():
        home_scorers = sample_multinomial(home_goals, home_players, goal_shares)
        away_scorers = sample_multinomial(away_goals, away_players, goal_shares)

    # Distribute assists (mask scorer)
    for goal in all_goals:
        if random() > 0.15:  # 85% have assist
            assister = sample_multinomial(1, teammates, assist_shares, mask=scorer)

    # Conditional minutes adjustment
    for player in players:
        if player.goals >= 2:
            minutes[player] = maybe_reduce(minutes[player])  # Early sub if haul

    # Red card effects
    for red_card in red_cards:
        minutes[red_card.player] = min(minutes[red_card.player], 89)
        sacrifice_attacker(red_card.team)

    # Calculate BPS
    for player in players:
        bps = event_bps(player) + baseline_bps(player, scoreline) + noise()

    # Award bonus (3/2/1 to top 3 BPS per match)
    for fixture in fixtures:
        top3 = rank_by_bps(fixture.players)[:3]
        bonus = {top3[0]: 3, top3[1]: 2, top3[2]: 1}

    # Sum FPL points
    for player in players:
        points[player][sim] = calculate_fpl_points(player, sim)

# OUTPUT: Probability distributions
for player in players:
    player.expected_points = mean(points[player])
    player.floor = percentile(points[player], 10)
    player.ceiling = percentile(points[player], 90)
    player.P_haul = sum(points[player] >= 10) / 50_000
    player.P_blank = sum(points[player] <= 2) / 50_000
```

**Implementation Notes:**
- Vectorize with NumPy (not Python loops)
- Use Numba for complex conditional logic
- Target: <2 seconds for 500 players × 50k sims on M4 Pro
- Develop with 10k sims, production at 50k

---

### 3. Layer 2: Odds Integrator

**Purpose:** Adjust event probabilities BEFORE Monte Carlo using betting odds.

**Odds Markets to Fetch:**
| Market | Adjusts | Debiasing |
|--------|---------|-----------|
| Anytime Goalscorer | P(goal) per player | 0.85x multiplier |
| Team Clean Sheet | P(cs) for GK/DEF | Normalize by sum |
| Asian Handicap | Team xG (most accurate) | 2-3% margin |
| Over/Under 2.5 | Total goals calibration | Normalize |
| Match Result (1X2) | Team strength backup | Normalize |

**Blending Method: Logit (not linear)**
```python
def logit(p):
    return log(p / (1 - p))

def inverse_logit(l):
    return 1 / (1 + exp(-l))

def blend_probabilities(p_stats, p_odds, weight=0.6):
    l_stats = logit(p_stats)
    l_odds = logit(p_odds)
    l_final = weight * l_stats + (1 - weight) * l_odds
    return inverse_logit(l_final)
```

**Big Delta Heuristic:**
```python
delta = abs(p_odds - p_stats)
if delta > 0.15:
    # Market knows something - trust odds more
    weight = 0.2  # 20% stats, 80% odds
else:
    weight = 0.6  # Normal blend
```

**Substitute Trap Prevention:**
```python
if predicted_minutes < 60:
    # Downgrade goalscorer odds significantly
    p_goal_adjusted = p_goal_odds * (predicted_minutes / 90)
```

**API Strategy:**
- Thursday: Cache main odds (~150 requests)
- Friday: Update if major news
- Saturday 10am: Panic update before deadline (~50 requests)
- Total: ~200 requests/GW, well within 250 budget

---

### 4. Output Layer

**Captain Selector:**
```python
def select_captain(xi_players, simulations):
    # Primary: Expected points
    expected = {p: mean(simulations[p]) for p in xi_players}

    # Tiebreaker: Floor (10th percentile)
    floor = {p: percentile(simulations[p], 10) for p in xi_players}

    # Sort by expected, use floor for ties
    ranked = sorted(xi_players, key=lambda p: (expected[p], floor[p]), reverse=True)

    return captain=ranked[0], vice_captain=ranked[1]

# Mode switch for late-season chasing:
# Use win_rate (% of sims as top scorer) instead of expected
```

**Squad Optimizer (MILP):**
```python
# Objective: Discounted multi-GW expected points
decay = 0.9
objective = sum(
    E[pts_gw] * (decay ** gw)
    for gw in range(1, horizon+1)
)

# Constraints
budget <= 100.0  # or current_value + bank
squad_size == 15
positions == {GK: 2, DEF: 5, MID: 5, FWD: 3}
max_per_team <= 3
valid_formation in [(3,4,3), (3,5,2), (4,3,3), (4,4,2), (4,5,1), (5,3,2), (5,4,1)]

# Modes
MAX_EXPECTED: maximize mean points
MAX_FLOOR: maximize 10th percentile (conservative)
MAX_CEILING: maximize 90th percentile (differential)
BALANCED: weighted combination

# Post-process: EO adjustment
if chasing_rival:
    penalize high_EO players
```

**Transfer Ranker:**
```python
def transfer_value(player_in, player_out, squad, horizon=5):
    # Calculate marginal gain accounting for auto-subs
    gain = sum(
        E[new_xi_gw] - E[old_xi_gw]
        for gw in range(1, horizon+1)
    )

    # Subtract free transfer value (~3 points)
    ft_cost = 3.0 if using_free_transfer else 4.0 + 3.0  # Hit + FT value

    # Add price factors (capped weight)
    price_value = min(0.5, price_rise_prob * 0.1 - price_fall_prob * 0.1)

    # Fixture swing bonus
    fixture_bonus = fixture_difficulty_delta * 0.5

    return gain - ft_cost + price_value + fixture_bonus
```

**Chip Strategy:**
```python
# Triple Captain
if E[captain_pts] * 3 > 25 and (is_dgw or elite_fixture):
    recommend_tc()

# Bench Boost
if sum(xMins_bench) > 240 and E[bench_pts] > 15:
    recommend_bb()

# Free Hit
if points_delta_vs_regular_team > 15:
    recommend_fh()

# Wildcard
if projected_5gw_delta > 20:
    recommend_wc()
```

---

### 5. Feature Engineering

**7A: xMins Model (replaces rotation volatility)**
```python
xMins = weighted_avg_mins_last_5 * availability_flag * manager_coef

manager_coef = {
    'Guardiola': 0.85,
    'Arteta': 0.95,
    'Slot': 1.0,
    'Dyche': 1.05,
}
```

**7B: Set Piece Value (dynamic)**
```python
set_piece_xA = (
    team_corners_per_90 * player_corner_share * 0.03 +
    team_fks_per_90 * player_fk_share * 0.05 +
    penalty_share * team_pens_per_90 * 0.76
)
```

**7C: Team Weakness by Zone (HIGHEST ALPHA)**
```python
zones = ['central', 'left_flank', 'right_flank', 'set_pieces']

weakness_score = xG_conceded[opponent][zone] / league_avg[zone]

# Player zone mapping
player_zones = {
    'left_winger': 'right_flank',  # Attacks opponent's right
    'right_winger': 'left_flank',
    'striker': 'central',
    'cam': 'central',
}

# Regress to mean until GW8 (small sample size)
if gameweek < 8:
    weakness_score = 0.7 * weakness_score + 0.3 * 1.0
```

**7E: Ownership Delta (for optimizer)**
```python
ownership_delta_1w = ownership_now - ownership_7_days_ago
transfer_velocity = transfers_in - transfers_out
price_rise_prob = 0.8 if transfer_velocity > threshold else 0.2

# Differential tiers
if ownership > 25: tier = 'template'
elif ownership > 10: tier = 'popular'
elif ownership > 3: tier = 'differential'
else: tier = 'punt'
```

**Finishing Skill (NEW)**
```python
finishing_skill = rolling_2_year(goals - xG) / games
xG_adjusted = xG * (1 + finishing_skill * 0.1)

# Son: +10% boost, Nunez: -10% penalty
```

**Early Sub Risk (NEW)**
```python
avg_sub_minute = mean(sub_minutes_last_10_games)
early_sub_risk = avg_sub_minute < 70
# Penalize floor calculation for these players
```

---

### 6. Backtesting Framework

**Three Levels:**
1. **Prediction Accuracy:** Brier, Log Loss, Top-N Precision, Kendall's Tau
2. **Decision Quality:** Captain hit rate, transfer ROI, chip timing
3. **Full FPL Simulation:** Multi-season, walk-forward, Monte Carlo noise

**Data Splits:**
```
Training:   2016/17 - 2021/22 (6 seasons)
Validation: 2022/23 (hyperparameter tuning)
Test:       2023/24 (final evaluation)
Live:       2024/25 (current season)
```

**Walk-Forward Protocol:**
```python
for gw in test_season_gameweeks:
    # Train only on data BEFORE this gameweek
    train_data = all_data[data.date < gw.date]

    # Predict
    predictions = model.predict(gw)

    # Evaluate
    metrics = evaluate(predictions, actuals[gw])

    # Update training data with new actuals
    train_data.append(actuals[gw])
```

**Cold Start (GW1-3):**
- Blend model with betting odds 50/50
- Use previous season's last 6 GWs as features
- Force proven assets from last season

**Overfitting Prevention:**
- Data decay factor (recent > old)
- Test across 3+ separate seasons
- Validate on Covid/non-Covid eras separately

**Benchmarks:**
- Average Manager: ~1,500 pts
- Top 10k: ~2,400 pts
- Top 1k: ~2,500 pts
- "Always Captain Haaland": naive baseline

---

## Implementation Plan

### Phase 1: Infrastructure (Week 1)
- [ ] Create new branch `feature/v2-monte-carlo`
- [ ] Set up new directory structure
- [ ] Implement data layer with caching
- [ ] Set up testing framework

### Phase 2: Layer 1 Models (Week 2-3)
- [ ] Dixon-Coles match score model
- [ ] Hierarchical goal/assist share models
- [ ] xMins multi-class model
- [ ] Supporting event models (cards, saves, etc.)

### Phase 3: Monte Carlo Simulator (Week 3-4)
- [ ] Vectorized simulation engine (NumPy/Numba)
- [ ] Correlated match-level logic
- [ ] BPS calculation with noise
- [ ] Performance optimization (<2s target)

### Phase 4: Layer 2 Odds Integration (Week 4)
- [ ] Odds API integration with caching
- [ ] Logit blending implementation
- [ ] Per-market debiasing
- [ ] Substitute trap prevention

### Phase 5: Output Layer (Week 5)
- [ ] Captain selector with modes
- [ ] MILP squad optimizer (PuLP)
- [ ] Transfer ranker with horizon
- [ ] Chip strategy advisor

### Phase 6: Feature Engineering (Week 5-6)
- [ ] xMins model with manager coefficients
- [ ] Set piece value calculation
- [ ] Team weakness by zone
- [ ] Finishing skill adjustment

### Phase 7: Backtesting (Week 6-7)
- [ ] FPL game simulator
- [ ] Walk-forward validation
- [ ] Multi-season testing
- [ ] Benchmark comparisons

### Phase 8: Integration & Polish (Week 7-8)
- [ ] CLI interface
- [ ] End-to-end testing
- [ ] Documentation
- [ ] Performance tuning

---

## Technical Requirements

**Hardware:** M4 Pro MacBook, 24GB RAM
**Python:** 3.12+
**Key Dependencies:**
- `numpy`, `numba` - Vectorized simulation
- `scipy` - Dixon-Coles optimization
- `lightgbm` - Event probability models
- `pulp` or `ortools` - MILP optimization
- `pandas` - Data manipulation
- `aiohttp` - Async API calls
- `pytest` - Testing

**API Budget:**
- Odds API: ~10k requests/month for FPL
- ~250 requests per gameweek
- Cache aggressively (Thursday + Saturday panic update)

---

## Success Metrics

**Model Quality:**
- Top-N Precision > 60% (captain in actual top 5)
- Kendall's Tau > 0.4 (rank correlation)
- Calibration error < 5% (probability accuracy)

**FPL Performance:**
- Simulated rank: Top 50k (first season)
- Target: Top 10k (with tuning)
- Beat "Always Captain Haaland" baseline by >50 pts

**System Performance:**
- Monte Carlo: <2s for full gameweek simulation
- End-to-end recommendation: <30s
- API usage: <250 requests/gameweek

---

## Risks & Mitigations

| Risk | Mitigation |
|------|------------|
| Dixon-Coles convergence issues | Fall back to independent Poisson |
| Insufficient odds data for Layer 2 | Use weighted average V1 until more data |
| Overfitting to historical patterns | Decay factor, multi-season validation |
| API quota exhaustion | Aggressive caching, panic update buffer |
| Simulation too slow | Numba JIT compilation, reduce to 10k sims |

---

## Appendix: Gemini Consultation Summary

Key insights from Gemini (used as second opinion throughout):

1. **Stacked Generalization** recommended over synthetic odds
2. **Hierarchical goals** (team → player) instead of independent prediction
3. **Logit blending** instead of linear average for odds
4. **Discounted multi-GW** horizon for optimizer
5. **Team Weakness by Zone** identified as highest-alpha feature
6. **Chasing State** dropped in favor of Game State Effects
7. **Walk-forward only** - never use k-fold for time series
