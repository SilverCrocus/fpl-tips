# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Package Management
- This project uses `uv` for package management (lightning-fast Python package installer)
- To run any Python file: `uv run filename.py` (not `python filename.py`)
- To add dependencies: `uv add package-name` (not `pip install`)
- To add dev dependencies: `uv add --dev package-name`
- To sync dependencies: `uv sync`

## Common Development Commands

### Running the Application
```bash
# Primary CLI Commands (via fpl.py entry point)
uv run fpl.py fetch                       # Fetch latest FPL/odds data + retrain models
uv run fpl.py my-team 7954125             # Analyze FPL team by ID with recommendations
uv run fpl.py quick-build                 # Quickly build optimal team (default: xgboost scorer)
uv run fpl.py quick-build --budget 98.5   # Custom budget
uv run fpl.py quick-build --scorer lstm   # Use different scorer (lstm/xgboost/hybrid/rule-based)

# Additional CLI Commands
uv run fpl.py status                      # Check system status and API limits
uv run fpl.py fetch-data                  # Fetch data only (no training)
uv run fpl.py fetch-data --gameweek 10    # Fetch specific gameweek
uv run fpl.py recommend                   # Get player recommendations
uv run fpl.py recommend --position MID --max-price 10.0 --top 5
uv run fpl.py build-team                  # Interactive team builder
uv run fpl.py load-team my_team           # Load saved team configuration
uv run fpl.py backtest                    # Run backtesting
uv run fpl.py backtest --start-gw 5 --end-gw 20
uv run fpl.py search "player_name"        # Search for players
uv run fpl.py captain                     # Captain recommendations
uv run fpl.py differentials               # Find differential picks

# Model Training Commands
uv run python -m src.main train-lstm      # Train LSTM model
uv run python -m src.main train-xgboost --positions MID FWD  # Train XGBoost for specific positions
```

### Testing
```bash
uv run pytest                             # Run integration test
uv run pytest tests/test_integration.py -v  # Run integration test with verbose output
# Integration test validates: fetch → my-team → quick-build workflow
```

### Code Quality
```bash
uv run black src/                         # Format code
uv run ruff src/                          # Lint code
uv run black . --check                    # Check formatting without modifying
```

## Project Architecture

This is a Fantasy Premier League (FPL) recommendation system that combines:
- Real-time FPL API data
- TAB betting odds from The Odds API
- Machine learning models for player scoring (LSTM, XGBoost, rule-based)
- Mixed Integer Linear Programming (MILP) for team optimization

### Key Components

1. **Data Collection** (`src/data/`)
   - `fpl_api.py`: Fetches official FPL data (players, fixtures, gameweeks)
   - `odds_api.py`: Gets player goal scorer odds from TAB bookmaker
   - `data_merger.py`: Unifies FPL and odds data
   - `name_matcher.py`: Fuzzy matching between FPL and bookmaker player names
   - `sequence_builder.py`: Creates sequences for LSTM training
   - `xgboost_features.py`: Feature engineering for XGBoost models
   - `clean_sheet_features.py`: Clean sheet probability features

2. **Models** (`src/models/`)
   - `rule_based_scorer.py`: Position-specific scoring formulas
   - `lstm_scorer.py`: LSTM neural network for predictions
   - `lstm_predictor.py`: LSTM model wrapper with sequence handling
   - `xgboost_scorer.py`: XGBoost binary classifier for rare events
   - `xgboost_predictor.py`: XGBoost model with class weight handling
   - `train_lstm.py`: Training pipeline for LSTM
   - `train_xgboost.py`: Training pipeline for XGBoost
   - `optimizer.py`: MILP optimization for team selection
   - `backtester.py`: Historical performance validation
   - `validation_framework.py`: Model validation utilities
   - `temporal_validator.py`: Time-based validation

3. **Strategy Components** (`src/`)
   - `team_optimizer.py`: Optimal team building with constraints
   - `transfer_strategy.py`: Transfer recommendations
   - `chip_strategy.py`: Timing for chips (Triple Captain, Bench Boost, etc.)
   - `captain_scorer.py`: Captain selection logic
   - `my_team.py`: Team analysis and management
   - `milp_team_manager.py`: MILP-based team management

4. **CLI Interface**
   - `fpl.py`: Main entry point for all commands
   - `src/main.py`: CLI implementation with Click commands

### Data Flow
1. FPL API → Player stats, fixtures, gameweek data
2. TAB Odds API → Goal scorer probabilities
3. Data merger → Combined dataset with predictions
4. Scorer model → Player ratings (rule-based, LSTM, or XGBoost)
5. MILP optimizer → Optimal team selection
6. CLI → User recommendations

## Important Technical Details

### API Keys and Rate Limits
- The Odds API key must be configured in the `.env` file as `ODDS_API_KEY`
- Quota: 20,000 requests total
- Optimization: Only fetches TAB odds (saves 90% of API calls vs all bookmakers)
- TAB is the preferred bookmaker; falls back to bet365 if TAB unavailable

### Caching Strategy
- API responses cached in `cache/` directory with timestamps
- Cache TTL: 24 hours (configurable)
- SQLite database for persistent storage: `data/fpl_data.db`
- Database tables: `player_gameweek_stats`, `player_odds`, `player_scores`

### MILP Optimization Constraints
- Budget: £100M (configurable via --budget flag)
- Formation: Valid FPL formations (3-5-2, 4-4-2, 4-3-3, 5-4-1, etc.)
- Max 3 players per team
- Position limits: 2 GK, 5 DEF, 5 MID, 3 FWD
- Transfer constraints: Free transfers, hit costs, wildcard availability

### Position-Specific Scoring Weights (config/scoring_weights.json)
- **GK**: Clean sheets (2.0x), saves (0.5x), team_elo (0.001x), fixture_difficulty (-0.3x)
- **DEF**: Clean sheets (2.5x), assists (1.5x), expected_assists_per_90 (1.5x)
- **MID**: Goals (2.5x), xG (2.0x), creativity (0.002x), threat (0.002x), ICT_per_90 (0.02x)
- **FWD**: Goals (3.0x), xG (2.5x), goal_involvement (1.5x), threat (0.002x)

## File Organization
- `src/`: Source code (data fetching, models, strategies, CLI)
  - `src/data/`: Data fetching and processing
  - `src/models/`: ML models and training pipelines
  - `src/features/`: Feature engineering utilities
- `config/`: Configuration files (scoring_weights.json, xgboost_params.json)
- `models/`: Trained ML model weights (lstm/, xgboost/)
- `data/`: SQLite database (fpl_data.db) and data files
- `tests/`: Integration test (test_integration.py)
- `cache/`: API response caching (24h TTL)
- `logs/`: Application logs (rotating, with timestamps)
- `teams/`: Saved team configurations (JSON format)

## Environment Variables
Required in `.env`:
- `ODDS_API_KEY`: The Odds API key for fetching betting data (no fallback values)
- Do not add default values as fallback - actually fix errors instead of using fallback logic or backwards compatibility

## Scorer Types
Four scorer implementations available (use --scorer flag):
- `xgboost`: XGBoost binary classifier for rare event detection (handles sparse data)
- `lstm`: LSTM neural network trained on historical data
- `hybrid`: Combines LSTM predictions with rule-based scoring
- `rule-based`: Position-specific weighted formulas using config/scoring_weights.json

## Model Training
### XGBoost Training
XGBoost uses binary classification to handle sparse data (e.g., GK/DEF rarely score):
- Creates binary targets: `has_return` (5+ points), `will_score`, `is_haul` (10+ points)
- Implements class weights to handle imbalance (25x for GK/DEF, 4.5x for MID/FWD)
- Train with: `uv run python -m src.main train-xgboost --positions MID FWD`

### LSTM Training
LSTM uses sequence modeling for temporal patterns:
- Requires historical data in `data/fpl_data.db`
- Uses 5-game sequences for prediction
- Train with: `uv run python -m src.main train-lstm`