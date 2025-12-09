# FPL Tips v2 - Weekly Workflow

Simple commands to run each week before the FPL deadline.

## Quick Reference

```bash
# Your team ID
TEAM_ID=7954125

# Fetch latest data (refreshes API data)
uv run fpl.py v2-fetch

# Quick analysis (1 minute)
uv run fpl.py v2-quick

# Full analysis with your team (3 minutes)
uv run fpl.py v2-analyze $TEAM_ID

# Deep analysis (5 minutes, 50k sims)
uv run fpl.py v2-deep $TEAM_ID
```

## Weekly Schedule

### Thursday/Friday (After press conferences)
```bash
# 1. Refresh data and check for injury news
uv run fpl.py v2-fetch
uv run fpl.py v2-quick

# 2. Get captain recommendations
uv run fpl.py v2-captain $TEAM_ID

# 3. Check transfer targets
uv run fpl.py v2-transfers $TEAM_ID
```

### Saturday (Before deadline)
```bash
# Full deep analysis with 50k simulations
uv run fpl.py v2-deep $TEAM_ID
```

---

## Detailed Commands

### 1. Quick Analysis (Top Picks)
```bash
uv run python -c "
from src.v2 import FPLOrchestrator
o = FPLOrchestrator(n_simulations=10000)
o.initialize()
a = o.analyze_gameweek()
o.print_summary(a)
"
```

### 2. Captain Pick for Your Team
```bash
uv run python -c "
from src.v2 import FPLOrchestrator
from src.v2.optimizer import CaptainSelector
import requests

TEAM_ID = 7954125

# Get your squad
picks = requests.get(f'https://fantasy.premierleague.com/api/entry/{TEAM_ID}/event/15/picks/').json()
squad = [p['element'] for p in picks['picks']]

# Run analysis
o = FPLOrchestrator(n_simulations=20000)
o.initialize()
a = o.analyze_gameweek()

# Captain recommendation
selector = CaptainSelector(mode='expected')
rec = selector.select([p for p in squad if p in a.simulations], a.simulations)
print(f'Captain: {rec.captain_name} ({rec.captain_xpts:.2f} xPts)')
print(f'Vice: {rec.vice_captain_name}')
print(f'Reasoning: {rec.reasoning}')
"
```

### 3. Transfer Suggestions
```bash
uv run python -c "
from src.v2 import FPLOrchestrator
import requests

TEAM_ID = 7954125

# Get your squad
picks = requests.get(f'https://fantasy.premierleague.com/api/entry/{TEAM_ID}/event/15/picks/').json()
squad = [p['element'] for p in picks['picks']]

# Run analysis
o = FPLOrchestrator(n_simulations=15000)
o.initialize()
a = o.analyze_gameweek()

# Find weakest player
players = o.data_loader.players
worst = min([(p, a.simulations[p].expected_points) for p in squad if p in a.simulations], key=lambda x: x[1])
worst_player = players[worst[0]]
print(f'Weakest: {worst_player.web_name} ({worst[1]:.2f} xPts)')

# Best replacement
targets = a.top_picks[
    (a.top_picks['position'] == worst_player.position) &
    (~a.top_picks['player_id'].isin(squad))
].head(3)
print(f'\\nReplacements:')
for _, t in targets.iterrows():
    print(f'  {t[\"name\"]} ({t[\"team\"]}) £{t[\"price\"]:.1f} - {t[\"xPts\"]:.2f} xPts')
"
```

### 4. Full Deep Analysis
```bash
uv run python -c "
from src.v2 import FPLOrchestrator
from src.v2.optimizer import CaptainSelector
import requests
import numpy as np

TEAM_ID = 7954125

# Get your squad
picks = requests.get(f'https://fantasy.premierleague.com/api/entry/{TEAM_ID}/event/15/picks/').json()
squad = [p['element'] for p in picks['picks']]

# Deep analysis
o = FPLOrchestrator(n_simulations=50000)
o.initialize()
a = o.analyze_gameweek()
players = o.data_loader.players

print('='*60)
print('YOUR SQUAD')
print('='*60)
for pid in squad:
    if pid in a.simulations and pid in players:
        s = a.simulations[pid]
        p = players[pid]
        print(f'{p.web_name:<15} {s.expected_points:.2f} xPts | Floor {s.floor_10:.0f} | Ceiling {s.ceiling_90:.0f} | Haul {s.p_haul*100:.0f}%')

print('\\n' + '='*60)
print('CAPTAIN ANALYSIS')
print('='*60)
squad_sims = [p for p in squad if p in a.simulations]
top2 = sorted(squad_sims, key=lambda x: a.simulations[x].expected_points, reverse=True)[:2]
for pid in top2:
    s = a.simulations[pid]
    p = players[pid]
    dist = s.points_distribution * 2
    print(f'{p.web_name} as captain:')
    print(f'  EV: {s.expected_points*2:.2f} | P(10+): {np.mean(dist>=10)*100:.0f}% | P(20+): {np.mean(dist>=20)*100:.0f}%')
"
```

---

## Understanding the Output

### Key Metrics
| Metric | Meaning |
|--------|---------|
| **xPts** | Expected points from 50k simulations |
| **Floor** | 10th percentile (bad gameweek) |
| **Ceiling** | 90th percentile (great gameweek) |
| **Haul%** | Probability of 10+ points |
| **Blank%** | Probability of ≤2 points |

### Captain Decision Guide
- **Safe pick**: Highest xPts
- **Differential**: Highest ceiling with lower ownership
- **Ceiling chaser**: Highest P(20+ points) as captain

### Transfer Priority
1. Replace players with <3 xPts
2. Target players from teams with easy fixtures (difficulty ≤2)
3. Look for value (high xPts per £)

---

## Troubleshooting

### "No fixtures found"
The gameweek hasn't started yet or data not available. Wait until fixtures are announced.

### Slow performance
Reduce simulations: `n_simulations=10000` for quick analysis.

### Cache issues
```bash
uv run python -c "from src.v2.data import CacheManager; CacheManager().clear_all()"
```
