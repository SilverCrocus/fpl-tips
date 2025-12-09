# FPL Tips v2 - Weekly Workflow

One command. That's it.

## Your Weekly Command

```bash
uv run fpl.py v2-analyze 7954125
```

This gives you everything:
1. **Transfers to make** (5 recommended)
2. **Post-transfer lineup** (best formation)
3. **Captain pick** (auto-runs deep analysis if close)
4. **Summary** - ready for the gameweek

## What You'll See

```
============================================================
TRANSFERS TO MAKE - GW15
============================================================
┃ Out      ┃ → ┃ In        ┃ xPts ┃ Price ┃
│ Hartman  │ → │ J.Timber  │  4.5 │ £6.5m │
│ Rodon    │ → │ Keane     │  4.4 │ £4.6m │
│ ...      │   │ ...       │      │       │

Total xPts gain: +13.1

============================================================
YOUR LINEUP (after transfers)
============================================================
Formation: 4-3-3
Starting XI: 57.3 xPts

  DEF: J.Timber, Keane, Van de Ven, Tarkowski
  MID: B.Fernandes, Mbeumo, Ndiaye
  FWD: Haaland, Welbeck, Thiago

Bench: Rice, Roefs, Muñoz, Tavernier

============================================================
CAPTAIN
============================================================
⚠ Captain choice is close! Running deep analysis (50k sims)...

  Haaland: Wins 53.4% of simulations
  B.Fernandes: Wins 46.6% of simulations

👑 CAPTAIN: Haaland

============================================================
SUMMARY
============================================================
  1. Make 5 transfers (gain +13.1 xPts)
  2. Set lineup: 4-3-3
  3. Captain: Haaland

Done! You're ready for GW15.
```

## Options

```bash
# Fewer transfers (e.g., only 2 free transfers available)
uv run fpl.py v2-analyze 7954125 -n 2

# More simulations for accuracy
uv run fpl.py v2-analyze 7954125 -s 30000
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
