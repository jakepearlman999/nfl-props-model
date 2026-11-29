# nfl-props-model

Projections for six NFL player props (receptions, receiving yards, rushing attempts, rushing yards, passing attempts, passing yards), rebuilt every day from public [nflverse](https://github.com/nflverse) data by a GitHub Action. The website reads `data/projections.json`.

**For fun and learning, not betting advice.**

## How it works

Opportunity × efficiency, all from games played before the one being projected:

1. **Team volume.** Expected team pass attempts and carries = linear model of the team's recent volume, the opponent's volume allowed, the team's point spread and the game total (coefficients fit on 2022-24).
2. **Player share.** The player's share of team targets, carries or pass attempts, using decayed history: each game back counts 0.75 as much, and last season counts 0.25 as much on top. Shares are shrunk toward the position average with one pseudo-game.
3. **Efficiency.** Catch rate and yards per target, carry and attempt, shrunk toward the position average (20 targets, 40 carries, 80 attempts of prior).
4. **QB out.** If a regular starting QB is ruled Out or Doubtful, the next QB inherits his attempt share.
5. **Distributions.** Counts use a negative binomial; receiving and rushing yards a gamma; passing yards a normal. Probabilities are then recalibrated with a logistic fit (the raw model was 2–3× too confident), and receiving and rushing probabilities are capped to 30–60% because extreme calls were badly overconfident in the tuning seasons.

Every parameter is in `model/params.json`. Players listed Out or Doubtful on the official injury report are excluded; Questionable players are kept and flagged.

## How well it does (honest version)

Tuned on 2022–24; judged walk-forward on 2025 and 2026 through week 12 (games the tuning never saw). No historical sportsbook prop lines were available for this first test, so the "line" is the player's last-8-game average rounded to .5. **This is not yet a test against the market.** The market test uses saved real lines and is the next step.

| Market | Test games | Model MAE | Last-8 avg MAE | Accuracy at line | Always-pick-common-side | Log-loss gain vs base rate (95% CI) |
|---|---|---|---|---|---|---|
| Pass attempts | 960 | 8.11 | 8.84 | 61.8% | 50.2% | +0.025 (+0.009 to +0.039) |
| Pass yards | 960 | 67.8 | 69.9 | 56.2% | 50.9% | +0.021 (+0.008 to +0.032) |
| Receptions | 3,671 | 1.73 | 1.74 | 58.4% | 59.0% | +0.007 (+0.002 to +0.012) |
| Receiving yards | 3,671 | 24.3 | 24.6 | 59.8% | 60.6% | +0.003 (+0.001 to +0.006) |
| Rush attempts | 1,328 | 4.39 | 4.44 | 58.4% | 55.1% | +0.007 (−0.003 to +0.017) |
| Rush yards | 1,328 | 26.2 | 27.0 | 58.1% | 58.8% | +0.005 (−0.003 to +0.012) |

Quarterback volume is where the model clearly adds information over a naive line. For receivers and running backs the signal is small.

## Against real sportsbook lines (2026 weeks 1-11)

Closing lines from DraftKings, FanDuel and Pinnacle (OddsPapi history), main line per player-prop, margin removed. 7,319 player-props after removing implausible lines (minimum line per market; within 35% of the cross-book median). Error bars are bootstrapped by game.

| Market | Props | Model log loss minus market (negative = model better) | 95% CI |
|---|---|---|---|
| Pass attempts | 320 | +0.002 | −0.010 to +0.014 |
| Pass yards | 613 | +0.005 | −0.007 to +0.017 |
| Receiving yards | 2,537 | +0.003 | −0.008 to +0.013 |
| Receptions | 2,571 | +0.009 | −0.003 to +0.022 |
| Rush yards | 838 | +0.017 | −0.002 to +0.036 |
| Rush attempts | 440 | +0.032 | +0.014 to +0.051 |

**Verdict: the model does not beat closing lines.** Combining the model with the market (fit weeks 1-6, tested weeks 7-11), the model's weight is 0.04 (95% CI −0.38 to +0.43) and the combination beats the market by only 0.0005 in log loss. Betting model edges at the best closing price of the three books: about breakeven (−0.1% to +3%, CIs include zero).

**Open question, being tested forward:** at *opening* prices, receiving + passing props with a 6%+ model edge returned +6.6% (95% CI +0.8% to +12.4%). Several strategies were tried, so this could be luck. Pre-registered forward test from Week 13 on: receiving and passing props only, model edge ≥ 6% at the best price in the Tuesday snapshot, one bet per player-prop, graded at season's end. Rushing props are shown but excluded from the test (clearly worse than the market).

Tried and dropped: redistributing an injured receiver's or running back's share to teammates (made projections worse; the heavy recency weighting already adapts within a game or two).

## Layout

- `model/run_projections.py`: the production script (`--replay 2026 11` re-projects a past week for checking)
- `model/params.json`: fitted parameters
- `research/`: the backtest code and results (`download.sh` fetches the data; then `prep_nfl.py`, `final_nfl.py`; `market_test.py` needs the private line history)
- `data/projections.json`: today's projections (`means` already include the distribution scale)

Data: nflverse (CC-BY 4.0), ESPN game lines.
