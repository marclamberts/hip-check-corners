# Hip Check: do corner markers see the ball and their man?

**Analytics Cup 2.0, Football: Defensive Positioning.** SkillCorner open data, A-League 2024/25, the two matches with body pose.

## Abstract

Coaches ask every marker at a corner to see both the ball and his man. Tracking data has no body orientation; with SkillCorner body pose, I label every defender in his box at the moment the corner is struck. Of 94 markers, 41% saw both and 41% were **ball-watching**, with their man behind their shoulders. A ball-watcher's man was more often goal-side of him already at the strike (56% against 13%). Among men not yet goal-side, his man got goal-side within 1.5 s far more often (47% against 12%; difference 35 points, 95% CI 14 to 56). A pitch-control model with a turn penalty barely moves (0.24 percentage points). Facing decides the duel, not the team's space.

## 1. Introduction

Set-piece tracking studies (Power et al., 2018; Shaw & Gopaladesikan, 2021) use positions and velocities. Body orientation has informed pass models (Arbués-Sangüesa et al., 2020), not corner marking.

Hypotheses, each comparing ball-watching with seeing ball and man:

- **H1.** A ball-watcher's man is more often goal-side of him at the strike.
- **H2.** Among men not yet goal-side, a ball-watcher's man gets goal-side more often within 1.5 s.
- **H3.** A ball-watcher's man gains more separation in 1 s.
- **H4.** Facing the wrong way costs the defending team space near goal.

## 2. Methods

1. **Corners.** From SkillCorner's dynamic events; the strike is the first frame the ball leaves the corner area above 8 m/s. Crossed if the ball reaches the box within 1.5 s, otherwise short.
2. **Chest direction.** Perpendicular to the shoulder plus hip line.
3. **What each defender sees.** Each outfield defender in his box, with pose, at the strike. In view = within 90° of the chest. His man = nearest attacker within 6 m. Labels: sees ball and man, ball-watching, man-watching, sees neither. Substituted players, frozen on the pitch in the tracking, are dropped.
4. **Outcomes.** Goal-side: the man is at least 0.5 m nearer the goal centre than the defender. Separation gain: change in distance over 1 s, adjusted for the distance at the strike.
5. **Inference.** 95% intervals from 4,000 resamples of whole corners, because defenders at one corner are not independent.
6. **H4.** Time-to-intercept pitch control (Spearman, 2018; reaction 0.7 s, 5 m/s), where a player's start is delayed by β(1 − cos φ)/2, with φ the angle from chest to target. Outcome: the defending team's control from the six-yard box out to the penalty spot. β = 74 ms, measured from 1,539 open-play cuts in the same matches; shown for 0 to 200 ms.

## 3. Results

15 corners (8 crossed, 7 short); 13 have defender pose. 94 readings of a defender marking a man, plus 18 with no attacker within 6 m.

![What defenders see at the corner delivery](figures/01_corner_vision.png)

**Figure 1.** The four labels, with how often each occurs.

- **Label shares.** 41% see ball and man, 41% ball-watching, 12% man-watching, 5% neither. Short corners catch more defenders ball-watching (47% against 37% at crossed corners).
- **H1 supported.** A ball-watcher's man is goal-side at the strike 56% of the time, against 13% (difference 44 points, CI 19 to 65).
- **H2 supported.** Among men not yet goal-side, 47% of ball-watchers' men get there within 1.5 s, against 12% (35 points, CI 14 to 56).
- **H3 not supported.** Separation gain is 0.19 m larger, but the interval spans zero (−0.30 to 0.67).
- **H4: a small effect.** At 74 ms, defenders lose 0.24 points of zone control on average (at most 0.49). Even 200 ms costs only 0.70.

![Ball-watching markers lose their man](figures/05_results.png)

**Figure 2.** Left: how often each marker's man is goal-side, at the strike and within 1.5 s. Right: zone control lost against the size of the turn penalty.

## 4. Discussion

Ball-watching is common and costly: the attacker escapes to the goal side, where headers are won. Seeing the man protects the marker: no man-watcher's man got goal-side after the strike. Ball-watching also goes with being beaten before the kick, so part of the effect is position, not only facing. The space model hardly moves: orientation decides the duel, not the control map.

- **Coaches:** a clip list of every ball-watching marker (`results/hip_check_corners.xlsx`).
- **Analysts:** the share of markers who see both, per team, as a defending-corners measure.
- **Scouts:** per-defender counts; with two matches, clips to watch, not ratings.

## 5. Limitations

- Two matches and 15 corners: effects are large, but the intervals are wide.
- A 90° view and "nearest attacker within 6 m" stand in for real vision and real assignments. Zonal defenders have no man by design.
- β is borrowed from open-play cuts; the sweep shows the conclusion holds across 0 to 200 ms.
- Associations, not causes: defenders may ball-watch because they are already beaten.

## Reproduce

Python 3.11 to 3.13; about 3 minutes after a 1.2 GB download.

```bash
git clone https://github.com/marclamberts/hip-check-corners.git && cd hip-check-corners
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
python run_all.py
python -m unittest discover tests
```

`run_all.py` runs `pipeline/extract_full.py`, then `corners/01` to `08`: labels and pitch control, figures, an animated example, an Excel workbook, the tests behind Figure 2, player cards, a leaderboard and a glossary (`python corners/06_player_cards.py "Name"` for anyone).

## References

Arbués-Sangüesa, A., Martín, A., Fernández, J., Ballester, C., & Haro, G. (2020). Using player's body-orientation to model pass feasibility in soccer. CVPR Workshops.
Power, P., Hobbs, J., Ruiz, H., Wei, X., & Lucey, P. (2018). Mythbusting set-pieces in soccer. MIT Sloan Sports Analytics Conference.
Shaw, L., & Gopaladesikan, S. (2021). Routine inspection: A playbook for corner kicks. MIT Sloan Sports Analytics Conference.
Spearman, W. (2018). Beyond expected goals. MIT Sloan Sports Analytics Conference.

## Licence

Code: MIT (`LICENSE.md`). Data: SkillCorner open data under SkillCorner's terms, downloaded by the script and not included.
