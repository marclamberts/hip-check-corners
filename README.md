# Hip Check 3.0: what defenders see at corners

**SkillCorner open data, A-League 2024/25, the two matches with body pose.** A corners-only follow-up to Hip Check 2.0 (defender stance at open-play cuts).

## The question

At a corner, coaches want every marker to see **both the ball and his man**. A defender who watches the ball with his man behind his shoulders lets the attacker start his run on the blind side. Tracking data cannot see this, because it has no body orientation. SkillCorner body pose can.

## Method

1. **Corners and delivery.** Corner stoppages come from SkillCorner's dynamic events. The delivery is the first frame the ball leaves the corner flag area at more than 8 m/s. A corner is **crossed** if the ball is in the penalty box within 1.5 s, otherwise **short**.
2. **Chest direction.** Perpendicular to the shoulder plus hip line, from body pose at 25 fps.
3. **What each defender sees.** Every outfield defender in his own box at the delivery, with a torso reading, is labelled by what is within 90° of his chest:
   - **sees ball and man**;
   - **ball-watching:** ball in view, his man behind him;
   - **man-watching:** his man in view, ball behind him;
   - **sees neither**.

   His man is the nearest attacker within 6 m. Substitutes, which the tracking keeps frozen on the pitch after they leave, are dropped using playing time.
4. **Space.** The defending team's control of the zone from the six-yard box out to the penalty spot, in a time-to-intercept pitch-control model (Spearman, 2018), with and without a turn penalty. The penalty is 74 ms for a full half turn (95% CI 12 to 132 ms), measured from 1,539 open-play cuts in Hip Check 2.0.
5. **First touch.** Attacking or defending team, from the next player possession within 10 s.

## Results

15 corners (8 crossed, 7 short), 13 with pose. That gives 94 readings of a defender marking a man, plus 18 with no attacker within 6 m.

| What the defender sees | All | Crossed | Short |
|---|---|---|---|
| Ball and his man | 41% | 51% | 31% |
| Ball-watching | 41% | 37% | 47% |
| Man-watching | 12% | 12% | 11% |
| Neither | 5% | 0% | 11% |

- **About 4 in 10 markers are ball-watching** when the corner is struck.
- **Short corners catch more defenders ball-watching** (47% against 37%). That fits a short corner moving the ball away from where the defenders set up.
- **Space:** facing the wrong way costs the defending team 0.24 percentage points of zone control on average (at most 0.49). Hip direction tells you who is exposed, but barely changes the pitch-control map. This matches Hip Check 2.0's open-play finding.

![What defenders see](figures/01_corner_vision.png)

![Every corner](figures/04_corner_log.png)

The worked example (`figures/02_corner_example.png`) and the animation (`figures/03_corner_example.gif`) show the crossed corner with the most ball-watchers: Sydney FC at 27', where 5 of Adelaide United's 9 markers had their man behind them.

## Limitations

- **Two matches, 15 corners.** Descriptive only: far too few corners to link what defenders see to who wins the ball or to goals.
- **Pose coverage.** Two corners have no pose for the defenders, and a few defenders per corner lack a torso reading.
- **Simple rules.** A 90° field of view and "nearest attacker within 6 m" are stand-ins for real vision and real marking assignments. Zonal defenders have no man by design.
- **Fixed turn penalty.** The penalty is borrowed from open-play cuts, not measured at corners.

## Use

- **Coaches:** a clip list of every ball-watching marker, by corner. The `Corner readings` sheet is one row per defender per corner.
- **Analysts:** the share of markers who see both, per team, as a defending-corners KPI once more matches with pose exist.
- **Scouts:** per-defender counts in the `Corner markers` sheet. With two matches, these are clips to watch, not ratings.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/download_data.py        # match files, dynamic events, pose (~1.2 GB)
python run_all.py                      # about 3 minutes after extraction
python -m unittest discover tests
```

| Step | Script | Output |
|---|---|---|
| extract | `pipeline/extract_full.py` | `data/derived/full_<id>.parquet` |
| 01 | `corners/01_corners.py` | `results/corners.csv`, `results/corner_defenders.csv` |
| 02 | `corners/02_figures.py` | `figures/01_corner_vision.png`, `02_corner_example.png`, `04_corner_log.png` |
| 03 | `corners/03_gif.py` | `figures/03_corner_example.gif` |
| 04 | `corners/04_workbook.py` | `results/hip_check_corners.xlsx` |

To draw a different corner: `python corners/02_figures.py MATCH_ID CORNER_NO` (and the same for `03_gif.py`); the numbers are in `results/corners.csv`.

## References

Spearman, W. (2018). Beyond expected goals. MIT Sloan Sports Analytics Conference.
SkillCorner open data: github.com/SkillCorner/opendata; body pose: huggingface.co/datasets/SkillCorner/opendata-bodypose.

## Licence

Code: MIT (`LICENSE.md`). Data: SkillCorner open data, under SkillCorner's terms; not included in this repository.
