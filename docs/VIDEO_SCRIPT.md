# Video script (target 2:40, limit 3:00, in your own voice)

Read it aloud once and change anything that does not sound like you. About 420 words: read it at a steady pace to stay under 3:00.

**0:00 to 0:20. The question** (show `figures/03_corner_example.gif`, paused on the strike)
Every coach says it at corners: see the ball and see your man. But nobody can check whether it matters. Tracking data shows where a marker stands, not which way he faces, because a dot has no front or back. So I combine tracking with SkillCorner's body pose to measure two things: which way the marker faces when the corner is struck, and whether his attacker escapes him. Then I link the two.

**0:20 to 0:55. The method** (show `figures/01_corner_vision.png`)
I take the chest direction from the shoulders and hips. Anything within ninety degrees of the chest is in view. His man is the nearest attacker within six metres. That gives four labels: sees ball and man, ball-watching, man-watching, and sees neither. I label every defender in the box at the 15 corners in the two A-League matches with body pose.

**0:55 to 1:15. How common** (stay on Figure 1, point at the bottom row)
Four in ten markers see both. But another four in ten are ball-watching: the ball in front, their man behind their shoulders. On short corners it is almost half.

**1:15 to 1:55. What it costs** (show `figures/05_results.png`, left panel)
Does it matter? A ball-watcher's man is already goal-side of him at the strike more than half the time, against one in eight for defenders who see both. And of the men who are not goal-side yet, nearly half of ball-watchers' men get there within one and a half seconds, against one in eight. And it holds when I control for where they stand, when I change every threshold, and when I shuffle the labels. The further the man is behind the shoulder, the more often he gets away. And it isn't a glance caught at the wrong moment: in the two seconds before the kick, ball-watchers barely look at their man. Man-watchers never lost their man after the strike.

**1:55 to 2:20. And the space?** (right panel)
In a pitch-control model where facing the wrong way makes a defender start later, it costs the team only a quarter of a percentage point near goal. Facing decides the individual duel, not the team's space.

**2:20 to 2:40. Use and limits** (back to the GIF, playing)
For coaches, a clip list of every ball-watching marker. For analysts, the share of markers who see both, as a defending-corners measure. The big limit: two matches, fifteen corners. The effects are large, the intervals wide. The code runs on any match with body pose. Thanks for watching.
