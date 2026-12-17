"""Re-render every figure in the SkillCorner theme (skillcornerviz palette, type and axis anatomy) into
figures/skillcorner/. The Fog originals in figures/ are untouched.

python3 -I corners/skillcorner_set.py
"""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
env = {**os.environ, "HIPCHECK_STYLE": "skillcorner"}
for f in ("02_figures", "03_gif", "05_outcomes", "06_player_cards", "07_leaderboard", "08_glossary"):
    subprocess.run([sys.executable, str(HERE / f"{f}.py")], env=env, check=True, cwd=HERE.parent)
