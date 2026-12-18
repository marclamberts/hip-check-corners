# Analytics Cup 2.0 submission checklist (deadline 18 Dec 2026)

Repository (rule 4b)
- [x] All code, no data (`data/`, `results/` git-ignored; `scripts/download_data.py` fetches SkillCorner files)
- [x] Open-source licence in `LICENSE.md` (MIT)
- [x] Works out of the box: tested from a fresh clone, fresh virtualenv, empty `data/`; `run_all.py` exit 0
- [x] No proprietary software (Python only)
- [x] Public GitHub repo: https://github.com/marclamberts/hip-check-corners
- [x] Replace `<this repository>` in README.md with the real clone URL (github.com/marclamberts/hip-check-corners)

README (rule 4c)
- [x] Under 1,000 words including code
- [x] Two figures, no tables (limit two in total)
- [x] Clean-environment run instructions
- [x] Written as a short paper: abstract, hypotheses H1 to H4, methods, results, limitations, references
- [x] Unit tests (`python -m unittest discover tests`)
- [ ] Read it through once and adjust anything not in your own words

Video (rule 4a)
- [ ] Record the voice-over from `docs/VIDEO_SCRIPT.md` (at most 3:00, your own voice)
- [ ] Upload to YouTube, add the link to the submission

Data (rule 2)
- [x] Only the Analytics Cup SkillCorner data: match sheets and dynamic events from SkillCorner/opendata, and the two body pose matches from SkillCorner's Hugging Face dataset

Submit
- [ ] Cup form: YouTube link + https://github.com/marclamberts/hip-check-corners
