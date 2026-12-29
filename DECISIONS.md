# Decisions

The question, the traps and the rules came from the project owner's brief. Every choice below was made by the AI assistant that built this, working alone, unless a line says otherwise.

| # | Choice | Why |
|---|---|---|
| 1 | Labelled video: SoccerNet-GSR, only 5 frames for each of 191 passing moments | Ungated on Hugging Face (tagged GPL-3.0), no agreement to sign. The full set is 35 GB; range requests fetch about 0.4 GB. Its frames are never republished here. |
| 2 | Pass model trained on SkillCorner open data (MIT, 20 matches) | It names the intended receiver of failed passes, which event data usually lacks. |
| 3 | Trust test on the open DFL set (CC BY 4.0, 7 matches) | Optical tracking from in-stadium cameras, so the "everyone visible" answer exists. |
| 4 | StatsBomb 360 and Metrica checked, not used | StatsBomb has its own user agreement; Metrica states no license. Neither was needed. |
| 5 | Camera views are real ones | SkillCorner records the pitch area on screen in each frame. A view is borrowed from a moment with the ball in a similar place, then zoomed so the number of visible players matches real broadcasts. |
| 6 | Positions only, no speeds | One paused picture gives positions. Speeds from video are noisy. This is a limit, not a finding. |
| 7 | Value = expected goals for minus against in the next 15 seconds | Simple, checkable against what happened. Lost passes are valued as the opponent having the ball at the target. |
| 8 | Offside team-mates score zero chance | Otherwise the model loves illegal passes. |
| 9 | Errors are borrowed as whole pictures | Calibration mistakes move everyone together; independent noise would hide that. |
| 10 | Off-camera players are guessed from real moments that look similar on screen | The guess never sees the true hidden positions. |
| 11 | DFL event clocks corrected per half | They were off by up to about 2 s. Passes whose release could not be found are dropped (39%). |
| 12 | Public footage: a fan video released under CC BY 3.0 by its maker | Broadcast footage cannot be republished. |
| 13 | Ball finder: a small open football-ball model plus a general detector on tiles | The best of the open options tried on development clips. Still the weakest vision step. |
| 14 | Shirt colours learned per match, not per clip | Clips are too short: one team could be split in two. Team accuracy on development went from 87% to 91%. |
| 15 | Refuse when the two teams it read don't add up | Development pictures with a broken team split produced confident wrong answers. |
| 16 | Vision mistakes include wrong team and invented players, not only shifts and misses | Position error alone made TV look too good. |
| 17 | Keep the simple pass model | Boosted trees did not clearly win on development matches. They were a little better on the locked ones; I did not switch after seeing that. |
| 18 | The two real frames on the site use pitch points, teams and ball set by hand | The automatic map failed on the fan video's angle. The site says so. |
| 19 | Some tracked scenes on the site are mirrored | So the camera is at the bottom of the map and the picture matches it. The model treats left and right the same. |
| 20 | Repository license AGPL-3.0 | The detectors (AGPL) and PnLCalib (GPL) are used by the vision step. |

## Mistakes found and fixed before the final test

- The DFL clock offset was first tuned to "ball is held" instead of "ball leaves"; it dropped half the passes.
- Random camera views were too tight (13.0 visible players against 14.6 in real broadcasts), which would have made TV look worse than it is. Zoom is now calibrated on training matches.
- The simulation first left out team mix-ups and invented players. Confident answers on real development pictures were right only 9 times in 25, which exposed it.
- A kit-colour check across clips compared labels that swap sides between clips. I threw it out.

## After the locked test

- The pitch mapper could crash when it found too few lines. It now counts as "no map". This did not happen in the locked test, so no number changed.
- Everything in `results/exploratory.json` was run after the locked test and is labelled exploratory.
- The list of training matches was read from files on disk, so a fresh copy would have found none. It is now written in the code.
