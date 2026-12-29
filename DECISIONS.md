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
| 13 | Repository license AGPL-3.0 | The detectors (AGPL) and PnLCalib (GPL) are used by the vision step. |

## Mistakes found and fixed before the final test

- The DFL clock offset was first tuned to "ball is held" instead of "ball leaves"; it dropped half the passes.
- Random camera views were too tight (13.0 visible players against 14.6 in real broadcasts), which would have made TV look worse than it is. Zoom is now calibrated on training matches.
