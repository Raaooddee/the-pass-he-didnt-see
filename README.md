# The Pass He Didn't See

**How often can you trust a "best pass" worked out from a TV picture? In my simulated TV test, about 4 times in 10. An AI that is allowed to say "I can't see enough" gets that to 3 in 4, but only by staying silent on 82% of passes.**

[Try it: drag the players and watch the answer change](https://raaooddee.github.io/the-pass-he-didnt-see/) · [Report](REPORT.md) · [Written before the test](PREREGISTRATION.md) · [Decisions](DECISIONS.md)

![Share of passes where the best pass stays the same: camera limits only 54%, vision mistakes only 72%, both 41%, both but may refuse 75% while answering 18%](results/main_chart.png)

**Limits, first**
- "Best" means best under my model. Another model that predicts completions just as well picks the same pass only 61% of the time, even with every player visible.
- The TV view is simulated on tracked matches, using real camera views and mistakes measured on real broadcast clips. On real footage nobody knows where the off-camera players are.
- It missed my own bar for "good enough to rely on": right 80% of the time while answering 20% of passes.
- One tap on the ball is usually needed. Fully automatic, the whole path is right on 24% of real pictures.

## What it does

1. **See.** Open models find the players, the ball and the pitch lines. The picture becomes a map in metres.
2. **Judge.** For each team-mate: the chance the pass arrives, and how much it helps or hurts if it does or doesn't.
3. **Doubt.** It builds 200 full pictures that fit what is on screen, with measured vision mistakes and plausible off-camera players. If one pass doesn't win often enough, it refuses to answer.

## Results on locked data

The main number, comparisons and decision rule were committed before the test. The test ran once.

| | Result | 95% range |
|---|---|---|
| Always answer | 40.5% | 38.3 to 42.8 |
| Answer only when confident | 74.7% | 70.4 to 78.6 |
| ...share of passes answered | 17.7% | 15.8 to 19.7 |
| Simple rule: gap between the top two passes | 64.6% | 58.8 to 70.0 |
| Player position error | 0.51 m median, 1.52 m at the 90th percentile | |
| Real pictures, one tap on the ball | 46% right | 35 to 58 |
| Real pictures, fully automatic | 24% right | 14 to 34 |

| Rule set in advance | Outcome |
|---|---|
| Trust it by default? (low end of the range at least 80%) | **No** |
| Does refusing help? (gain above zero) | **Yes**, +34 points (30 to 38) |
| Good enough to rely on when it answers? (80% right on 20% of passes) | **No** |

## Run it

```sh
./run.sh
```

It fetches the open data, rebuilds every step, runs the tests and checks the numbers against [`results/final.json`](results/final.json). You need [uv](https://docs.astral.sh/uv/), git, node and about 3 GB of disk. The vision step was built and run on an Apple M4.

To see only the site: `python3 -m http.server -d site`.

## Credits

| Used for | Source | License |
|---|---|---|
| Pass data and real camera views | [SkillCorner open data](https://github.com/SkillCorner/opendata) | MIT |
| Matches with every player tracked | [Bassek et al., DFL](https://doi.org/10.6084/m9.figshare.28196177) | CC BY 4.0 |
| Labelled broadcast clips (measured on, never shown) | [SoccerNet-GSR](https://arxiv.org/abs/2404.11335) | GPL-3.0 tag |
| Pitch mapping | [PnLCalib](https://github.com/mguti97/PnLCalib) | GPL, weights CC BY |
| Player detector | [izzicooki](https://huggingface.co/izzicooki/yolo11-soccer-player-detection) | AGPL-3.0 |
| Ball detector | [Totorotibo84](https://huggingface.co/Totorotibo84/box2boxcam-football-ball-detection) | AGPL-3.0 |
| General detector | [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) | AGPL-3.0 |
| Frames on the site | [FCUFAN on Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Ajax_v_Utrecht_Dec_2024_edited.webm) | CC BY 3.0, cropped and drawn on |

Code license: AGPL-3.0.
