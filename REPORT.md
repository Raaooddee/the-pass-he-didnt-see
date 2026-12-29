# Report: when should an AI say "I can't see enough"?

## The question

Tools that show a "best pass" from TV footage work with a partial picture. Some players are off screen and the rest are slightly misplaced. I asked how often that changes the answer, and whether the system can tell when not to answer.

## What already exists

- Turning broadcast video into a map: [SoccerNet Game State Reconstruction](https://arxiv.org/abs/2404.11335), plus several open projects.
- Scoring passes: [expected possession value and pass risk/reward models](https://arxiv.org/abs/2502.02565).
- Guessing off-screen players: [Penn et al.](https://arxiv.org/abs/2311.14642) and later work, judged mostly by distance error or pitch control.

This project measures something narrower: how often the **chosen pass** changes, using real camera views and whole-picture mistakes measured on broadcast clips, and whether a refusal rule set in advance helps. I did not find another project that does this. That is not proof that none exists.

## Method

**Vision.** Five frames ending at the pass go through open models for players, ball and pitch lines. Shirt colours are learned per match. Nothing after the pass is used.

**Pass model.** A logistic model with 11 measurements (distance, how open the lane and receiver are, pressure, direction) gives the chance a pass arrives. It was trained on 11,481 passes from 14 matches. A second small model gives expected goals for minus against in the next 15 seconds from each place on the pitch. A pass is worth its chance times the gain, minus the cost if it is lost. Boosted trees did not clearly win on development matches, so the simple model stayed.

**The test.** I used 2,006 passes from four matches with every player tracked. For each pass I:
1. Work out the best pass with everyone visible.
2. Borrow a real broadcast camera view from a moment with the ball in a similar place, and hide everyone outside it.
3. Add the mistakes from one real picture: shifts, missed players, wrong teams and invented players.
4. Work out the best pass again and compare.

**Refusing.** The system builds 200 full pictures that fit what it sees. Its confidence is the share in which the same pass wins. The cut-off (62.5%) was fixed on other matches.

## Results

| | Same best pass | 95% range |
|---|---|---|
| Camera limits only | 53.9% | 51.3 to 56.7 |
| Vision mistakes only | 72.2% | 70.3 to 74.3 |
| Both | 40.5% | 38.3 to 42.8 |
| Both, answering only when confident (17.7% of passes) | 74.7% | 70.4 to 78.6 |
| Both, answering on the gap rule (16.4% of passes) | 64.6% | 58.8 to 70.0 |

- **What is missing hurts more than what is misplaced.** With everyone visible, the best pass goes to a player who is on screen only 59% of the time.
- **The refusals are sensible.** On the passes it declined, it would have been right 23.7% of the time.
- **Near misses count for something.** In 61% of cases the TV pick was within 0.002 expected goals of the best one.
- **If it must always answer, use the simple method.** Averaging over imagined pictures gets 32.8%, below the plain 40.5%. The imagined pictures are useful for knowing when to stop, not for choosing.

**Pass model on unseen matches.** Log loss was 0.326, against 0.434 for distance alone and 0.458 for the average rate. Predicted and real completion differed by 1.6 points. In the other league the gap was 3.2 points, and hard passes arrived more often than predicted (44% against 34%). Boosted trees were slightly better on locked data (0.317). I did not switch after seeing that.

**Vision on unseen matches.** On 84 moments from three matches, 78 could be mapped. Median position error was 0.51 m, 98% of players were found, and 96% were on the right team. There were 3.4 extra people per picture. The ball was found within 2 m only 53% of the time.

**Whole path on real broadcast pictures.** Here the reference is the labelled players on screen, so this does not test off-camera players. It was right 46% of the time with one tap on the ball and 24% fully automatic. When it was confident it was right 12 of 13 times with a tap and 7 of 7 without. Those counts are too small to lean on.

**Agreement with the pass that was played.** The model's best pass matched 14% of the time. Nearest open team-mate matched 32%, and a random pick 10%. Agreement does not measure quality: players often choose safe passes, and the model does not know what they saw.

## Checks made after the test (exploratory)

| Check | Result |
|---|---|
| Another pass model, equally good at predicting completions, everyone visible | Same best pass 61% of the time |
| Three other random seeds | 40 to 43% always, 73 to 76% when confident |
| Tighter or wider camera | 33 to 44% always, 71 to 77% when confident |
| Treating each match as one unit | 36 to 46% always, 71 to 79% when confident |
| By area of the pitch, always answering | Own third 24%, middle 42%, attacking third 67% |

## What is still weak

1. **"Best" is not stable.** Two good models disagree on 39% of passes with full information. The test measures whether my model's answer survives a TV picture, not whether the pass is truly best. This is the biggest limit.
2. **The TV view is simulated.** Real operators frame play on purpose. I matched the average number of visible players, not every habit.
3. **Players choose their passes.** Failed and untried passes are not a random sample, so chances for passes nobody tries are guesses.
4. **39% of passes in the test matches were dropped** because the moment of release could not be found reliably. Those kept may be the cleaner ones.
5. **Lost passes seem to cost less than the model assumes**, based on development matches. It may be too cautious.
6. **Positions only.** It knows nothing about speed, body shape or strong foot.
7. **Small test.** Four matches from one country, and vision measured on three.
8. **The video on the site needed help.** The automatic map failed on that fan-filmed angle, so I set the pitch points, teams and ball by hand and added one hidden opponent per frame.
