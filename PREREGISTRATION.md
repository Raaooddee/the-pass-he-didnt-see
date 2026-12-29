# Written before the final test

Committed before any test picture was run through the vision step and before the trust test touched the four locked matches.

## Question
How often does the "best pass" worked out from one TV picture match the one the same model gives when every player is visible? Can the system tell when it should not answer?

## Locked data
| Part | Development | Locked |
|---|---|---|
| Pass model (SkillCorner, 20 matches) | 14 matches | 1886347, 1953632, 1996436, 2007448, 2011166, 2016236 |
| Trust test (DFL, 7 matches) | J03WN1, J03WOH, J03WQQ | J03WMX, J03WOY, J03WPY, J03WR9 |
| Vision (SoccerNet-GSR) | 107 moments, 3 matches ("valid") | 84 moments, 3 other matches ("test") |

Seen already for locked matches: how many passes were kept, their completion rates, and event clock offsets, because all matches went through the same loading code. No best-pass or model result was looked at.

## Main number
Share of passes in the four locked DFL matches where the best pass from the simulated TV picture is the same team-mate as the best pass with all players visible. The TV picture uses a real camera view, and whole-picture vision mistakes measured on the **locked** clips. Range: 95%, resampling 5-minute blocks.

## Refusing to answer
The system answers when its confidence is at least the value in `results/frozen.json` (0.625, chosen so it answers 20% of development passes). The confidence step only knows mistakes from development clips.

## Decision rule
1. **Trust by default** only if the low end of the main range is 80% or more.
2. **Refusing helps** if answered minus always-answer is above zero for its whole 95% range.
3. **Good enough to rely on when it answers** only if it is right at least 80% of the time while answering at least 20% of passes.
4. Compared with: gap between the top two passes (threshold frozen at the same share), camera limits alone, vision mistakes alone.

Development gave 37% always and 69% when answering 20%. So I expect rules 1 and 3 to fail and rule 2 to pass.

## Also reported
Completion chances against real completions (both sources), value against what happened next, simple rules such as nearest open team-mate, vision error in metres, and the full path on real locked pictures, both automatic and with one tap on the ball.

## Rules
The test runs once with fixed seeds (`python -m unseen.final run`). Anything after that is labelled exploratory. "Best" always means best under this model. It is not proof that a player was wrong.
