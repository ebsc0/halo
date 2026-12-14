# Method log

This log records the decisions about the method, with each number and the run it came from. It is the source for
the method section of the writeup. The data has its own log, `competition/data/LOG.md`.

## The crop game

`game.py` defines the game. A view is a window of the screenshot, named by its path from the whole screen through
nine half-size windows a quarter apart. Every view is shown at about 960 image tokens. After each pass through the
looped layers the model writes one move: a digit zooms into a window, a capital letter steps to a window beside the
current one, `=` looks at the current view again, and `(x, y)` clicks (`moves.py`). Each move but the click is one
token the tokenizer already holds.

## What the base model does with a new view between passes, Dec 9

The first design showed a new view at each pass and passed the messages of the pass before it on, as the looped
layers do between passes on one input. `views.py` implements that as a forward in which a row with K images runs K
passes, pass k looking at image k. On a tiny model on CPU, one image repeated K times gives upstream's logits, loss
and gradient at K passes (`test_views.py`).

`competition/jobs/views_probe.py` measured the untrained checkpoint on 145 games of our own development split
(training set v0, games that start at the whole canvas and zoom at least once; 70 icon-like targets; one seed, so
about 4 points of spread). The views are the teacher's, from the true box, so this measures the click and not the
choice of window.

| Views shown, one pass each | Messages across a view change | Hit |
|---|---|---|
| Whole canvas, three times | | 46.2% |
| Last view, once | | 68.3% |
| Last view, twice | | 71.7% |
| Last view, three times | | 77.9% |
| The teacher's path | to all positions | 13.8% |
| The teacher's path | to text positions only | 44.1% |
| The teacher's path, then the last view again | to all positions | 50.3% |
| The teacher's path, then the last view again | to text positions only | 74.5% |

Messages from a pass on another view hurt the click. Sent to every position they cut the hit rate on the last view
from 68.3% to 13.8%, and sent to the text positions only, to 44.1% (6 games gained and 41 lost against one pass on
the last view alone). After one more look at the last view the text-only form reaches 74.5%, which one cannot tell
apart from two passes on the last view alone (71.7%; 11 games gained, 7 lost). With no messages across a view
change, the path is by construction one pass on the last view; the run confirmed identical answers on the 12 games
it checked.

Each further look at one view helps: three looks beat one on 18 games and lose on 4.

## Decision

A new view starts the looped layers afresh, with no messages from the pass before it, and a look at the same view
again takes the messages as upstream does. So the state of the game is the current view and the number of looks at
it, and each chain of looks is the pretrained model at a pass count it was trained with. A training row shows the
current view once per look so far and answers with the move (`competition/train/rows.py`), and `views.py` runs it
at that many passes. One game takes at most six passes: four views deep, with three looks at the last one.

Passing messages across views could still pay after training. That is untested here.

## The reward for RL, Dec 11

The first design of the reward was 1 for a click inside the target, less 0.02 for every pass of the game. The
model would then take another pass only when it raised the hit rate by more than 2 points. `competition/train/groups.py`
samples the games: the policy plays from the whole canvas with sampled moves, and at every state it visits it
draws six answers, each scored by the outcome of its game.

A smoke run on 40 training targets (rank-16 model, step 2,250) kept 101 groups. In 62 of them every answer had hit
(42 groups) or every answer had missed (20), so the six rewards differed only by their pass counts, by 0.02 or 0.04.
Halo's offline GRPO divides each group's rewards by the group's own standard deviation (`z_norm`), which scales
that difference to the size of a hit against a miss. Summed over the answers, those 62 groups push "click" up by
104 units of advantage and push "look again" down by 69 and "zoom" down by 30. The 39 groups that held both a hit
and a miss push the other way: "look again" up by 9, "zoom" up by 4 and "click" down by 12. The 0.02 was meant as a tie-breaker, and it would have been most of the training signal. It says to click
sooner. The hit-or-miss groups say the opposite, and so does the measurement that more looks at a view help.

Decision: the reward is 1 for a hit and 0 for a miss, with no cost per pass. A group whose six answers all get the
same reward is dropped, which leaves about one group a game. The number of passes is then bounded only by the
game's limits, and each result reports passes per item beside the hit rate.

The RL games are played on targets that no supervised row used, so that the mistakes RL learns from are mistakes
on unseen targets. They are 5,029 whole-canvas games of second-draw targets whose games were not drawn for round 2
(`rl/episodes_unseen_whole.jsonl` on the bucket).


## The RL runs, Dec 11 and 12

Round 1 (`rl-r1`) trained the round-2 adapter with Halo's offline GRPO on 2,351 groups from 3,000 games, for 392
steps (`competition/artifacts/train/grpo-round1`). Scores on all 1,083 development targets, against 76.92 before:

| Step | 100 | 200 | 300 | 392 |
|---|---|---|---|---|
| Hit | 78.49 | 78.30 | 19.85 | 34.26 |

At step 100 the model looks again more often (5.1 passes a game against 3.7). By step 300 its clicks no longer
parse. On ScreenSpot-Pro the step-100 model scored 59.77 against 60.85 for the supervised model: it gained 75 items
and lost 92, and lost the target on 476 items against 409.

The collapse has a cause in the groups. A group held every answer drawn at one state, clicks and moves together.
Clicks earn less than moves on average (0.54 against 0.67 for a look again), so the click answers carried a net
312 units of negative advantage, and the loss pushes down every token of an answer. The digits and brackets of a
click were pushed down for the whole run.

`competition/train/regroup.py` splits each group into its clicks and its moves, and drops a part whose answers all
earned the same. The 2,227 groups that remain are 446 of clicks and 1,781 of moves. The second run (`rl-r1b`) trained on
them and was cut at step 200 of 334 when the compute credit ran out. Scores on the 1,083 development targets:
76.82 at step 100 and 77.56 at step 200, with 44 targets gained and 37 lost at step 200. The clicks stayed whole
(19 unparsed calls at step 200), and the gain is inside the noise of the split.

Decision, fixed before the second run was scored: a second round needs 78.4 or more on the development split,
which is the supervised model plus 1.5. Neither checkpoint reached it, so reinforcement learning stopped there and
the submitted adapter is the supervised one.

## How the model has to be played, Dec 12

Every score of a trained model on the development split used the likeliest move, and the likeliest click was
chosen there too (0 to 2 points above a sampled click on four checkpoints). Three measurements on all 1,581
benchmark items on Dec 12 show how much that choice matters (`competition/artifacts/eval/screenspot-pro`):

| Model | Play | Hit |
|---|---|---|
| Base, zoom twice by its own click | sampled, 3 seeds | 51.72 ± 0.88 |
| Base, zoom twice by its own click | greedy | 52.81 |
| Adapter, crop game | greedy | 60.85 |
| Adapter, crop game | moves and click sampled, 3 seeds | 50.71 ± 0.65 |

Sampled, the adapter's first zoom keeps the target 72.7% of the time against 81.9%, it steps sideways 660 times a
seed against 146, and it loses the target on 551 items a seed against 409. So the evaluation plays both models
greedily when no policy is named, and the baseline of the result is the greedy 52.81.

Two runs split the adapter's result: forced to click on the whole screen at view size it scores 37.0, and with a
teacher's zooms (a diagnostic that reads the true box) its click scores 77.17. The zooms carry the gain, and wrong
windows cost 16.3 points.

## What the adapter does outside the game, Dec 12

With written reasoning switched on (policy `think`), the base model took 213 seconds and 1,245 generated tokens an
item on 13 benchmark items and hit 8. The adapter opened no thinking block on 40 of 40 items, answered in about 9
tokens, gave a move token on 10 and hit 14. On 16 prompts that are not clicks
(`competition/eval/regression_probe.py`) the adapter answered 14 correctly, opened a thinking block on one, and
replied with the move token `=` to one. The adapter is for the crop game only.

## Corrections from the paired audit, Dec 12

The first GRPO run had 829 unparseable final answers at step 300 on development. The corrected run reached
274/334 in the log. Its last evaluated checkpoint was at 200, before the first run's collapse, so the effect on
late collapse is unknown. The negative sum of advantages for answers starting with an opening parenthesis is a
possible mechanism. It does not measure the gradient on each token.

The original forced no-zoom diagnostic sampled its first allowed token even with greedy clicks. Commit 548c446d
corrects that path. Neither headline run used this mask. The teacher diagnostic used more loop passes and lost
41 items the crop game hit. Its score is neither a bound nor an estimate of the effect of changing only the crops.

`lost` records incomplete containment, which can happen on a hit. Among misses only, the baseline has 518 with
part or all of the box outside the final view and 228 with the whole box visible. The adapter has 397 and 222.
The 127 net extra hits are 270 gains and 143 losses. The comparison changes both the weights and the policy.

The audit script and results are `competition/eval/paired.py` and `competition/artifacts/paired.json`. The two
greedy runs on seed 0 are paired by item ID. Sorted bootstrap units make the results independent of file order.
Resampling applications keeps repeated benchmark screenshots in the same cluster.

## Greedy evaluation repeats, Dec 12

The base click-zoom and the trained crop game each ran on all 1,581 items at seeds 0, 1 and 2. All moves,
pass counts, points and hits agreed within each system across seeds. The adapter hit 962 items, the base 835.
Mean generation times across all three runs were 2.0335 seconds per item for the adapter and 3.8148 for
the base. The original seed-0 means of 2.0445 and 3.8771 remain in the paired analysis. The repeats cost
about $18.30 on Brev. They check repeatability of evaluation. There was one supervised training run.

## Fixed rule for both models, Dec 12

The follow-up control used greedy click-zoom with two zooms, two loop passes per call and the same move-token
mask on each model. The base produced identical moves, clicks and hits to the original base run. The adapter
gained 266 items and lost 122 against the masked base, scoring 979/1,581 against 835/1,581. The control used
the same adapter bytes as the crop game. Both ran once on seed 0. The two jobs cost $5.80 and $5.44 on Brev.

The fixed rule gave the adapter 104 hits it missed under its learned policy and lost 87. The paired interval
over applications includes zero. It generated 24.9 tokens per item in 3.60 seconds against 11.2 tokens in
2.03 seconds under the learned policy. The original policy remains the reported result.

## Corrected no-zoom diagnostic, Dec 12

With three passes, no zoom and the masked first token now greedy, the adapter hit 589/1,581 (37.25%).
The earlier first-token sample hit 585. The points agree on 1,544 items. The corrected run gained four hits
and lost none. Text targets scored 52.81% and icons 12.09%. This run took 23 minutes on Brev, about $2.50.
Both models also ran with a single output root and distinct model IDs in a two-item smoke test.

## Removing only the repeat look, Dec 13

The last control used the supervised adapter on all 1,581 benchmark items, evaluation seed 0, two shards
on one H200. The only change from the default crop game was `--looks 1`: every call took one pass, while
the model could still zoom, step sideways or click. There were no `=` moves in 4,947 calls. The run hit
929 items (58.76%, 1.43 seconds of generation per item). The machine took about 33 minutes to reach
STOPPED from start, about $3.50 on Brev.

With repeat looks available the model hit 962 items. It gained 65 and lost 32 compared with a single
look, a paired gain of 2.09 points. Text accounted for the entire net gain (47 gained, 14 lost).
On icons it gained 18 and lost 18. Allowing the model to look again also lets it choose a different
next move. This is a test of the option to repeat, not a comparison with a fixed two-look policy.
The chosen checkpoint, headline and decoding settings are unchanged.
