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
