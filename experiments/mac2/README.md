# Second batch for the Mac

Long offline calculations, branch `runs/mac-2`, same folder and `.venv` as the first batch. Nothing here plays anywhere or uses the network, apart from
pushing the results to this branch. `W` is the number of workers from the first batch (at most half the cores).

1. `bash experiments/mac2/one.sh tests 1`: all tests, since the turn solve has changed.
2. `bash experiments/mac2/one.sh smoke 1`: every new measurement once in a tiny form (its numbers mean nothing).
3. `caffeinate -i bash experiments/mac2/all.sh W`: everything below, saved and pushed after every stage.
   - turn solves, round two: spots 500-523 to choose, 600-623 to confirm (`turnplay2_rule.txt`)
   - turn and river together, as the bot plays them, spots 700-723 (`asplayed_rule.txt`)
   - flop solves: spots 800-823 to choose, 900-923 to confirm (`flopplay_rule.txt`); up to 1 GB of memory per worker
   - the first preflop calibration against today's preflop play, then a second calibration with twelve times the flops, which runs beside all of this in one or two
     lanes of its own, against the winner (`preflop_rule.txt`)
4. `bash experiments/mac2/next.sh 3` afterwards: ends when a third batch (branch `runs/mac-3`) is there.

Finished pieces have a `.done` file and are skipped, so everything can be stopped and started again with the same command.
The rules, spots, seeds, iterations and thresholds were fixed before the first result. They must not change, and no rounds are added. A crash may be fixed as long as what is
measured stays the same; the fix belongs in its own commit that says what was wrong. The code in `pokerlab/` is frozen for these runs.
