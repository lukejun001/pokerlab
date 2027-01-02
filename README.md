# pokerlab

An offline No-Limit Texas Hold'em research lab in Python. One experimental agent
plays against up to eight heuristic opponents for as many hands as you like, with
exact rake accounting, reproducible seeds and per-agent statistics.

[PokerKit](https://github.com/uoftcprg/pokerkit) (0.7.x) runs the game rules:
blinds, betting rounds, legal bet sizes, all-ins, main and side pots, showdowns,
split pots and stack accounting. pokerlab adds the agents, seeded dealing,
whole-hand rake caps, batch execution, statistics and reports.

## Install

Python 3.11 or newer. The commands below use macOS/Linux paths; on Windows
replace `.venv/bin/` with `.venv\Scripts\` (for example
`.venv\Scripts\python -m pokerlab presets`) and use `python` instead of `python3`.

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -e ".[dev]"
```

## Run

```bash
.venv/bin/python -m pokerlab simulate --hands 100000 --players 9 --seed 42 --workers 0
```

```bash
.venv/bin/python -m pokerlab simulate --config pokerlab/configs/default.yaml
```

```bash
.venv/bin/python -m pokerlab suite
```

```bash
.venv/bin/python -m pokerlab presets
```

```bash
.venv/bin/python -m pytest
```

`simulate` prints a report and writes `summary.json`, `agents.csv`,
`positions.csv`, `seats.csv` and the resolved `config.yaml` to
`results/<name>_<timestamp>/`. Useful options:

| option | meaning |
|---|---|
| `--preset NAME` | a bundled preset from `pokerlab/configs/` |
| `--hands`, `--players`, `--seed` | override the config |
| `--workers N` | processes; `0` = all cores. Results do not depend on N |
| `--mode independent\|continuous` | reset stacks every hand, or keep them with rebuys (stacks still reset at each chunk; see below) |
| `--rake 4 --rake-cap 150` | percentage (4 = 4%, 0.5 = 0.5%) and cap in chips (`--rake-cap -1` = uncapped) |
| `--small-blind`, `--big-blind`, `--stack-bb` | blind level and stack depth |
| `--seats fixed\|rotate\|shuffle` | how the lineup is seated in each chunk |
| `--strategy SPEC` | swap the experimental agent's strategy (see below) |
| `--hand-log` | write every hand (with hole cards) to JSONL |
| `--strict` | stop on any agent or engine error instead of recording it |

### Experiment presets

| | preset | what it tests |
|---|---|---|
| A | `zero_rake` | Hero vs one of each archetype, no rake |
| B | `rake_comparison` | Same seed and lineup as A with 4% rake, 3bb cap. Every card and decision matches A, so the difference is exactly the rake |
| C | `tight_table` | Hero vs four TAGs, two Nits, a tight Balanced and a FitOrFold |
| D | `aggressive_table` | Hero vs five LAGs and three Maniacs |
| E | `mixed_table` | One of each archetype, seats shuffled per chunk |
| F | `position_benchmark` | Lineup rotates one seat per chunk; report breaks results down by seat and position |
| | `continuous_session` | Persistent stacks within each 2,000-hand chunk, top-up to 100bb below 40bb |
| | `heads_up` | Hero vs Balanced, rake cap by players dealt in |
| | `default` | 9-handed $25/$50, 100bb, 4% capped at 3bb, no flop no drop |

`python -m pokerlab suite` runs A–F and prints one comparison table.

## Play against it

```bash
.venv/bin/python -m pokerlab table
```

opens a table in your browser with the complete bot (`exploit`) in one seat and
room for five more people or bots. It is a cash game for play money: blinds
50/100, and everyone starts each hand with at least 100 big blinds. The page adds
and removes bots, among them simple ones and one that does not adjust to you.
Against one player the bot usually decides within a few seconds; in pots with
three or four players it can take 5 to 20 seconds.

To invite people, install
[cloudflared](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/)
and add `--share`. It opens a free Cloudflare quick tunnel, waits about 15 seconds
until the new address works, and prints a link for friends, who need nothing but a
browser. The link works until you close the table.
Anyone who has it can watch or take an empty seat, so send it only to people you
want there. Your own link can also remove players; keep it to yourself.

A browser gets only its own player's cards, until a showdown shows others. The bot
runs in the same program and sees only what a player in its seat would. Every
finished hand is saved to `results/table_<time>.jsonl` on the host's computer with
all hole cards, folded ones too: tell your friends. The results next to the table
come with the luck of the board cards taken out ("Fair"), but a few hundred hands
still say little.

## Play at a PokerTH table

[PokerTH](https://github.com/pokerth/pokerth) is an open-source poker game with its
own server and [web page](https://github.com/narmod/pokerth-web-client).

```bash
.venv/bin/python -m pokerlab pokerth            # you against the complete bot
.venv/bin/python -m pokerlab pokerth --share    # and a link for friends (needs cloudflared, as above)
```

starts both on this computer, opens a table with the bot at it, and opens your
browser: type a name, connect, and press Start Game once everybody is there. The
first person to join gets that button. A game is a tournament with blinds that stay
at 50/100: everyone starts with 100 big blinds (`--stack-bb`), whoever runs out is
out, and Start Game deals the next one. PokerTH holds the seat of a closed browser
for two minutes; when the last person is gone, a new table opens.

Only this computer can reach the server and the page. The page answers nobody
who did not open a link with the table's key, and the key changes every time. So
send friends the printed link, not the one behind PokerTH's "Invite friends".

A bot is an ordinary player here: `connectors/pokerth.py` logs in and is sent what
any player's program is sent. PokerTH 2.0.6 sends everybody's cards after a
showdown, folded ones too; the bots look only at winners' and all-in hands, and a
friend who reads the network traffic could see more. Finished hands go to
`results/pokerth_<time>.jsonl` as the bots saw them.

Set it up once (Windows with WSL, and [Node](https://nodejs.org) 18 or newer), in
PowerShell from the project folder. The server is Ubuntu's own package in a small
Linux system of its own, which cannot see your files, and the page is a pinned
release; both are unchanged:

```powershell
New-Item -ItemType Directory -Force external\pokerth\web, external\pokerth\server | Out-Null
curl.exe -L -o external\pokerth\ubuntu.tar.gz https://cdimage.ubuntu.com/ubuntu-base/releases/resolute/release/ubuntu-base-26.04.1-base-amd64.tar.gz
wsl.exe --import pokerth external\pokerth\server external\pokerth\ubuntu.tar.gz --version 2
wsl.exe -d pokerth -u root --exec sh -c "apt-get update && apt-get install -y --no-install-recommends pokerth-server"
wsl.exe -d pokerth -u root --exec sh -c "useradd -m pokerth; printf '[user]\ndefault=pokerth\n[automount]\nenabled=false\n[interop]\nenabled=false\n' > /etc/wsl.conf"
wsl.exe --terminate pokerth
curl.exe -L -o external\pokerth\web.tar.gz https://github.com/narmod/pokerth-web-client/archive/refs/tags/v2.1.12-web.40.tar.gz
tar -xzf external\pokerth\web.tar.gz -C external\pokerth\web --strip-components=1
npm install --prefix external\pokerth\web --omit=dev --ignore-scripts
```

`wsl.exe --unregister pokerth` and deleting `external/pokerth` remove all of it.
Please keep bots off servers run by other people unless their rules allow them.

## Layout

```
pokerlab/
  engine/
    cards.py         card ints, fast 7-card evaluator, Monte Carlo equity
    actions.py       Action / ActionType and validation
    observations.py  the immutable view agents get; positions
    rake.py          RakeConfig and the whole-hand rake callback
    game.py          plays one hand through PokerKit
  agents/
    base.py          Agent interface
    heuristics.py    hand features, draws, equity vs ranges, pot odds, sizing, opponent tendencies
    preflop.py       169-class preflop equity table (data/preflop_equity.json)
    opponents.py     the eight archetypes
    experimental.py  ExperimentalAgent: delegates to a Strategy
    profile.py       ProfileAgent: plays to measured frequencies (fitted to real players)
    unknown.py       opponents to attack an adaptive strategy with: random players and players who set traps
  strategies/
    base.py          Strategy interface and loader
    heuristic.py     default EquityStrategy (equity + simple opponent modeling)
    gto.py           GTOStrategy: heads-up solved preflop, solved street by street postflop
    exploit.py       ExploitStrategy: GTOStrategy with the opponent node-locked to observed tendencies;
                     plays the blueprint with three to six players
    adaptive.py      AdaptiveStrategy: GTO until a read convinces, then leans on it within fixed limits;
                     optionally with a person's style
    blueprint.py     BlueprintStrategy: plays the six-handed self-play solution, optionally solving live
    multiway.py      solves pots with three or four players at the table (used by exploit)
  solver/
    tree.py, cfr.py  explicit game trees and CFR / CFR+
    best_response.py exact best responses and exploitability
    games.py         Kuhn and Leduc poker (known solutions, used to verify the solver)
    ranges.py        1326-combo ranges and equity matrices
    street.py        one street of heads-up betting, solved range vs range (discounted CFR)
    compiled.py      the solver's inner loops (numba)
    lookahead.py     the turn solved together with the river
    deepflop.py      the flop solved together with a sample of turns and rivers
    cores.py         several cores for one solve, when one table is played
    gate.py          rivers that also reckon with hands the turn should have ruled out
    safe.py          leaning on a read without giving a perfect opponent more than a set amount
    leafmodel.py     learned value of flop leaves (data/flop_leaf_model.npz)
    postflop.py      card-exact payoffs and solve_spot
    multiway.py      one street with two to six players, side pots included
    ahead.py         the same for a flop or turn, expecting a round of betting on the next street
    preflop.py       heads-up preflop over 169 classes (data/class_equity.json)
    realization.py   calibrates preflop leaves against flop solves
    ring.py          six-handed preflop (data/ring_100.npz)
    abstraction.py   groups hands into buckets on every street (data/buckets.npz)
    blueprint.py     six-handed self-play over whole hands (data/blueprint_*.npz)
  connectors/
    slumbot.py       play against Slumbot's public heads-up API
    pokerth.py       bots as players at a PokerTH table
    outside.py       two bots made by others as opponents (experiments/outside builds and locks them in)
    outside_check.py do they play by the same rules? Random hands, asked in every spot
    pokerth_host.py  starts PokerTH's server and web page on this computer (pokerth_gate.cjs guards the page)
  table/
    game.py          a table for people and bots: seats, turns, what each browser may see
    server.py        serves it on this computer, or to friends through a tunnel
    page.html        the page
  simulation/
    configurations.py  config loading, presets, overrides
    controller.py      runs one chunk: seating, button, stacks, rebuys, public stats
    batch.py           chunk plan, worker pool, stall timeout
    parts.py           an experiment in parts, to share between computers
  analysis/
    statistics.py    per-agent and table stats (mergeable)
    luck.py          unbiased luck adjustment (board cards, own sampling)
    choices.py       the same for everybody's choices, valued by the stored strategy
    reporting.py     terminal report, CSV/JSON export
  history/
    records.py       HandRecord: one hand, from a file or a simulation
    phh.py           PHH/PHHS importer (replayed through PokerKit)
    profiles.py      per-player tendencies (mergeable counts)
    fitting.py       calibrate Profile agents to real players
    report.py        profile and fit tables
  configs/           experiment presets (YAML), shipped as package data
  cli.py
tests/               pytest suite
```

## How a hand runs

1. The controller picks the seats dealt in, the button (`hand % players`) and
   the stacks, then calls `play_hand`.
2. `play_hand` creates a PokerKit `NoLimitTexasHoldem` state with our rake
   callback, shuffles a deck with `Random(f"{seed}-deck-{hand}")` and deals
   hole cards, burns and boards explicitly. (PokerKit's own dealing uses the
   global `random` module and can't be seeded per hand.)
3. At each decision it builds an `Observation`: own hole cards, board, pot,
   stacks, bets, who is still in, position, street, this hand's action
   history, legal actions with min/max raise-to and amount to call, recent
   public hand records, opponents' public stats and the game config. It holds
   plain ints, tuples and frozen dataclasses only, never the PokerKit state.
4. The agent returns an `Action`. The engine validates it against the legal
   set and amount range. An illegal action or an exception is recorded and
   replaced by check (or fold if facing a bet); `--strict` raises instead.
5. At the end the engine checks `chips before == chips after + rake` and
   returns a `HandResult`. Agents then get the public record, which includes
   only cards actually shown at showdown.

A hand that exceeds `max_actions_per_hand` raises `StalledHandError` and is
skipped and counted. A chunk that returns nothing within `chunk_timeout_s`
stops the run with `StalledWorkerError`.

### Reproducibility

A run is split into fixed-size chunks (`chunk_size`). Each chunk rebuilds its
agents with seeds derived from `(seed, chunk)`, and cards depend only on
`(seed, hand number)`. Results are merged in chunk order, so 1 worker and 10
workers give identical numbers (checked in tests and at 10,000 hands). Two
configs with the same seed see the same cards hand for hand, which makes A/B
comparisons much less noisy than independent samples.

So an experiment can be shared between computers. `part` plays, say, the second quarter of
all the chunks in a JSON file of configs and prints one line of results per chunk; `--sum`
adds up the saved output of all parts:

```bash
.venv/bin/python -m pokerlab part 2/4 --experiment experiments/current.json --workers 3 > part2.txt
.venv/bin/python -m pokerlab part --sum part1.txt part2.txt part3.txt part4.txt
```

A second computer needs only one fixed command, `python -m pokerlab job`. It does the work
listed in `experiments/second-pc.json`: any `part`, `attack` or preflop calibration
(`realization`), nothing that uses the network, with files only under `results/`. At the
moment that is `exploit` against the blueprint at three to six seats, 600 deals each. The
table sizes take turns, so a run cut short has played about as much of each.

The same rule applies in continuous mode: stacks, rebuys and the public
opponent stats agents see all start fresh at every chunk boundary, so a
"session" is at most `chunk_size` hands long. Raise `chunk_size` for longer
sessions (fewer chunks means less parallelism).

## Rake

`RakeConfig(percentage, cap, cap_by_players, no_flop_no_drop)`. The rake is
computed for the whole hand: `min(floor(total_pot * percentage), cap)`, zero
if no flop was dealt and no-flop-no-drop is on. `cap_by_players` maps
"at least N players dealt in" to a cap, for example `{2: 50, 3: 100, 5: 150}`.

What I found in PokerKit 0.7.7:

- It calls the rake function once per main or side pot and applies the cap
  to each pot separately, so a hand with a side pot could be raked twice the
  cap. pokerlab's callback works out the whole-hand rake and gives each pot a
  proportional share, rounded down. The chips actually raked can therefore be
  up to (number of pots − 1) chips below the nominal amount, never above it.
- Uncalled bets are refunded before pots are built, so they are never raked.
- Raked chips are taken before payout, so the rake is already in every
  player's net result. Net bb/100 is measured from chips; gross bb/100 adds
  back the rake attributed to the player (each pot's rake shared pro rata
  among that pot's winners).
- `gto`, `exploit` and `adaptive` count the table's rake in every solve, heads-up also before the flop, and in
  hands solved again for an unusual raise (`count_rake=false` turns that off). After the flop it is right but worth very little: in 12 heads-up spots at
  100bb with 5% rake up to 3bb, a player whose solves know no rake lost 0.01 to 0.1% of the pot
  against one who counts it (`results/rake`). The stored six-handed strategies were trained without rake;
  `python -m pokerlab.solver.blueprint --rake 0.05 --rake-cap 3` trains one with it, and a stored
  `blueprint_DEPTH_rake.npz` is used at tables that take half a big blind or more from a pot of 20.
- PokerKit only *warns* if a card is dealt twice. The engine never does that
  (it deals from its own shuffled deck), and the tests turn every `UserWarning`
  into an error.

## Statistics

Per agent: hands, hands won, net chips, net and gross bb/100 with standard
error and a 95% confidence interval, attributed rake, VPIP, PFR, 3-bet,
fold to 3-bet, aggression frequency and factor, saw flop, WTSD, W$SD, showdown
frequency, decision count and time, invalid actions, rebuys, plus results by
position and by seat. Table: rake, share of hands raked, average pot, flop
and showdown share, errors, runtime, hands/s and decisions/s. Denominators are
documented in `analysis/statistics.py`. 3-bet uses "faced exactly one raise";
fold to 3-bet uses "opened and faced exactly one re-raise".

The standard error treats hands as independent. A win rate whose 95% interval
includes zero is not evidence of an edge, and a positive interval only holds
for that particular lineup.

## The agents

All eight archetypes share a preflop range model: open, limp, call, 3-bet,
4-bet and bluff-3-bet ranges by position, scaled by raise size and number of
callers, with probabilistic mixing near range edges. Each has its own postflop
logic, driven by hand features (made-hand tier, flush and straight draws,
overcards, board texture), pot odds, bet size, number of opponents and, for
some, opponents' observed tendencies.

| archetype | postflop behaviour |
|---|---|
| Nit | bets strong hands only, calls only with strong hands at reasonable prices, almost no bluffs |
| TAG | c-bets, value-bets, semi-bluffs; calls when estimated equity beats pot odds, adjusted for opponent aggression |
| LAG | bets medium hands and draws, barrels more into players who fold, raises draws |
| CallingStation | calls with any pair or draw, sometimes ace-high; raises only monsters |
| Maniac | bets or raises most spots with large sizes, frequent shoves |
| LoosePassive | calls light, bets only strong hands and small |
| FitOrFold | bets when it hits, folds to any bet when it misses |
| Balanced | Monte Carlo equity against estimated ranges, pot-odds calls, value bets sized by strength, bluffs in proportion to bet size |

Every parameter can be overridden per seat in YAML:

```yaml
lineup:
  - {type: TAG, params: {aggression: 0.8, bluff_frequency: 0.2, open_range: {late: 0.35}}}
```

Measured over 100,000 hands, the styles come out as intended (VPIP/PFR):
Nit 6.6/4.4, TAG 14.2/11.0, LAG 23.4/18.4, CallingStation 44.4/2.9, Maniac
53.0/43.9, LoosePassive 33.1/3.1. They are test opponents, not strong players.

## Real hand histories

pokerlab can learn its opponents from real hands. `profile` imports hand
histories in the [PHH format](https://phh.readthedocs.io) and measures every
player; `fit` builds a `Profile` agent for each chosen player and calibrates it
by simulation until it plays at the same frequencies; the result is a table
config you can simulate Hero against.

A free source is [uoftcprg/phh-dataset](https://github.com/uoftcprg/phh-dataset)
(MIT). Its `data/pluribus` folder holds the 10,000 six-handed hands Pluribus
played against professionals, with every hole card. The repository is large,
so fetch only that folder (`datasets/` is git-ignored):

```bash
git clone --filter=blob:none --sparse --depth 1 https://github.com/uoftcprg/phh-dataset.git datasets/phh-dataset
```

```bash
git -C datasets/phh-dataset sparse-checkout set data/pluribus
```

```bash
.venv/bin/python -m pokerlab profile datasets/phh-dataset/data/pluribus --out results/pluribus_profiles.json
```

```bash
.venv/bin/python -m pokerlab fit results/pluribus_profiles.json --players "Pluribus,MrBlue,MrOrange,Bill,MrPink" --out results/pluribus_table.yaml
```

```bash
.venv/bin/python -m pokerlab simulate --config results/pluribus_table.yaml --hands 20000
```

**What is measured** (`history/profiles.py`): VPIP, PFR, raise-first-in and
open-limp by position, cold calls and big blind defense against one raise,
3-bets, the opener's fold/call/4-bet against a 3-bet, open and 3-bet sizes,
and per street the bet frequency when no bet is faced, fold/call/raise
frequencies when facing one, and bet size as a share of the pot. Rates are
counted with their own opportunities and shrunk toward the pooled population
when a player has few of them.

**How fitting works** (`history/fitting.py`): the `Profile` agent uses the
shared preflop range model, with per-position open-limps, and postflop ranks
its hand against random holdings, betting or raising the top of that ranking
(plus a share of bluffs), folding the bottom and calling the rest. Because
hands that reach the turn are stronger than random, the parameters are not the
frequencies; each calibration run simulates the fitted table, measures it with
the same profile code and moves every parameter toward its target. A final run
on fresh cards reports the error. On the Pluribus players five runs of 4,000
hands reach a mean error of about 2-3 percentage points over 21 stats, most of
it turn and river noise.

**Other sources.** Any PHH or PHHS file works. PokerKit can convert several
sites' text hand histories to PHH (`HandHistory.from_pokerstars` and others),
so your own downloaded hands can be added with a small converter. The full
version of the dataset on [Zenodo](https://doi.org/10.5281/zenodo.10796885)
adds 36 million anonymized 2009 online hands (25NL-1000NL), which is a much
larger population, but expect long imports: replaying through PokerKit runs at
roughly 170 hands per second on one core.

**Limits.** Only frequencies are fitted. Which hands a player bets, calls or
shows down with, and how sizes vary with hand strength, are not modeled yet;
the hole cards in the data make that the natural next step. Pluribus-game
players are strong professionals: a population of play-money players will
look very different.

## Game theory: solvers, GTO and exploitation

The heads-up stack is built in layers, each checked before the next relies
on it. Exploitability (what a perfect opponent would win against a strategy)
is the yardstick throughout.

| layer | status | how it is checked |
|---|---|---|
| CFR / CFR+ (`solver/cfr.py`) | exact solver for small games | Kuhn: exploitability 0.0001 chips after 1,000 CFR+ iterations, value -1/18. Leduc: 0.005 chips after 500 iterations, value -0.0856 as published. The best-response code scores Kuhn's known equilibria at exactly 0 |
| River spots (`solver/street.py`, `postflop.py`) | exact within the bet sizes in the tree | reproduces the textbook polarized river (bluff 1 per 2 value bets, call half the time); exploitability reported per solve, typically under 1% of the pot after 150 iterations |
| Flop spots (`solver/deepflop.py`, **default**: `deep_flop=[16,2,60]`) | **approximate**: the whole hand is solved from the flop on, for 16 of the 49 turn cards, 2 rivers for each, in 60 rounds; one bet size and a raise on the turn and river, on the turn also an all-in of up to three pots | if it may only check after the flop, it equals exact equity. See "How good is the flop play?" below |
| Quick flop spots (`deep_flop=null`: the default before) | **approximate**: the street is solved exactly, its end is valued by a small network (`solver/leafmodel.py`; `flop_model=false` restores raw equity) trained on 8,000 solved turn-and-river spots | on held-out spots it explains 39% of the squared error that raw equity leaves (RMSE 0.32 to 0.25 of the pot), with almost no bias by hand group. Exploitability is exact for the simplified game only |
| Turn spots (`solver/lookahead.py`, **default**; `turn_lookahead=false` restores equity leaves) | the turn solved together with the river: every river card, under each turn leaf a small river betting tree with one bet size and one raise | with a check-only river it reproduces the equity-leaf solution exactly; with river betting it converges (under 1% of the pot after 100 iterations). Together with the flop model: **+35 +/- 16 bb/100** over the previous default (14,000 duplicate hands in two matches on fresh deals). Apart, over 4,000 hands each: +15 +/- 27 for the lookahead, +14 +/- 29 for the flop model |
| Push/fold preflop | exact (up to Monte Carlo noise in the class equity table) | 10bb: small blind shoves 58%, big blind calls 37%, matching published Nash charts |
| Deep-stack preflop | **model**: flop leaves use equity times a realization model (below; formerly a flat 90% for the out-of-position player, `oop_realization`) | results move a lot with that model; treat as a calibrated approximation, not a proven equilibrium |
| Measured realization (`solver/realization.py`, **default**; `measured_preflop=false` restores the constant) | per preflop line and per hand class: each class's share of the pot at a flop-reaching leaf is calibrated to its realization (pot share over equity share) when the flop is solved with that line's ranges, iterated until preflop and flop agree. Stored for 10, 15, 25, 50, 100 and 200bb, mixed in between; below 9bb and above 220bb the constant is used | junk realizes less than its equity (93o in the big blind 0.70), aces in position about twice their raw share. At 100bb the solution now folds 18% of small blinds, limps 2%, raises 80% and defends 78% of big blinds against a 2.5x open (22% fold, 24% 3-bet, no jams); the constant model played 98% of small blinds and jammed 6% of big blinds for 100bb. Head-to-head: **+48.5 +/- 42 bb/100** over the constant model (2,000 duplicate hands, significant). A first version with one factor per line (no classes) measured +13 +/- 45. The 200bb factors were measured again on 28 December 2026 with turns and rivers played out (`--deep-flops`): the button then raised 85% of its hands (before: 56%, with 21% limps), and against the old factors, both seats on the same 40 sets of boards, every pot that sees a flop valued by a deep solve, the new ones won +2.3 +/- 1.0 bb/100 (one standard error). The same at 100bb came to +1.10 +/- 0.56 on 80 sets of boards, just short of the two standard errors asked for beforehand. A new calibration at 25, 50 and 100bb on 31 December 2026, turns and rivers played out as well, passed at every depth on 96 fresh flops for each line: **+3.63 +/- 0.50** and **+7.77 +/- 0.82 bb/100** over the constant at 25 and 50bb, **+1.81 +/- 0.45** over the old factors at 100bb. A second one with twelve times the flops (192 for each line and round) had to beat that on 96 other flops: it did at 100bb (**+1.44 +/- 0.35**) and at 200bb (**+2.73 +/- 0.38** over the stored factors), not at 25bb (-0.11 +/- 0.17) and 50bb (+0.60 +/- 0.31), which keep the first (`experiments/mac2` on the branch `runs/mac-2`). Short stacks, calibrated the same day with 48 flops for each line and round, beat the constant on 96 fresh ones: **+0.46 +/- 0.07 bb/100** at 10bb and **+3.29 +/- 0.24** at 15bb. So do the mixes between the measured depths: +2.55 +/- 0.16 at 12bb, +2.12 +/- 0.36 at 20bb, +6.02 +/- 0.69 at 35bb and +10.33 +/- 0.82 at 75bb (all one standard error) |
| Six-handed preflop (`solver/ring.py`, opt-in: `ring=true`) | fold, call, raise and all-in for six seats at 100bb, no limps, up to two callers of an open; pots with three or more players use a product-of-equities share | opens 16/21/25/36/47% from UTG to the small blind. Before calibration a best response gains under 0.005bb a hand per seat within this model. No equilibrium guarantee with more than two players. See the six-handed results below: it does not beat the simple rules yet |
| Six-handed blueprint (`solver/blueprint.py`, played by `exploit` with three to six players, or directly: `blueprint`) | **approximate**: whole hands at 10, 20, 45, 100 and 200bb learned by self-play (external-sampling Monte Carlo CFR with linear discounting), with hands grouped into 80 buckets per street after the flop, few bet sizes and at most three players on the flop | at 10bb heads-up the same trainer finds the known push/fold solution. No equilibrium guarantee with more than two players. See the six-handed results below |
| Pots with three or four players (`solver/multiway.py`, **default** in `exploit`; `multiway=0` turns it off, 2 starts on the turn, 3 on the river) | **approximate**: the street solved with everyone's real bets and stacks, side pots included; two opponents may hold the same card. A flop or turn expects one round of betting on the next street (`solver/ahead.py`; with three players on the turn a raise as well), where players act by how good their hand has become; after that the hand is checked down. `multiway_ahead=false` checks it down right after the street | with two players on the river it matches the heads-up solver, and three-way showdowns match enumeration. After 120 iterations a player could still win about 0.4% of the pot on the river, 1.5% on the turn and 3% on the flop by deviating alone (measured without the next street). Expecting next-street betting is much closer to right: with two players, where better solvers exist, its turn play loses 0.5% of the pot instead of 3.8% against the exact turn-and-river solver (14 spots), and its flop play 1.4% instead of 3.9% against the solver with the learned flop values (24 spots). A flop or turn decision with three players takes about 5 to 10 seconds. No equilibrium guarantee. It beats the stored blueprint in these pots; see the six-handed results below |
| `GTOStrategy` | heads-up by default; solved preflop, ranges tracked through the hand, every street solved at the table, bets answered from the solution in which the bettor could still choose (see "Answering bets") | a preflop raise of another size than the solved one (2.5bb, then 3x, then 2.3x) is solved again at its own size, in about a second the first time; a bet after the flop that is not within 1.1 times of a solved size is solved with its size in the tree (`exact_sizes`; before 28 December 2026 it was mapped by the pseudo-harmonic rule); fallbacks and off-tree actions are counted in `strategy.stats` |
| `ExploitStrategy` | GTO plus node-locks for opponents whose observed frequencies show that they are not balanced, with a weight of at most 0.5. With three to six players it plays the six-handed blueprint nearest to the effective stack (up to 340bb) and solves heads-up pots live with the same node-locks (`exploit?blueprint=false` turns that off), and pots with three or four players live without them | with no data, or against a balanced player, it is the GTO strategy; the cap keeps it from fully trusting a model an adapting opponent could feed it |
| `AdaptiveStrategy` | GTO until an opponent's record shows that it is not balanced, then leaning toward the best answer to it (a restricted Nash response) within a fixed limit: whatever the read, a perfect opponent may win at most 2% of the pot more on a street. `style=pro`, `regular` or `casual` plays with human habits on top | the limit is solved for in every spot; the river rule and the style are added afterwards and measured (see "Adapting within fixed limits"). Reads before the flop and with three to six players are not used |
| Local best response (`agents/lbr.py`) | an opponent that knows a solver strategy (not its cards) and plays the greedy best response to it, including bet sizes the strategy never solved for | its winnings are a lower bound on the strategy's exploitability; a shadow copy of the target reproduces the target's ranges exactly on solved sizes (tested) |

**Commands.**

```bash
.venv/bin/python -m pokerlab simulate --preset heads_up --strategy gto --duplicate --hands 400
```

```bash
.venv/bin/python -m pokerlab bench --strategies equity,gto,exploit --villains TAG,LAG,CallingStation,Maniac,Nit,Balanced
```

```bash
.venv/bin/python -m pokerlab slumbot --hands 200 --strategy gto --out results/slumbot_gto.json
```

`--duplicate` plays every deal once per seat rotation so the cards cancel
out; error bars are computed from per-deal results. `--luck-adjust` (on by
default in `bench`) also reports a luck-adjusted win rate (`analysis/luck.py`,
the chance and own-action parts of AIVAT): each board card's luck, the change
in equity times the pot, is subtracted, and so is the luck of the solver
strategies' own random choices, the value of the sampled action minus the
policy's average. Both terms have mean exactly zero, so the estimate stays
unbiased. `bench` runs heads-up
duplicate matches for each strategy against each opponent (`--table` adds the
ids of a fitted table as opponents). `slumbot` plays Slumbot's public
heads-up API (200bb, blinds 50/100, no account). It reports raw winnings,
Slumbot's `baseline_winnings`, and winnings minus baseline. Slumbot does not
document the baseline; per hand it correlates only about 0.5 with our
winnings and is no less noisy, which fits "what Slumbot would have won with
our cards" better than a variance-reduced score of ours, so winnings minus
baseline is the comparison to use (earlier versions of this README read the
baseline the other way). Slumbot also shows its cards after every hand, so `slumbot`
now takes out the luck of the deal, of the board and of our own choices as well
(`without luck`), which `--out` saves hand by hand.

**Variants and opponents.** Any strategy name takes parameters as
`name?key=value&...`, e.g. `gto?turn_lookahead=false` or
`gto?postflop_iterations=200`. `bench` opponents can be `LBR` (best response
to the strategy under test, playing the solved preflop), `LBR-deep` (the same
with a full best response over the solved tree instead of a greedy one),
`LBR-call` (the same as `LBR`
but calling or checking every hand preflop, which tests the preflop ranges
the strategy assumes) or `strategy:<spec>` for self-play, e.g.
`--strategies "gto?turn_lookahead=false" --villains strategy:gto`.

**Speed.** The solver's inner loops are compiled with numba (the first run
compiles them, then they are cached). With full preflop ranges and 100
iterations a solve takes about 0.6 s on the flop and on the turn and 0.1 s on
the river with equity leaves (one core; real ranges are narrower). The two
defaults cost more: the flop model makes a flop solve three to four times
slower, and the turn with its river takes 4 to 5 s at full ranges. A deep flop takes about half of the
3 to 11 s it once did, since its river trees are done eight at a time, which fits into the processor's cache;
`table` and `pokerth` share it out over up to six cores (a third of the processor's at most), and turns
likewise (`solver/cores.py`), also with three or four players (a turn with three: 6 s on one core, 4 s on two).
Six cores solve a deep flop 3.4 times as fast as one and a turn 2.8 times, eight hardly faster than that. Use
`gto?deep_flop=null&turn_lookahead=false&flop_model=false` for quick runs. Preflop solutions
are solved once per process and cached.

**Benchmark results** (`results/bench_long.json`), measured before the flop model, the
turn lookahead and preflop exploitation: heads-up, 100bb, no rake,
1,200 deals (2,400 hands) per match in duplicate, luck-adjusted, bb/100 for
Hero with 95% intervals. MrBlue is the fitted profile of a Pluribus-game
professional (see Real hand histories).

| strategy | TAG | LAG | CallingStation | Nit | MrBlue | average |
|---|---|---|---|---|---|---|
| gto | +19 +/- 39 | **+65 +/- 47** | -20 +/- 74 | **+34 +/- 18** | +19 +/- 41 | **+23 +/- 21** |
| exploit | -5 +/- 44 | +46 +/- 49 | **+153 +/- 91** | **+28 +/- 21** | +27 +/- 47 | **+50 +/- 25** |
| equity | -7 +/- 13 | +22 +/- 28 | **+50 +/- 25** | **+9 +/- 6** | **-24 +/- 23** | **+10 +/- 9** |

Bold intervals exclude zero. Over the five opponents both solver strategies
win on average. The clearest single comparison is exploitation against the
calling station: +173 +/- 117 bb/100 better than the GTO strategy, which
does not adjust to a player who never folds. Exploit beats the equity
baseline on average (+40 +/- 26); GTO's edge over it (+13 +/- 23) is not
yet significant. Against Slumbot, 500 hands of the GTO strategy came out at
+52.8 +/- 151 bb/100 raw, too few hands to say anything (see the Slumbot
results below for a longer run). These numbers measure results against particular opponents, not
exploitability; the local best response below measures the latter.

**How good is the flop play?** Matches are too noisy to tell two flop solvers apart, so
this was measured on 21 flops instead, reached in seven common ways with the ranges of the
stored six-handed strategy (up to 330 hands a player). The yardstick is the same game solved
almost exactly: every turn card, five rivers for each, 90 rounds. One player's flop
play is replaced by the method under test, both players adapt to that, and the
yardstick says how much the player loses:

| flop play | gives up, % of the pot | first to act | last to act | time |
|---|---|---|---|---|
| quick: learned values at the end of the flop (the default until now) | 4.15 +/- 0.64 | 4.3 | 4.0 | 0.3 s |
| `deep_flop=[16,2,60]` | **1.36 +/- 0.23** | 1.6 | 1.2 | 3.2 s |

The deep solve is better in all 42 cases (21 flops, two players). The saving is about 0.17bb a
flop in pots raised once and 0.43bb in re-raised ones, against an opponent who
plays perfectly; people punish mistakes less. The yardstick itself is about 1% from
settled, and has the bot's own bet sizes. On five of the flops
other budgets gave up 1.8% (8 turns, 100 rounds), 1.5% (12, 80), 1.4% (16, 60: the default)
and 1.0% (24, 80, for twice the time). This yardstick expected as little betting on later streets as the bot did,
so it could not see what that costs; the next one can ("What the flop solve expects later" below).

**Exploitability: local best response** (`results/bench_lbr.json`), also measured
before the flop model, the turn lookahead and preflop exploitation. The two `exploit` rows are unreliable (LBR's shadow copy modeled the
wrong player's tendencies); the corrected runs are in the next table. LBR
knows the strategy (through a shadow copy) but not its cards, and bets,
raises, calls or folds greedily against the strategy's actual range and fold
frequencies, with extra sizes the strategy never solved (half pot, 1.25x
and 2x pot). Heads-up, 100bb, duplicate, luck-adjusted, bb/100 for the
strategy:

| strategy | vs LBR | hands |
|---|---|---|
| gto vs LBR | +21 +/- 87 | 1,600 |
| gto vs LBR-call (calls or checks every hand preflop) | +36 +/- 95 | 1,600 |
| exploit vs LBR | -12 +/- 76 | 1,600 |
| exploit vs LBR-call | -81 +/- 84 | 1,600 |
| gto with measured per-class preflop (current default) vs LBR | +15 +/- 84 | 1,200 |
| the same vs LBR-call | -8 +/- 98 | 1,200 |
| gto with 3 solver iterations vs LBR (sanity check) | **-201 +/- 188** | 400 |
| gto of 31 December 2026 vs LBR | **+68 +/- 51** | 3,000 |
| the same vs LBR-deep | **+57 +/- 47** | 3,000 |

The last two rows are the exam of the finished solves, with the rule fixed first (`experiments/exam-lbr.json` on the branch
`runs/mac-3`): a hole only if the attacker wins by more than two standard errors. It lost, by more than that.

LBR finds no profitable exploit of the GTO strategy: its winnings are
statistically zero, also when it enters every pot preflop so that the
strategy's assumed opponent ranges are wrong (LBR-call). The sanity check shows it is not toothless: against the
same strategy crippled to 3 iterations per solve it wins 2 big blinds a hand,
mostly by shoving flops into a strategy that folds too much. `bench` prints
where LBR won its chips; against the current default its most profitable
move is a turn overbet (1.25-2x pot, sizes the strategy only reaches by
translation), worth about 6 big blinds in the 7-10% of hands where it uses
it, though it loses overall. This is a lower
bound, not a proof of low exploitability: LBR assumes the hand checks down
after its action, so it cannot find multi-street exploits (for example
against the equity estimate at the end of the flop and turn), and in this
version it plays the strategy's own preflop.

**Reading opponents without giving anything away.** The bot counts how often each
opponent folds to a bet, raises it, and bets when nobody has. It used to take everybody for a
simple player, whose weakest hands fold and whose strongest raise. In the near-exact flop
game above (four flops, both seats, a long history; % of the pot compared with not reading at
all) that was expensive against good players:

| the opponent is | old: gains | new: gains | old: a perfect opponent could take | new |
|---|---|---|---|---|
| balanced | **-10** | 0 | 30 | 1.6 (as without reading) |
| a calling station | +16 to +88 | +12 to +81 | 23 | 20 |
| somebody who folds a lot | -1 to +27 | +3 to +9 | 23 | 8 |
| very aggressive | -10 to +60 | -5 to +47 | 26 | 15 |

The first number of a range is for a player with these frequencies who still picks sensible
hands, the second for one who does go strictly by hand strength. Now the record decides
between two explanations: the player is balanced, or unusual in some direction
(`strategies/exploit.py`). Ten bets without a fold are 73% proof; somebody who folds as often as
balanced players do is never taken for unusual, however long the record. "Balanced" is
what Pluribus, the professionals it played and the stored strategy do; they agree within
a few points. Only an unusual player is modeled: slightly unusual ones as the solved strategy
moved by their distance from normal, extreme ones as simple players. Ranges before the flop
follow the same rule.

It has to beat weak players as well as before. Heads-up against four built-in opponents,
100bb, 100-hand sessions, 4,000 hands for each version on the same deals, luck-adjusted, with
quicker solves than usual (bb/100):

| opponent | no reading | old | new |
|---|---|---|---|
| CallingStation | -24 | +221 | +183 |
| Maniac | +34 | +156 | +243 |
| Nit | +42 | +63 | +59 |
| TAG | +22 | +31 | +35 |
| all | +18 | +118 (+100 +/- 57 over no reading) | **+130 (+112 +/- 59)** |

This was the fourth version tried. The first three learned too slowly or were stopped early on
part of these deals; the rule, to beat no reading and keep two thirds of the old gain, was fixed
before the first.

**How far to trust the opponent model.** Measured before that change, with LBR's
shadow copy fixed (1,600 hands each, luck-adjusted, bb/100). "Seeded" starts
`exploit` with a long history of a calling station, so against LBR-deep its
model is badly wrong:

| strategy | vs CallingStation | vs LBR-deep | vs LBR-call |
|---|---|---|---|
| gto | not run | -5 +/- 70 | -1 +/- 63 |
| exploit, cap 0.8 | **+244 +/- 93** | -53 +/- 62 | -45 +/- 57 |
| exploit, cap 0.5 | **+243 +/- 93** | -49 +/- 62 | not run |
| exploit, cap 0.8, seeded | **+252 +/- 113** | **-188 +/- 59** | not run |
| exploit, cap 0.5, seeded | **+318 +/- 103** | **-147 +/- 59** | not run |

In the unseeded runs the memory is too short for either cap to matter much. In
the seeded ones the lower cap did no worse on both counts, within noise, so it
is the default as the safer choice. A wrong model is still expensive.

**Adapting within fixed limits.** `adaptive` starts from the GTO solution and plays it untouched
until an opponent's record says that it does not play like a balanced player. Balanced players
differ among themselves: over 14,500 heads-up hands our own GTO play bet half of its flops, Slumbot
a third. Only more than that counts as a read. Then it leans toward the best answer to that player,
and what it may do is limited by principles, not by how weak the opponent looks:

- an opponent who knew exactly how it has adjusted could win at most 2% of the pot more on a
  street than from its balanced play (`risk`; before the flop 0.02bb a hand heads-up);
- on the river, a read never makes it bet or raise more often than the solution does where hardly
  any worse hand would call and hardly any better one would fold;
- with a read, a play the solution makes at most 5% of the time is dropped if another one is
  clearly better against both the balanced opponent and the one it believes it has.

What an opponent who plays perfectly against all of this wins on top, from near-exact solves
of 24 river and 24 turn spots that were not used to build it, % of the pot (worst spot in brackets):

| | river | turn |
|---|---|---|
| no read | 0 | 0 |
| with a read, leaning only | 1.7 (2.0) | 1.8 (2.0) |
| with a read, all rules | 1.8 (2.2) | 1.8 (2.1) |

Two simpler rules looked right and were not. Always dropping plays that looked 1% of the pot worse
gave away 3.4% on average and 15% in the worst spot. Never betting the river when only better hands
call gave away up to 8%, because it also took out raises with the best hands, which are what lets
other raises be bluffs. A balanced strategy mixes plays of nearly the same value, and the mix is
what protects it.

What the limit costs, against 24 randomly drawn players it had not met, % of the pot won over GTO on
a street (average of river and turn):

| | limit 2% | limit 5% | limit 10% |
|---|---|---|---|
| perfect knowledge of the opponent | +9.5 | +19 | +29 |
| its own read after 1,000 hands | +6.6 | not run | +21 |
| its own read after 200 hands | +7.4 | not run | +21 |
| its own read after 50 hands | +4.0 | not run | +13 |

At tables of three to six it uses no reads before the flop, unless asked to (`adaptive?table_reads=true`, `solver/reads.py`): once somebody
has raised, the rest of the preflop hand is solved with the players it knows moved as far from balanced as their records are, and
what that changes is carried over to the stored play, within the same limit. At eight tables of weak players that is worth
+3.4 +/- 1.6 bb/100 (one standard error), worked out in the model against what those players really do, and it costs 0.5 if they
turn out to be balanced. Those tables were used to build it, so this is no test yet.

A higher `risk` wins more from weak players and gives a perfect opponent more, up to exactly that
limit. It is one number to change.

An earlier version against four weak built-in players (800 hands each per version on the same deals,
luck-adjusted, quick solves, bb/100 with one standard error):

| opponent | gto | adaptive | `risk=0.05` | `style=pro` |
|---|---|---|---|---|
| CallingStation | +2 | +62 | +106 | +76 |
| Maniac | +159 | +179 | +178 | +190 |
| Nit | +45 | +45 | +44 | +46 |
| TAG | +10 | +16 | +20 | +20 |
| ahead of gto, all four | | +21.6 +/- 11.4 | +33.0 +/- 10.8 | +29.1 +/- 10.3 |

The rule fixed beforehand asked for more than two standard errors; the default got 1.9, so it
narrowly missed. `exploit` wins more from weak players (above), and in return a perfect opponent
can take 8 to 20% of the pot from it once it has a read.

**Attacked by strangers and trappers.** Opponents nobody had looked at, drawn by a script after the
player was frozen (`agents/unknown.py`, `experiments/attack2.json`), against `adaptive` and `gto` on the
same deals: 50 random players, sessions of 400 hands; players who act weak until it has adjusted and
then switch; and the same with a switch to LBR, which knows the strategy it plays and answers it.
Luck-adjusted, quick solves, bb/100 with one standard error:

| opponents | gto | adaptive | ahead of gto |
|---|---|---|---|
| 50 hidden players | +41 | +72 | **+30.5 +/- 8.2** |
| two that switch every 40 hands | +25 | +85 | +60 +/- 27 |
| three that set a trap and know our strategy | +62 | +110 | +49 +/- 22 |
| the GTO strategy itself | -40 | -6 | +34 +/- 39 |

The rules were fixed before the first hand: ahead of `gto` over the hidden players by more than two
standard errors (3.7), the five trappers together not ahead of us (we are, by 3.1), and a replay for
anybody clearly ahead of us (nobody). It was ahead against 32 of the 50. An earlier version had
failed the first rule against 20 other hidden players (+10.6 +/- 10.7); since then the player uses its
whole limit and no longer takes balanced players for unusual ones. What this does not show: LBR is a strong attacker, not a perfect
one (the exact limits are in the first table), and people who adapt over thousands of hands were
not tested.

**How much to risk.** A third attack with 50 new hidden players and five new trappers (three of them know the
strategy and the limit in use) put limits of 2, 5 and 10% of the pot side by side on the same cards
(`experiments/attack3.json` on the branch `runs/mac-3`, 99,200 hands, bb/100 with one standard error):

| opponents | gto | limit 2% | limit 5% | limit 10% |
|---|---|---|---|---|
| 50 hidden players | +30 | +55 | +79 | +104 |
| the same, ahead of gto | | **+25.2 +/- 7.5** | **+49.4 +/- 10.0** | **+74.3 +/- 14.1** |
| the same, ahead of the 2% limit | | | **+24.2 +/- 6.4** | **+49.1 +/- 10.3** |
| five trappers, ahead of gto | | +44.0 +/- 16.9 | +55.8 +/- 21.7 | +94.0 +/- 19.7 |
| the GTO strategy itself, ahead of gto | | +16 +/- 38 | +9 +/- 49 | +17 +/- 44 |

By the rules fixed beforehand all three limits are sound, and 5 and 10% are better than 2%. None of the
trappers did better against a player with a limit than against `gto`. That is no proof against a perfect
opponent, who can win up to the limit on a street once it has seen how the player adjusts; against
balanced opponents the numbers are too coarse to say anything.

**Playing like a person.** `adaptive?style=pro` (or `regular`, `casual`) plays round bet sizes,
has habits of its own (drawn from the seed), makes its usual choice with the same hand in the
same kind of spot part of the time, and sometimes takes a play that is only about as good as the
best. What this costs per decision is capped, against a balanced opponent and against the one it
thinks it has: 0.2%, 1% or 4% of the pot. Habits can be learned, though. What a perfect opponent who
knows them all wins on a street, % of the pot, river and turn averaged:

| style | no read | with a read (of which 1.8 is the read) |
|---|---|---|
| `pro` | 0.5 | 2.7 |
| `regular` | 4.0 | 7.3 |
| `casual` | 18 | 14 |

The habits are invented; they have not been fitted to real players.

**Slumbot** (`results/slumbot_gto_v2.json`, 200bb, 2,000 hands of the GTO
strategy, 95% intervals): raw -36 +/- 80 bb/100; winnings minus Slumbot's
baseline -65 +/- 68. Slumbot, a former computer poker competition winner, is
probably ahead by around half a big blind a hand, though not yet
significantly. Unlike LBR, it plays every street well, so this gap is where
the remaining approximations (flop and turn valued by equity at the end of
the street, two bet sizes, the preflop leaf model) are likely to show. With
the per-class preflop model (`results/slumbot_gto_v3.json`, 1,500 hands):
raw -44 +/- 114, winnings minus baseline +55 +/- 86. That points the same
way as the self-play result, but the change between the two runs is not
significant on its own.

The same match with the version of 28 December 2026, 5,000 hands fixed beforehand
(`results/slumbot_v6`): **-22 +/- 40** with the luck of the cards and of our own choices taken
out, raw -34 +/- 53, winnings minus baseline +11 +/- 48. No clear difference from Slumbot. That
version still folded too much to bets after the flop (see "Answering bets").

With that fixed, another 5,000 hands fixed beforehand (`results/slumbot_v7`): **+1 +/- 36**, raw
+11 +/- 53, winnings minus baseline +22 +/- 45. Level with Slumbot as far as 5,000 hands can tell.
The change from the match before, +23 +/- 54, is not significant on its own.

**Six-handed results** (100bb, no rake, duplicate, luck-adjusted). Against TAG,
LAG, CallingStation, Balanced and LoosePassive, as the difference from
`EquityStrategy` on the same deals:

| strategy | difference, bb/100 | hands |
|---|---|---|
| solved preflop (`ring`), `EquityStrategy` postflop | +10 +/- 12 | 30,000 |
| `EquityStrategy` preflop, solved heads-up pots (`multiway_pots`) | -14 +/- 17 | 9,000 |
| both | -26 +/- 27 | 9,000 |

With three seats of each at one table, solved preflop scored -5 +/- 8 against
`EquityStrategy` (24,000 hands). The postflop options in these runs were the
old ones (equity leaves). With the current ones, both options together scored
**+7.4 +/- 7.2** at one table with `EquityStrategy` (15,000 hands), but
-8.9 +/- 14.6 relative to it against the five built-in opponents (24,000
hands). Wider opponent ranges (`villain_floor=0.1`) changed that by
-4.5 +/- 6.9.

The blueprint, on 24,000 hands against the same five opponents (160 million
training deals), as the difference from `EquityStrategy`:

| strategy | difference, bb/100 | at one table with `EquityStrategy` |
|---|---|---|
| `blueprint` | **-20.9 +/- 16.4** | +0.5 +/- 6.2 |
| `blueprint?postflop=false` (`EquityStrategy` after the flop) | -6.9 +/- 15.3 | +5.6 +/- 8.0 |
| `blueprint?search=true` (heads-up pots solved live) | -11.6 +/- 17.3 | not run |
| `blueprint?exploit=true` (the same, leaning on observed tendencies) | +9.1 +/- 23.1 | not run |

The last row is a separate match on other deals with 100-hand sessions; the
others forget their opponents every 10 hands. More training is not the
bottleneck: 402 million deals beat 160 million by 1.0 +/- 0.4 bb/100 inside the
simplified game. Nor are finer groups of hands: in matches fixed first (January 2027,
120,000 hands each, three seats against three), a strategy with 200 groups instead of
80 and 3.6 billion deals scored -0.2 +/- 1.1 bb/100 against the stored one, and 80
groups with 1.2 billion deals 0.0 +/- 0.8. The stored one stays. (Such a match does
not show which of them is harder to exploit.)

Reading opponents is what makes the difference. In that match, on the same
deals, live solving without it scored -25.7 +/- 22.5 relative to
`EquityStrategy`, and adding it gained +34.8 +/- 13.9. To play a six-handed table, a
strategy had to beat `EquityStrategy` clearly at one table and do at least as
well against the built-in opponents, on fresh deals. `blueprint?exploit=true`
with the 402-million-deal blueprint, in 100-hand sessions:

| match | `EquityStrategy` | `blueprint?exploit=true` | difference | hands |
|---|---|---|---|---|
| one table, three seats each | -15.3 +/- 8.4 | **+15.3 +/- 8.4** | **+30.6 +/- 16.8** | 18,000 |
| the five built-in opponents | +59.7 +/- 11.9 | +66.4 +/- 11.3 | +6.8 +/- 15.7 | 48,000 |
| five `Profile` bots fitted to Pluribus and four of the professionals it played | -12.4 +/- 10.4 | **+14.6 +/- 8.9** | **+27.0 +/- 13.5** | 30,000 |

So `exploit` now plays this way with three to six players. The lead over the
built-in opponents is within the noise. The fitted bots copy how often those
players bet, call, raise and fold, not how they think, so the last row is not a
result against professionals. The matches had six players at 100bb.

**Three to five players.** The same test at smaller tables, with the version of 24 December
2026 (before live solving of pots with three or four players and of flops with the rest
of the hand), 100bb, no rake, 12,000 hands for each match:

| players | `exploit` minus `EquityStrategy`, at one table | against built-in opponents: `EquityStrategy` | `exploit` | difference |
|---|---|---|---|---|
| 3 | **+67.7 +/- 29.7** | +26.7 +/- 12.9 | +131.6 +/- 33.8 | **+104.9 +/- 32.5** |
| 4 | **+64.8 +/- 23.7** | +54.1 +/- 22.3 | +82.4 +/- 33.5 | +28.3 +/- 40.1 |
| 5 | **+39.8 +/- 17.2** | +52.8 +/- 23.3 | +99.2 +/- 28.8 | **+46.4 +/- 30.4** |

It wins clearly at one table at every size. With four players the lead against the built-in
opponents is within the noise. `EquityStrategy` stays the default
of `simulate`, because `exploit` takes about a second of one core per hand, and
longer since it solves bigger pots live (next).

**Pots with three or four players.** `exploit` used to play these from the stored
blueprint. Now it solves them at the table, expecting a round of betting on the next
street. The test dealt only hands in which the bot saw a flop with at least two
others, once per version with the same cards (six players, 100bb, no rake). The
number of pots and the rule were fixed first: gain clearly against copies of the
current bot, and do not lose against the built-in ones.

| opponents | gain over the blueprint, bb a pot | per 100 hands dealt | pots |
|---|---|---|---|
| five copies of the bot without it | **+0.56 +/- 0.53** | +2.3 +/- 2.2 | 2,400 |
| the five built-in opponents | **+2.51 +/- 1.10** | +19.6 +/- 8.6 | 2,400 |

Against copies the gain is only just clear. A simpler version that solves only the
river (`multiway=3`) gained nothing against them (-0.10 +/- 0.38). It costs about 20
seconds of one core per such pot, 4 to 8 of every 100 hands. Other stacks and table
sizes have not been measured this way. All other six-handed results in
this section are from before this change, except the next one; `exploit?multiway=0`
still plays that way.

**Against the stored blueprint.** One `exploit` against a table full of `blueprint`: 600 deals per
table size, each played once from every seat (100bb, no rake, luck-adjusted, new opponents every 10
deals; `experiments/exploit-3-to-6.json`). First the version of 28 December 2026, then on the same
deals the one of 29 December, which answers bets from the solution the bettor chose in (see
"Answering bets" below):

| players | 28 December, bb/100 | 29 December, bb/100 | change | hands |
|---|---|---|---|---|
| 3 | +11.9 +/- 33.4 | +19.6 +/- 28.0 | +7.7 +/- 25.3 | 1,800 |
| 4 | **+42.0 +/- 29.6** | **+31.8 +/- 25.8** | -10.2 +/- 14.7 | 2,400 |
| 5 | +22.5 +/- 23.3 | **+24.5 +/- 21.8** | +2.0 +/- 11.4 | 3,000 |
| 6 | +9.9 +/- 16.4 | +11.3 +/- 16.2 | +1.4 +/- 7.4 | 3,600 |
| average of the four | **+21.6 +/- 13.2** | **+21.8 +/- 11.7** | +0.2 +/- 8.0 | 10,800 |

Solving at the table and reading opponents beats the stored strategy they start from. The match is
too small to rank the table sizes. Closing the hole in the answers to bets cost nothing
measurable here and took about 23% less computing.

The six-player row was then settled by one match fixed before its first hand: the version of
31 December 2026 (new turn solves, also with three players), 1,500 new deals from every seat,
9,000 hands against five copies of the blueprint (`experiments/six-handed.json`). It won
**+16.5 +/- 11.6 bb/100** (95% interval, luck-adjusted); the older hands are not added in.

The smaller tables were settled the same way, 6,000 hands each with that version on new deals, the
rule fixed first: three players +9.5 +/- 15.6, four +10.7 +/- 13.5, five **+22.1 +/- 15.3**, and
**+14.1 +/- 8.6 bb/100** on average of the three. So solving at the table holds up below six players.
With three or four players alone the lead is within the noise.

With six players and other stacks (3,600 hands each, played to see whether solving live does
harm there): +2.2 +/- 11.5 at 45bb and +29.5 +/- 40.3 at 200bb. No sign of harm, and no proof
of a gain. Both are from before the change in "Answering bets".

The blueprint (13 MB) is in the repository. This trains another one, played
with `blueprint?exploit=true&path=results/my_blueprint.npz`; three hours on two
cores gave about 160 million deals:

```bash
.venv/bin/python -m pokerlab.solver.blueprint --minutes 180 --threads 3 --out results/my_blueprint.npz --checkpoint results/my_blueprint_state.npz
```

**Other stack sizes.** There are blueprints for 10, 20, 45, 100 and 200bb, and each
decision uses the one nearest to the effective stack (the most we can win or lose
against the players in the pot). The same test decided which ones to keep, with
12,000 hands per match (six players, equal stacks, 100-hand sessions):

| stack | `exploit` at one table with `EquityStrategy` | `exploit`, built-in opponents | `EquityStrategy`, built-in opponents | difference |
|---|---|---|---|---|
| 10bb | **+4.0 +/- 1.7** | +15.4 +/- 3.8 | +10.7 +/- 2.8 | **+4.7 +/- 3.3** |
| 20bb | **+3.6 +/- 2.6** | +20.3 +/- 6.3 | +19.9 +/- 3.8 | +0.4 +/- 6.3 |
| 45bb | **+6.8 +/- 4.3** | +45.0 +/- 13.4 | +32.8 +/- 9.7 | +12.1 +/- 12.9 |
| 200bb | **+36.6 +/- 15.9** | +121.7 +/- 42.6 | +65.7 +/- 30.1 | +56.0 +/- 56.5 |

The 20bb row is a second attempt on new deals: after 22 million training deals the
blueprint scored -4.8 +/- 8.3 against the built-in opponents, and was trained to 282
million. The one-table match at 45bb is also a second one, on 24,000 new hands: the first
12,000 gave +3.9 +/- 4.9, not a clear win. Every stack up to 340bb is now within reach
of a blueprint; above that the hand goes to `EquityStrategy`.
Uneven stacks have only unit tests, not matches. `--stack` and `--preflop-raises`
train other depths.

**Attacking the six-handed bot.** `pokerlab attack` puts one attacker at a table
with five copies of a strategy. The attacker knows the strategy, not its cards, so
what it wins is a lower bound on how exploitable the strategy is:

- `trained`: a best response to the stored blueprint, learned by self-play in the
  simplified game (`python -m pokerlab.solver.blueprint --attack BLUEPRINT`);
- `lbr`: a local best response in pots the target solves live, and elsewhere the
  target's own play (or the trained attacker, with `--attacker FILE`);
- `sizes`: `lbr`, plus preflop raises of a size the target answers badly;
- `control`: the target itself, which should win nothing.

| target | attack | attacker wins (bb/100) | hands |
|---|---|---|---|
| `blueprint`, inside the simplified game | `trained` (88 million deals) | +1.7 +/- 0.3 | |
| `blueprint`, real tables | `trained` | -0.6 +/- 5.0 | 60,000 |
| `blueprint?resolve=false` (raise sizes rounded to the nearest solved one) | `sizes` | **+88.7 +/- 16.5** | 12,000 |
| `blueprint` (now) | `sizes` | **-32.1 +/- 21.3** | 12,000 |
| `blueprint?search=true` (solves live) | `lbr` | +2.0 +/- 15.9 | 12,000 |
| `exploit` (the complete bot) | `lbr` | +2.6 +/- 14.0 | 12,000 |
| `exploit` of 31 December 2026 (new turn solves, also with three players) | `lbr` | +2.5 +/- 19.9 | 6,000 |
| `exploit` with 2 solver iterations (sanity check) | `lbr` | **+155.4 +/- 17.5** | 12,000 |

The `sizes` rows found a real hole: the bot answered a 100bb all-in like a normal
raise. Now a preflop raise more than 1.6 times away from every solved size is solved at
the table, from that raise on, with the real sizes and every player's real stack
(`solver/resolve.py`; under a second in most spots, 3 to 4 with several players
still to act). At 10bb heads-up it finds the known push/fold solution. After the
flop, heads-up pots were already solved with the real pot and stacks; in larger
pots an odd size hands the decision to `EquityStrategy`. `sizes` loses now because
it believes its own estimates, which assume hands are checked down; that is not
proof that no size works.

`gto` and `exploit` had a hole of the same kind heads-up until 28 December 2026. An open
between 2.5bb and all-in was taken for one or the other at random: a 3bb raise counted as
an all-in 13% of the time, a 4.5bb raise 37% of the time, and hands like KQ suited were
then folded. By the preflop model's own values this cost the big blind 6 to 8 bb/100
against 3bb opens and 13 to 18 against 4.5bb opens, and answering a 2bb open like a 2.5bb
one cost 3. Now the real size is solved. These are model values, not match results.

After the flop the same rounding misread the bettor's hands. The bot solves bets of 33% and
75% of the pot; anything else was taken for a neighbouring size, all-in included, at
random. Share of the pot given up per such bet, against a bettor in equilibrium that does
use the size (50% to 200% of the pot) next to four other menus of its own, judged by the
bettor's best response (`results/odd_bets.txt`, plus or minus one standard error):

| Street | rounded at random (before) | nearest size | solved at its size |
|---|---|---|---|
| river, 137 bets | 3.45 +/- 0.25 | 1.83 +/- 0.28 | 0.55 +/- 0.12 |
| turn, 35 bets | 3.50 +/- 0.54 | 2.43 +/- 0.79 | 1.26 +/- 0.26 |

This judged only what follows the bet, for the hands that make it in equilibrium. That is too
kind, as the next test shows.

**Answering bets.** Until 29 December 2026 the bot solved the street again after every bet, for
the hands that bet. In such a solve those hands are fixed: they do not change with our
answer, so folding too much costs nothing there. A real bettor can bluff more. 4,700 hands
against Slumbot showed it: as big blind the bot folded 55% to half-pot bets on the turn and
75% to pot-size ones, where 33% and 50% already pay for a pure bluff. Now a bet is answered
from the solution in which the bettor could still choose between betting and not
(`respond=false` plays the old way). What a bettor wins who knows our answers and chooses freely
on that street, in percent of the pot (`results/answering_bets.txt`, one standard error):

| Street | solved again after the bet | now |
|---|---|---|
| river, 70 spots | 30.2 +/- 1.5 | 0.8 +/- 0.1 |
| turn, 12 spots | 26.2 +/- 3.6 | 1.1 +/- 0.3 |
| flop, 6 spots | 11.2 +/- 3.7 | 0.8 +/- 0.3 |

In the next 5,000 hands against Slumbot the big blind's folds to pot-size bets on the turn went from
72% to 54%, to half-pot bets on the river from 59% to 48% and on the turn from 55% to 52% (each
+/- 3 to 5, one standard error). On the flop they stayed at 54%.

Matches between copies of the bot do not show such a fault, because neither copy bluffs more
than the solution does. Against weak players nothing is lost: `exploit` against CallingStation,
Maniac, Nit and TAG heads-up, 3,000 hands each on the same deals with quick solves, changed by
-0.4 +/- 19.0 bb/100 on average, with 40% fewer solves.

**From the turn to the river.** The river is solved afresh when its card falls, with the hands both
players should still have. That invites a smaller trick: play the turn differently from the solution,
for instance check a hand that always bets, and meet river answers that do not reckon with it. Now
those hands may come along, but only if the river pays them more than the turn solution did
(`solver/gate.py`; `gate=0` plays the old way). What a player wins who knows all our answers on the
turn and on every river card and plays both streets as well as possible, in percent of the pot on
the turn, with 12 river cards and one standard error (`results/between_streets`):

| Spots | ranges taken for granted | with the gate |
|---|---|---|
| 6 spots, where five versions were compared | 6.4 +/- 1.3 | 2.8 +/- 0.4 |
| 8 new spots, only these two | 6.7 +/- 1.7 | 2.8 +/- 0.2 |

About 2.1 of this comes from the turn play itself and remains with the best river play there is.

That part was the river the turn solve expects. It used to have one bet size and no raise, so betting
into somebody looked safer than it is. What a perfect opponent wins from our turn play alone, in percent
of the pot, on 23 spots used to choose and 24 new ones to confirm (one standard error,
`experiments/mac` on the branch `runs/mac`):

| river in the turn solve | choosing | confirming | time |
|---|---|---|---|
| one bet size (before) | 1.29 +/- 0.18 | 1.66 +/- 0.29 | 1 |
| the same, 300 iterations instead of 100 | 1.24 +/- 0.19 | | 3.0 |
| two bet sizes | 1.50 +/- 0.18 | | 1.3 |
| one bet size, all-in | 0.69 +/- 0.23 | | 1.7 |
| **one bet size, one raise (now)** | 0.65 +/- 0.09 | **1.03 +/- 0.26** | 1.3 |
| the bot's full river menu | 0.52 +/- 0.10 | | 3.6 |
| the full menu, 300 iterations | 0.25 +/- 0.04 | | 10.3 |

The rule, fixed first: the best way within three times the computing time, if it is better on the new
spots by more than two standard errors. It is, by 0.64 +/- 0.08. The table with the gate above was
measured before this change.

A second round, on 24 other spots, asked whether an all-in helps once there is a raise: no (0.83 +/- 0.14
without, 0.83 +/- 0.20 with one of up to three pots, 0.84 up to one and a half). Two bet sizes with raise and all-in came
out 0.14 +/- 0.05 lower for 2.1 times the work, just over the limit of 2 fixed beforehand, so the turn stays as it is.

Turn and river together, as in the table with the gate, on 23 new spots (percent of the pot, one standard error):

| turn solve | ranges taken for granted | with the gate |
|---|---|---|
| expects one river bet (before) | 6.60 +/- 1.04 | 2.86 +/- 0.37 |
| expects a bet and a raise (now) | 3.56 +/- 0.89 | **2.01 +/- 0.34** |

So the new turn solve wins back 0.85 +/- 0.16 as the bot plays, and the gate is still worth 1.55 +/- 0.56.

**Thinking longer.** All of that had to fit into about twice the computing time. A real game leaves more: `gto?thorough=true`
(also `exploit` and `adaptive`) solves turns with 300 iterations instead of 100 and expects the bot's whole betting menu on the
river, and it solves rivers with 1,000 iterations instead of 300. What a perfect opponent wins from our turn and river as
played, with the gate, in percent of the pot (one standard error, 12 river cards):

| | 12 spots to choose | 24 new ones to confirm | time of a turn solve |
|---|---|---|---|
| as before (the default) | 1.27 +/- 0.19 | 1.36 +/- 0.16 | 1 |
| thorough turns | 0.60 +/- 0.09 | | 7.7 |
| **thorough turns and rivers (`thorough=true`)** | 0.56 +/- 0.09 | **0.49 +/- 0.03** | 7 |

Better by 0.86 +/- 0.16 on the new spots, and on every one of the 36. The yardstick itself is 0.15 away from settled, so not
much of the 0.49 is left to find this way. With all 48 river cards, as at the table, a solve takes about four times as long as
in this test, so this is for play with a few cores (`solver/cores.py`; `table` and `pokerth` use up to six), not for simulations. The flop
comes further down.

Pots with three or four players are solved by another solver (`solver/ahead.py`), which expected no raise on the
next street either. No exact yardstick exists for three players, so it played the turn heads-up, with the bot's
settings for three (24 spots to choose, 24 new ones to confirm, 24 river cards, percent of the pot):

| it expects on the river | choosing | confirming |
|---|---|---|
| one bet (before) | 2.34 +/- 0.29 | 2.43 +/- 0.30 |
| a bet and a raise | 1.72 +/- 0.28 | |
| **that and an all-in of up to three pots (now, three players)** | 1.71 +/- 0.29 | **1.95 +/- 0.39** |
| one bet, all-in of up to three pots | 2.30 +/- 0.32 | |
| two bet sizes and a raise | 1.72 +/- 0.30 | |

Better by 0.48 +/- 0.20 on the new spots, though one very deep one (stacks of 20 pots) got 3.3 worse. With three
players a turn solve takes 1.6 to 1.9 times as long, within the limit of 2 fixed beforehand. With four it can take 3.8
times as long, so there it stays as it was. The flop with three or four players was not measured and is unchanged too.

**What the flop solve expects later.** The same question for heads-up flops: it used to expect no all-in on the turn and no raise on the
river. The yardstick here has all 49 turn cards with two other rivers each, the bot's own bets on the turn, and a bet, a raise and
an all-in of up to three pots on the river. What a perfect opponent wins from our flop play alone, in percent of the pot, on 22 spots
to choose and 22 new ones to confirm (ranges from the 200bb preflop solution, stacks of 2 to 19 pots, one standard error, `experiments/mac2` on the branch `runs/mac-2`):

| the flop solve expects | choosing | confirming | time |
|---|---|---|---|
| one bet and a raise on the turn, one bet on the river (before) | 2.75 +/- 0.25 | 3.08 +/- 0.51 | 1 |
| the same with a raise on the river | 2.78 +/- 0.23 | | 1.3 |
| **that, and an all-in of up to three pots on the turn (now)** | 2.05 +/- 0.26 | **2.31 +/- 0.53** | 1.4 |
| a river raise and two bet sizes on the turn | 2.74 +/- 0.23 | | 2.4 |
| a river raise, 120 rounds instead of 60 | 2.50 +/- 0.22 | | 2.5 |
| a river raise, 24 turn cards instead of 16 | 2.53 +/- 0.25 | | 1.8 |
| a river raise, 32 turn cards with one river each | 2.76 +/- 0.35 | | 1.9 |

Better by 0.77 +/- 0.13 on the new spots, more than the two standard errors asked for beforehand. Two spots in each set were left
out because the yardstick itself had not settled there; all four point the same way. Unlike on the turn, it is the all-in that matters
here and not the river raise: the turn is the next street, and a shove is what punishes a loose flop bet or call most.

**Thinking longer on the flop.** The default looks at 16 of the 49 turn cards, with two rivers each, for 60 rounds. `thorough=true`
looks at all 49 for 150 rounds, and later rounds count more. The same question and yardstick, on new spots again (`results/final_gto`, rule fixed first):

| flop solve | 12 spots to choose | 16 new ones to confirm | time |
|---|---|---|---|
| 16 turn cards, 60 rounds (the default) | 1.94 +/- 0.28 | 1.62 +/- 0.18 | 1 |
| 32 turn cards, 150 rounds | 1.07 +/- 0.18 | | 5.0 |
| **49 turn cards, 150 rounds (`thorough=true`)** | 0.97 +/- 0.18 | **0.91 +/- 0.14** | 7.5 |
| that, with the whole betting menu on turn and river | 0.85 +/- 0.16 | | 20 |

Better by 0.71 +/- 0.10 on the new spots, and on every one of the 28. A solve took about 40 seconds of one core instead of 5. This is the flop
play alone: the step to the turn, next, and the turn and river play come on top of it.

And that step gets worse. A flop solved longer leaves cleaner ranges: a hand that always bets is then missing altogether after a
check, and a turn solve that takes the ranges for granted can be fooled with it. So with `thorough=true` the turn also meets the
hands that should not be there, as the river does (`solver/gate.py`): a hand may come along if the turn pays it more than the flop
solution did. `turn_gate=false` switches both off, the longer flops and the gate on the turn.

Measured on 32 new spots after choosing on 12 others, with the longer flop solve, both seats: what a player who knows all our answers wins on the
flop, the step and the turn is 3.11 +/- 0.34% of the pot with the ranges taken for granted and 2.24 +/- 0.19% with the gate. Better by 0.88 +/- 0.26,
on 23 of the 32, median 0.23: mostly a protection against the bad spots.

**A whole hand from the flop on.** Flop, turn and river one after the other, every later street solved afresh as at the table, heads-up, on 24
other spots with stacks of 2 to 19 pots (2 turn cards with 3 rivers each, rule fixed first). What a perfect opponent who knows all our
answers wins, in percent of the pot on the flop, mean of both seats:

| | whole hand | worst spot | time |
|---|---|---|---|
| the default | 3.56 +/- 0.48 | 9.0 | 1 |
| thorough turns and rivers, default flops | 3.35 +/- 0.49 | 8.6 | 3.6 |
| that and longer flops, no gate on the turn | 3.75 +/- 0.45 | 8.9 | 2.9 |
| **longer flops and the gate on the turn (`thorough=true`)** | **1.65 +/- 0.25** | 5.2 | 3.9 |

With the gate it is better by 1.71 +/- 0.29 than with the default flops, and on every one of the 24. Longer flops alone won nothing (0.40 +/- 0.26 worse).
The opponent here knows only 2 turn cards and 6 rivers, which hides part of the step from the flop to the turn, and plays from the flop on with
ranges both sides know, so this is not how far the whole game is from unbeatable.

In the default the step from the flop to the turn still takes the ranges for granted. With its flops that costs 1.8 +/- 0.5%
of the pot on the flop, over 6 spots with 24 turn cards (one standard error, `results/flop_to_turn`).
Nothing tried so far is better. The gate needs to know what a hand was worth on this turn card,
and the flop solve knows that for 16 of the 49 cards at most, and roughly; with the best guesses
found it changed nothing (1.9), and playing those guesses themselves was worse (3.4 and 7.9). Allowing for 5% of every
other hand came out 0.36 +/- 0.24 lower, not enough to change the bot. So without `thorough=true` the turn is still
solved with the expected ranges.

This safety may have a price against weak players, who do not play such tricks: `exploit` with the
gate minus without it, 3,000 hands each on the same deals with quick solves
(`results/weak_players_gate`):

| opponent | without | with the gate | change |
|---|---|---|---|
| CallingStation | +256.2 | +245.4 | -10.8 +/- 32.1 |
| Maniac | +258.5 | +248.6 | -9.9 +/- 29.6 |
| Nit | +56.6 | +54.9 | -1.7 +/- 4.7 |
| TAG | +52.7 | +34.1 | -18.6 +/- 17.8 |
| average of the four | +156.0 | +145.8 | -10.3 +/- 12.0 |

The rule, fixed first, was to keep the gate unless it is behind by more than two standard errors on
average. It is behind by 1.7, so it stays, but all four point the same way: a cost of a few percent
of the winnings is likelier than none.

The same comparison against the stored blueprint at tables of three to six (the deals of
`experiments/exploit-3-to-6.json`, 10,800 hands each, one standard error, `results/exploit_3_to_6_v3`)
points the same way: -9.4 +/- 6.4 with three players, -1.2 +/- 6.3 with four, -1.2 +/- 6.5 with five and
-4.6 +/- 3.1 with six, -4.1 +/- 2.9 on average. Not clearly behind by the same rule, so the gate stays;
it probably costs a few bb/100 against players who do not attack it.

Against the bots that solve live, `lbr` found no clear win: the results are consistent
with zero, but also with a loss of up to about 17 bb/100. It missed the folding fault above: it took the
bot's answers from the solution before the bet, and the bot was playing others. The same
attack takes 155 from a crippled solver, so it does find large holes. A stronger attack could
still find more.

**Other experiments.** Recalibrating the 100bb preflop model with twice the
flops: two independent runs disagreed on 25-31% of hands, worth about
3 bb/100 to a best response, as much as they differ from the stored one (about
4), so the stored one stays. A third bet size (1.5x pot overbet,
`gto?bets=[0.33,0.75,1.5]`): -6 +/- 93 against LBR and +19 +/- 43 head-to-head
against the default over 1,200 hands each, and +0.1 +/- 21.6 head-to-head over
6,000 hands with the current postflop solver, so the default keeps two sizes.

Variance reduction on these runs: luck adjustment cut the GTO strategy's
interval by about 1.2-1.7x (1.4-1.7x in earlier trials). What remained was
mostly the players' own random choices in big pots.

**Taking out everybody's choices.** The bots here now report the odds each action
was drawn from (`Action.odds`), so that luck can go too: `luck_adjust: choices`, or
`--luck-adjust choices` (`analysis/choices.py`, full
[AIVAT](https://arxiv.org/abs/1612.06915)). An action counts for the value of what
was done minus the average over what could have been done, which is zero on average.
The values come from the stored six-handed strategy playing the hand on with all cards
known. On 700 hands between six stored-strategy bots, the spread of a player's result
fell from 10.0bb a hand (7.6 with the board's luck removed) to 4.1bb, so about 3.3
times fewer hands prove the same difference. It does not help against the built-in opponents, which
play nothing like the stored strategy, or people, whose odds nobody knows. Between bots
that solve live it has not been shown to help (20 pots, and 300 heads-up hands), so
`attack` uses it only against `blueprint`. In simulations every bot also starts each hand with random numbers of its
own, so two versions on the same deals meet the same luck until they act differently.

One known weakness: opponent ranges
are updated as if the opponent played the solved strategy, so errors compound
against players who do not (a calling station keeps hands the model has
discarded). `villain_floor` (e.g. 0.1) keeps a minimum probability for every
opponent action when updating ranges; it is off by default until benchmarks
show whether it helps.

**Not done, and why.** A full heads-up blueprint (solving the whole game
ahead of time, as Libratus did) is far beyond pure Python; the re-solving
approach here is what such bots do at the table, with a small learned model in
place of a blueprint at the end of the flop. Six-handed play has no
equilibrium guarantee at all. The blueprint here is a small version of
Pluribus's (which used far more compute), and it solves live only in pots with
up to four players on the flop. `GTOStrategy` leaves tables with more than two
players to `EquityStrategy` unless the options above are on.

## Extending

**A new strategy for the experimental agent.** Subclass `Strategy` and
implement `decide(observation) -> Action`:

```python
from pokerlab.strategies.base import Strategy
from pokerlab.engine.actions import Action

class CFRStrategy(Strategy):
    def __init__(self, seed=0, table_path="tables/cfr.npz"):
        super().__init__(seed)
        self.table = load_table(table_path)

    def decide(self, obs):
        ...
        return Action.raise_to(amount)
```

Select it without code changes:

```yaml
lineup:
  - {type: Experimental, id: Hero, params: {strategy: "mypackage.cfr:CFRStrategy", strategy_params: {table_path: tables/cfr.npz}}}
```

`--strategy archetype:TAG` runs any archetype as the hero, which is useful as
a control group. Lookup tables, CFR policies, solver bindings (C++/Rust through
their Python wrappers), search or neural-network inference all fit the same
interface. `observe_hand` gives a strategy the public result of each hand for
opponent modeling.

**A new opponent.** Subclass `Agent` (or `HeuristicAgent` to reuse the
preflop model), implement `act`, and reference it as `type: mypackage.bots:MyBot`
or register it in `pokerlab/agents/__init__.py`.

**Helpers** in `agents/heuristics.py`: `analyze_hand`, `equity_vs_ranges`,
`estimated_ranges`, `heuristic_equity`, `PreflopSpot`, `bet_pot_fraction`,
`raise_to`, `all_in`, `table_aggression`, `table_fold_frequency`, `in_position`.

## Performance

Measured on a 10-core Mac, Python 3.14, default 9-handed lineup:

| run | workers | time | hands/s | decisions/s |
|---|---|---|---|---|
| 1,000 hands | 1 | 2.8 s | 356 | 4,990 |
| 10,000 hands | 1 | 27.8 s | 360 | 5,047 |
| 10,000 hands | 10 | — | identical results | — |
| 100,000 hands | 10 | 36.6 s | 2,731 | 38,133 |

Where the time goes (one worker, profiled):

- **PokerKit state handling**, roughly half the time: legality checks, card
  handling, pot computation. Showdown hand evaluation was the largest single
  cost (about 75% with random agents) until the engine started memoizing
  PokerKit's own `StandardHighHand.from_game` through a subclass. That was a
  2.3× speedup with identical results, and PokerKit still decides every showdown.
- **Monte Carlo equity** for Hero and Balanced: about 0.45 ms and 0.3 ms per
  decision, roughly 30% of the time. The rule-based archetypes take about 0.01–0.02 ms.
- The pure-Python 7-card evaluator runs at about 2.5 µs per hand and agrees
  with PokerKit on every random comparison in the tests.

Multiprocessing scales close to linearly because chunks are independent. If
equity estimation becomes the bottleneck for heavier strategies, the next step
is a compiled evaluator package (for example `phevaluator` or `eval7`) behind
`engine/cards.py`, or caching equities by (hand class, board texture).

## Known limitations

- Rake per pot is rounded down, so the house can be short by up to
  (pots − 1) chips on a multi-pot hand.
- Pro-rata rake attribution in a split pot with an odd chip can differ from
  the exact "unraked" counterfactual by a fraction of a chip.
- In continuous mode, stats and the confidence interval treat hands as
  independent even though stacks carry over.
- Continuous mode resets stacks and opponent stats every `chunk_size` hands
  (see Reproducibility), so it does not model one unbroken session.
- Opponent ranges in `equity_vs_ranges` are top-X% by preflop strength. Real
  ranges are not linear (they include suited connectors and bluffs).
- No antes or straddles, and one board only (no run-it-twice). Imported hands
  with a straddle are kept, but their positions are labeled as if unstraddled.
- Imported hand histories are replayed on one core (about 170 hands/s).
- The solver strategies are heads-up only by default, use a small bet-size
  abstraction (33% and 75% pot bets, pot-size raises, all-in; one size and a raise on the
  river inside turn solves), and value the end of the flop with an approximate
  model.
