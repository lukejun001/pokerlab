# Outside bots as opponents

Two bots made by others, to test the six-handed player against something it was not built from. Nothing of theirs is in this repository: the scripts fetch both at fixed
versions into `external/` (not in git) and build them there. They run locked in: no network, none of the owner's files, writing only in `external/scratch`.
SHARINGAN's server is reachable from this computer alone.

| | version | license | what it is |
|---|---|---|---|
| [SHARINGAN](https://github.com/markokraemer/poker-sharingan), blueprint B | code `6a11d9b`, weights `7cc90ba` (28.3 GB) | Apache-2.0 | open reproduction of Pluribus' method, six players, 100bb. Strength reported by its author only |
| [G5](https://github.com/Nemandza82/g5-poker-bot) | `cc51e81` | MIT | winner of the six-player event of the 2018 computer poker competition (as "PokerBot5", 200bb). Learns its opponents. The code has changed since then |

On Windows, from Git Bash (`locked_windows.py`: an AppContainer without any rights, the box Store apps live in; neither the internet nor this computer's own network, and only the
folders named). SHARINGAN answers line by line there (`sharingan/lines.rs`), so it needs no web server; `sharingan/prepare.py` adds that program and a Windows version of its file
mapping to their source and changes nothing else:

```bash
GPP=/path/to/mingw/bin/g++.exe bash experiments/outside/setup_windows.sh
python -m pokerlab.connectors.outside_check g5 --hands 2000 --command external/g5/command.json
python -m pokerlab.connectors.outside_check sharingan --hands 5000 --command external/sharingan/command.json
```

On a Mac, from the root of the checkout (`locked.sb`, written but never tried on one):

```bash
bash experiments/outside/look.sh    # what is missing? Changes nothing
bash experiments/outside/fetch.sh   # both sources, 28.6 GB of weights and tables, checksums
bash experiments/outside/build.sh   # Rust and .NET builds, without network
bash experiments/outside/check.sh   # is the lock tight, do they play by our rules? Results in out/
```

None of this plays matches. In the check random players play odd sizes and all-ins; at every decision of one seat the bot is asked too, and turn, price, pot and raise limits have to be the
same in both programs. In a match both are players like any other:

```json
{"type": "pokerlab.connectors.outside:SharinganAgent", "params": {"command": ["..."]}}
{"type": "pokerlab.connectors.outside:G5Agent", "params": {"command": ["..."], "memory": 1000}}
```

To know before any result is believed:

- SHARINGAN B only knows bets of half the pot and the pot after the flop. Ours are 33%, 65% and 75%, so it nearly always has to translate them, its known weak spot (its author
  measured attacks that win over 230 bb/100 from the two bigger blueprints). Its answers by rule of thumb are counted (`fallback: ...`).
- G5 only checks or folds after the flop when four or more others are still in, and would count rake unless told not to (the bridge tells it).
- `g5/tbb` stands in for Intel's threading library: one thread, so one core for each bot and the same result every time. Its random generator is seeded.
