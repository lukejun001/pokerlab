# Third batch for the Mac: set up two outside bots

Branch `runs/mac-3`, same folder and `.venv` as before. **This batch is different: it downloads and builds programs written by others. Ask the owner of this Mac before step 2
and before installing anything.** Read `experiments/outside/README.md` and the scripts there first.

1. `bash experiments/outside/look.sh`: shows what is missing and changes nothing. It needs 40 GB of free disk, Apple's command line tools, Rust and the .NET 10 SDK.
   Tell the owner what is missing. With their OK, install Rust and .NET only inside this checkout, without touching shell profiles or anything system-wide:
   - Rust: the official installer from https://rustup.rs with `CARGO_HOME=$PWD/tools/cargo RUSTUP_HOME=$PWD/tools/rustup` and the options `-y --no-modify-path --profile minimal`
   - .NET: Microsoft's https://dot.net/v1/dotnet-install.sh with `--channel 10.0 --install-dir $PWD/tools/dotnet --no-path`
2. `caffeinate -i bash experiments/outside/fetch.sh` as a background task: the source of both bots at fixed versions and 28.6 GB from Hugging Face, checked by checksum.
3. `bash experiments/outside/build.sh`: builds both. Everything that runs their code runs in a macOS sandbox without network and without access to the home folder.
4. `caffeinate -i bash experiments/outside/check.sh`: first whether the sandbox is tight (it stops if not), then random hands to compare the rules. No matches.
5. Commit `experiments/outside/out/` and push it to `runs/mac-3`. Tell the owner the last line of every result file, and the full example of every difference.
6. `bash experiments/mac3/next.sh 4` afterwards waits for the next batch.

`tools/` and `external/` stay out of git. These scripts have never run on a Mac. Mistakes in them may be fixed (in a commit of their own that says what was wrong), but the pinned
versions, the checksums, the sandbox and the comparisons in `pokerlab/connectors/outside.py` must not be weakened. If a rule differs, report it and leave it.
