"""Terminal tables for imported profiles and fits (plain ASCII)."""

from __future__ import annotations

from pokerlab.history.fitting import FIT_STATS, FitResult, _get
from pokerlab.history.phh import ImportReport
from pokerlab.history.profiles import PlayerProfile, ProfileSet


def _pct(value: float | None, width: int = 6) -> str:
    return f"{'-':>{width}}" if value is None else f"{100 * value:>{width - 1}.0f}%"


def render_import(report: ImportReport) -> str:
    lines = [f"Imported {report.hands:,} no-limit hold'em hands from {report.files:,} files."]
    if report.straddled:
        lines.append(f"  {report.straddled:,} of them have a straddle or extra blind (imported as is).")
    for reason, count in report.skipped.most_common():
        lines.append(f"  skipped {count:,}: {reason}")
    return "\n".join(lines)


def render_profiles(profiles: ProfileSet, min_hands: int = 100, top: int = 25) -> str:
    ranked = profiles.ranked(min_hands)
    shown: list[PlayerProfile] = ranked[:top] + [profiles.population()]
    header = (f"{'player':<18}{'hands':>8}{'VPIP':>6}{'PFR':>6}{'3B':>6}{'RFI-M':>6}{'RFI-L':>6}{'RFI-SB':>7}"
              f"{'BBdef':>6}{'Fbet':>6}{'Ffold':>6}{'Fraise':>7}{'Rbet':>6}{'WTSD':>6}{'W$SD':>6}{'bb/100':>8}")
    lines = [header, "-" * len(header)]
    for p in shown:
        r = p.rates()
        bb100 = f"{r['bb100']:>+8.1f}" if r["bb100"] is not None else f"{'-':>8}"
        lines.append(
            f"{p.name[:17]:<18}{p.hands:>8,}{_pct(r['vpip'])}{_pct(r['pfr'])}{_pct(r['threebet'])}"
            f"{_pct(r['rfi']['middle'])}{_pct(r['rfi']['late'])}{_pct(r['rfi']['sb'], 7)}{_pct(r['bb_call'])}"
            f"{_pct(r['bet']['flop'])}{_pct(r['fold']['flop'])}{_pct(r['raise']['flop'], 7)}{_pct(r['bet']['river'])}"
            f"{_pct(r['wtsd'])}{_pct(r['wsd'])}{bb100}"
        )
    hidden = len(ranked) - min(len(ranked), top)
    notes = [f"{len(profiles.players):,} players; {len(ranked):,} with at least {min_hands:,} hands"
             + (f" ({hidden:,} more not shown)" if hidden else "") + "."]
    notes.append("RFI = raise first in; F/R = flop/river; BBdef = big blind calls vs one raise. "
                 "bb/100 over a few thousand hands is mostly luck.")
    return "\n".join(lines + [""] + notes)


def render_fit(fit: FitResult) -> str:
    lines = ["Fit quality (target / simulated; mean error in percentage points):", ""]
    labels = [label for label, _, _ in FIT_STATS]
    for name in fit.players:
        got = fit.achieved[name].rates()
        lines.append(f"{name}: mean error {100 * fit.errors[name]:.1f}")
        cells = []
        for label, key, sub in FIT_STATS:
            want, have = _get(fit.targets[name], key, sub), _get(got, key, sub)
            if want is None or have is None:
                continue
            cells.append(f"{label} {100 * want:.0f}/{100 * have:.0f}")
        for i in range(0, len(cells), 6):
            lines.append("    " + "   ".join(cells[i:i + 6]))
    lines.append("")
    if len(fit.history) > 1:
        kept = min(range(len(fit.history) - 1), key=fit.history.__getitem__)
        lines.append("Training error in points (baseline, then proposals): "
                     + ", ".join(f"{100 * e:.1f}" for e in fit.history[:-1])
                     + (f" (kept proposal {kept})" if kept else " (kept baseline)"))
    lines.append(f"Mean error on fresh cards: {100 * fit.history[-1]:.1f} points")
    lines.append(f"Turn and river rates rest on few opportunities, so a few points of error there is sampling noise. "
                 f"Stats compared: {len(labels)}.")
    return "\n".join(lines)
