"""Real hand histories: import, per-player profiles and fitting agents to them.

* ``records``  — ``HandRecord``, one finished hand in a source-independent form
* ``phh``      — import PHH / PHHS files (the Poker Hand History format)
* ``profiles`` — per-player tendencies counted from hand records
* ``fitting``  — calibrate ``Profile`` agents until they play like the profiles

Submodules are imported directly (``from pokerlab.history.phh import load_hands``)
so that the simulation code can use ``profiles`` without importing ``fitting``.
"""
