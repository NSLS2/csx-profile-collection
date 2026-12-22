"""csx-tools analysis profile: a Tiled client and quick-look helpers.

Start with ``BS_PROFILE=analysis pixi run -e dev start``. The profile only
reads from Tiled and creates no RunEngine or devices, so it can run beside the
collection session, e.g. while a plan is running there.
"""

import argparse
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.core.getipython import get_ipython
from IPython.terminal.interactiveshell import TerminalInteractiveShell
from tiled.client import from_uri, simple

from csx_tools.analysis import quicklook

_parser = argparse.ArgumentParser("Analysis profile for csx-tools.")
_parser.add_argument(
    "--mock",
    action="store_true",
    help="Run the profile against an empty local Tiled catalog.",
)

MOCK = vars(_parser.parse_args())["mock"]

# Connect to the catalog of Bluesky runs written by the legacy CSX session.
TILED_URI = "https://tiled.nsls2.bnl.gov"
TILED_CATALOG = "csx/migration"

if not MOCK:
    # Tiled prompts for login when the server requires it and no saved login exists.
    c = from_uri(TILED_URI)[TILED_CATALOG]
else:
    # Empty temporary catalog, so the profile loads without beamline or network access.
    c = simple()

# Bind the quick-look helpers to the catalog.
recent_runs = partial(quicklook.recent_runs, c)
plot_scans = partial(quicklook.plot_scans, c)
show_images = partial(quicklook.show_images, c)
what_changed = partial(quicklook.what_changed, c)

ipython = get_ipython()
if ipython is not None and isinstance(ipython, TerminalInteractiveShell):
    plt.ion()  # Enable interactive mode for matplotlib

    # Make tracebacks minimal by default to reduce clutter.
    # Use %tb verbose to view full traceback.
    ipython.run_line_magic("xmode", "minimal")

print(
    f"{'Empty mock' if MOCK else TILED_CATALOG} Tiled catalog is `c`; c[-1] is the"
    " newest run, c[41233] scan 41233.\n"
    "Quick looks: recent_runs()  plot_scans(-1, 41233)  show_images(-1, 41233)"
    "  what_changed(41233)\n"
    "Help on each, e.g.: quicklook.show_images?"
)
