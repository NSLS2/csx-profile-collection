# Analysis profile

{file}`src/csx_tools/profiles/analysis.py` is a **read-only** profile for
looking at runs saved in Tiled. It binds the quick-look helpers in
`csx_tools.quicklook` to the CSX catalog `c` and imports `np`, `pd` and `plt`.
It creates no RunEngine or devices.

## Start the profile

The legacy CSX session is busy while a plan runs. To look at data meanwhile,
open a second terminal in the repository checkout and run:

```bash
BS_PROFILE=analysis pixi run -e dev start
```

It logs in to Tiled (prompting only when no saved login exists) and opens the
`csx/migration` catalog populated by the legacy CSX session. The packaged
[collection profile](collection.md) writes to a different catalog, `<acronym>/raw`.

To start without a beamline connection or login, add `--mock`:

```bash
BS_PROFILE=analysis pixi run -e dev start --mock
```

The mock catalog starts empty and contains no beamline runs. Neither mode
requires a beamline acronym.

## Quick look at recent runs

`csx_tools.quicklook` compares runs saved in Tiled: what was measured recently,
scans overlaid, detector images side by side, and what changed between two runs.
Each function takes the Tiled catalog as its first argument; the profile binds
it to `c` with `functools.partial`, so at the prompt you call them without it:

```python
recent_runs()  # newest runs, oldest first
plot_scans(-1, 41233)  # overlay the hinted fields of two runs
plot_scans(-1, -2, y="sclr_ch4", norm="sclr_ch3")
show_images(-1, 41233, diff=True)  # images on one colour scale, plus A - B
show_images(-1, subtract=41200, log=True)  # subtract a dark run, log colour scale
what_changed(41233)  # metadata, settings and baseline that differ
```

Runs are referenced as in the catalog: `-1` is the newest run, `-2` the one
before, positive integers are scan IDs, and strings are (partial) UIDs. A run's
data reach Tiled when it finishes, so an unfinished run cannot be compared yet.
Each kind of plot reuses one window, "Quick look: scans" or "Quick look: images".
For every option, use IPython help, e.g. `quicklook.show_images?`.

### AXIS image orientation

The IOC's `Trans1`/`Trans2` plugins transform AXIS frames on the way to the ROIs
and the CSS display, but the HDF5 files store them untransformed. Each AXIS run
records both transform types in its configuration
(`<detector>_trans1_transform_type`, `<detector>_trans2_transform_type`), and
`show_images` orients the run by its `Trans1` type, as its ROIs see it. Runs
without a recorded type, such as AXIS runs saved before it was recorded, are
shown as stored. `transform=` shows every run with one type:

```python
show_images(-1, 41233, transform="Rot90Mirror")  # AXIS autosave setting
show_images(-1, 41233, transform="None")  # every run as stored
```

## Catalog selection

```{literalinclude} ../../src/csx_tools/profiles/analysis.py
:language: python
:lineno-match:
:start-at: "# Connect to the catalog"
:end-before: "# Bind the quick-look helpers"
```

For lookup by UID or proposal, see [Find a recorded run](../how-to/find-a-run.md).
