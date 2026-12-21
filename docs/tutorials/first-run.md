# Take your first simulated reading

Use the packaged CSX profile to record three readings of the simulated storage
ring current, then retrieve them by run ID. Nothing here moves hardware or
requires a BNL account.

## Start the practice session

On Linux x86-64 with [Pixi](https://pixi.sh/) and Git installed, open a terminal.
If you already have a checkout, skip the first two commands and use its root.
Pixi downloads the locked environment on first use.

```bash
git clone https://github.com/NSLS2/csx-profile-collection.git
cd csx-profile-collection
ENDSTATION_ACRONYM=CSX BS_PROFILE=collection pixi run -e dev start --mock
```

Look for **Mock proposal** at startup. At the IPython prompt, confirm which
session you opened:

```python
print(MOCK, RE.md["data_session"])
```

Continue only if it prints `True pass-123456`. The acronym names the beamline;
**`--mock`**, not the acronym, selects simulation.

## Record three readings

On a machine without a graphical display, enter `bec.disable_plots()` first;
the live table and recorded data are unchanged.

```python
current = storage_ring.beam_current
(uid,) = RE(bp.count([current], num=3))
print(uid)
```

`bp.count` describes what to read. The **RunEngine** (`RE`) carries out the
plan and returns the unique ID (UID) of this run. The three rows in the live
table are three readings **within** that run, not three scan IDs.

## Read back what was saved

At the same prompt, use `c`, the reader for this session's temporary Tiled
catalog. The writer works in the background; if the run or field is not yet
visible, repeat the **lookup**, not the count.

```python
run = c[uid]
print(sorted(run))
print(run["primary"][current.name].read())
```

Expect `baseline` and `primary`, and three current values in mA. `primary`
contains the measurements you requested; `baseline` records the ring state
at the start and end, even though it wasn't shown in the live table.

Type `exit()` to leave IPython. The practice catalog is temporary; its UID
will not resolve in the beamline catalog. For real data, see
[Find a recorded run](../how-to/find-a-run.md).
