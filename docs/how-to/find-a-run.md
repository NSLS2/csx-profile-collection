# Find a recorded run

Start with the **full run UID** from the experiment log. A scan number is a
convenient label but need not be unique. The most recent run in a shared
catalog need not be yours.

## Choose the reading client

| Where you are | What `c` reads |
| --- | --- |
| Legacy CSX IPython session (`startup/`) | `csx/migration`. The profile also feeds `csx/raw`; `db` is the legacy Databroker interface to `raw`. |
| Packaged `collection`, interactive, without `--mock` | `<acronym>/raw` (lowercase acronym). |
| Packaged `collection --mock` | The temporary catalog in **that session**; it has no beamline data. |

On a configured NSLS-II analysis machine with the `nsls2` Tiled client profile,
you can read a legacy CSX run **without starting an acquisition session**:

```python
from tiled.client import from_profile

csx = from_profile("nsls2")["csx"]
csx.login()
c = csx["migration"]
```

At a CSX prompt, use the existing reader `c`, not the acquisition writer.
For account or access questions, see [NSLS-II computer accounts and data access](https://www.bnl.gov/nsls2/userguide/computer-accounts.php).
In the **legacy session that just collected the run**,
call `flush_tiled()` before reading it back: the two writers run in background
threads. This helper is not part of the packaged profile.

## Inspect the run before loading data

```python
uid = input("Full run UID: ").strip()
run = c[uid]
start = run.metadata["start"]
print(start.get("data_session"), start.get("scan_id"), start.get("plan_name"))
print(sorted(run))
```

Check the proposal and the stream names. For a completed run,
`run.metadata["stop"]["exit_status"]` tells you how it ended. If there is no
stop document yet, do not assume collection or writing has finished.

For a run with a `primary` stream, list its fields, choose a measured signal,
and read just the first point (one frame for a frame-per-point detector):

```python
primary = run["primary"]
print(list(primary))
field = input("Field name from the list: ").strip()
print(primary[field][0])
```

**No UID in the log?** Narrow the search to your proposal on the reading catalog.
Use the `pass-…` value recorded for that experiment, not necessarily the proposal
active today. Inspect candidate UIDs and start metadata rather than guessing.

```python
from tiled.queries import Eq

session = input("Data session (pass-...): ").strip()
matches = c.search(Eq("start.data_session", session))
print(matches.keys()[:10])
```

## When data looks missing

- **No matching run:** check identity, proposal and catalog first. A mock UID
  does not identify a live run. If `flush_tiled()` reports an error, keep the
  UID and error for staff; don't start a second acquisition.
- **Run is visible, image is not:** a detector can write a file separately
  while Tiled catalogs the reference. Seeing the run metadata does not prove
  that file can be read. Give staff the UID, stream, field and read error;
  leave the original file in place.

[Bluesky run documents](https://blueskyproject.io/bluesky/main/documents.html) ·
[How Tiled represents streams and detector files](https://blueskyproject.io/bluesky-tiled-plugins/explanations/layout.html)
