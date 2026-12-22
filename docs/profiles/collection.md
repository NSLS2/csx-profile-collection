# Collection profile

{file}`src/csx_tools/profiles/collection.py` is the **packaged** profile.
It connects `storage_ring` and sets up the RunEngine and Tiled writer. It does
not load the CSX diffractometer, detectors or plans from the
[legacy session](../reference/beamline-session.md). To try it without beamline
services, use the [simulated run tutorial](../tutorials/first-run.md).

```mermaid
flowchart TD
    A["Read TLA and --mock"] --> B["Create RunEngine<br/>and metadata"]
    B --> C["Configure IPython<br/>and JSON logging"]
    C --> D["Connect Tiled<br/>and TiledWriter"]
    D --> E["Initialize devices"]
    E --> F["Callbacks, suspenders,<br/>and baseline"]
```

## Mock mode

Passing `--mock` uses local stand-ins for the beamline services:

| Service | Normal | Mock |
| --- | --- | --- |
| RunEngine metadata | Redis | In-memory dict with a fake proposal |
| Tiled | Beamline `raw` catalog | Temporary local catalog (`simple()`) |
| Devices | Connected over EPICS | Simulated by ophyd-async |
| Detector file paths | Derived from cycle and proposal | Based under {file}`/tmp` |
| Writer backups | Beamline's shared Tiled backup directory | {file}`/tmp/bluesky-docs` |
| JSON logs | `BLUESKY_JSON_LOG_DIR` when writable (default {file}`/var/log/bluesky`); otherwise {file}`/tmp/bluesky-logs` | {file}`/tmp/bluesky-logs` |

CI loads every profile in mock mode, so a profile that fails to load fails
the build.

## Walkthrough

### Imports

```{literalinclude} ../../src/csx_tools/profiles/collection.py
:language: python
:lineno-match:
:start-at: import argparse
:end-before: "# Have ophyd-async keep"
```

The profile imports bluesky (RunEngine, plans, callbacks), the NSLS-II
helpers in `nslsii` (storage ring device, path provider, suspenders,
proposal prompt, logging), ophyd-async device setup, the Tiled client, and
this package so it can record its version.

`bp`, `bps`, and `np` are not used by the profile itself. They are imported
so they are available in the interactive session.

### Preserve detector state

```{literalinclude} ../../src/csx_tools/profiles/collection.py
:language: python
:lineno-match:
:start-at: "# Have ophyd-async keep"
:end-before: "# Attempt to extract"
```

Tells ophyd-async detectors to leave settings that a plan does not set
explicitly as they are, instead of resetting them to defaults.

### Beamline acronym

```{literalinclude} ../../src/csx_tools/profiles/collection.py
:language: python
:lineno-match:
:start-at: "# Attempt to extract"
:end-before: "# Mechanism for passing"
```

Reads the three-letter acronym (TLA) from `ENDSTATION_ACRONYM`, falling
back to `BEAMLINE_ACRONYM`. The TLA selects the Tiled catalog, API key,
data directories, and the `group` metadata. The profile stops if neither
variable is set, **even in mock mode**. Set one for the command as shown in
the [tutorial](../tutorials/first-run.md); no manifest edit is needed.

### Command-line arguments

```{literalinclude} ../../src/csx_tools/profiles/collection.py
:language: python
:lineno-match:
:start-at: "# Mechanism for passing"
:end-before: "# Where TiledWriter"
```

Parses arguments passed after `--` on the IPython command line. The `start`
task forwards extra arguments, so `pixi run -e dev start --mock` sets `MOCK` to
`True`. See [Mock mode](#mock-mode).

### Tiled backup directory

```{literalinclude} ../../src/csx_tools/profiles/collection.py
:language: python
:lineno-match:
:start-at: "# Where TiledWriter"
:end-before: print_version_info(
```

If `TiledWriter` cannot write a document to Tiled, it saves it here so it
can be uploaded later.

### Version information

```{literalinclude} ../../src/csx_tools/profiles/collection.py
:language: python
:lineno-match:
:start-at: print_version_info(
:end-before: "# Construct a RunEngine"
```

Prints the versions of bluesky, ophyd-async, Tiled, and this package at
startup.

### RunEngine and metadata store

```{literalinclude} ../../src/csx_tools/profiles/collection.py
:language: python
:lineno-match:
:start-at: "# Construct a RunEngine"
:end-before: "# Display active proposal"
```

`RE.md` is attached to every run. Normally it is a `RedisJSONDict`, so
metadata such as the active proposal is shared with other beamline tools
and survives restarts. In mock mode it is a plain dict with a fake proposal
and the current cycle.

### Proposal information

```{literalinclude} ../../src/csx_tools/profiles/collection.py
:language: python
:lineno-match:
:start-at: "# Display active proposal"
:end-before: "# Add tools package version"
```

Prints the active proposal's title, type, and PI so users can confirm
their data goes to the right proposal.

### Package version metadata

```{literalinclude} ../../src/csx_tools/profiles/collection.py
:language: python
:lineno-match:
:start-at: "# Add tools package version"
:end-before: "# Beamline and facility"
```

Records this package's version in every run, alongside the versions
bluesky records for itself, ophyd, and ophyd-async.

### Beamline and facility metadata

```{literalinclude} ../../src/csx_tools/profiles/collection.py
:language: python
:lineno-match:
:start-at: "# Beamline and facility"
:end-before: "# Get the IPython shell"
```

`facility` is `NSLS-II` and `group` is the upper-case acronym. CSX is
**23-ID-1**, but this script currently leaves `beamline_id` empty; do not
use that field to select CSX runs from this profile.

### IPython session

```{literalinclude} ../../src/csx_tools/profiles/collection.py
:language: python
:lineno-match:
:start-at: "# Get the IPython shell"
:end-before: "# Write log records"
```

This block runs only in a terminal IPython shell. It:

- Shows the active proposal ID in the prompt.
- Enables bluesky magics such as `%mov` and `%wa`.
- Lets `await` run on the RunEngine's event loop at the prompt.
- Turns on interactive matplotlib so plots update live.
- Shortens tracebacks. Run `%xmode verbose` for full tracebacks.

### JSON logging

```{literalinclude} ../../src/csx_tools/profiles/collection.py
:language: python
:lineno-match:
:start-at: "# Write log records"
:end-before: "# Set up the Tiled clients"
```

Writes log records and a summary of every document as JSON lines, for
collection by Grafana Alloy and Loki. Logs go to `BLUESKY_JSON_LOG_DIR`,
falling back to {file}`/tmp/bluesky-logs` in mock mode or when that
directory is not writable.

### Tiled clients

```{literalinclude} ../../src/csx_tools/profiles/collection.py
:language: python
:lineno-match:
:start-at: "# Set up the Tiled clients"
:end-before: "# Subscribe the tiled writer"
```

Normally there are two clients for the beamline's `raw` catalog:

- `tiled_writing_client` authenticates with the
  `TILED_BLUESKY_WRITING_API_KEY_<TLA>` API key and sends the
  `tiled-qos: acquisition` header so its requests are prioritized.
- `tiled_reading_client`, also available as `c`, is for browsing data at
  the prompt. It is only created in interactive sessions.

In mock mode `c` and the writer use the same temporary local catalog. For
read-only lookup by run UID, see [Find a recorded run](../how-to/find-a-run.md).

### Tiled writer

```{literalinclude} ../../src/csx_tools/profiles/collection.py
:language: python
:lineno-match:
:start-at: "# Subscribe the tiled writer"
:end-before: "# Set up our default path provider"
```

Sends every document the RunEngine emits to Tiled. `BufferingWrapper`
queues documents in a background thread so slow writes do not stall scans.

### Path provider

```{literalinclude} ../../src/csx_tools/profiles/collection.py
:language: python
:lineno-match:
:start-at: "# Set up our default path provider"
:end-before: Initializing devices
```

Tells detectors where to write files, based on the proposal and cycle in
`RE.md`. Pass `path_provider` to detectors that write files. In mock mode
files go under {file}`/tmp`.

### Devices

```{literalinclude} ../../src/csx_tools/profiles/collection.py
:language: python
:lineno-match:
:start-at: Initializing devices
:end-before: "# Subscribe the best effort"
```

`init_devices` names the devices, connects them in parallel, and prints
connection status. In mock mode it substitutes simulated signals.

`storage_ring` provides the operating mode and beam current, and is used by
the suspender and baseline below.

### Live tables and plots

```{literalinclude} ../../src/csx_tools/profiles/collection.py
:language: python
:lineno-match:
:start-at: "# Subscribe the best effort"
:end-before: "# Configure the default terminal"
```

`BestEffortCallback` prints a live table and plots for each scan. Baseline
readings are left out of the table to keep it short.

### Progress bars and message hook

```{literalinclude} ../../src/csx_tools/profiles/collection.py
:language: python
:lineno-match:
:start-at: "# Configure the default terminal"
:end-before: "# Add a suspender"
```

Shows progress bars while the RunEngine waits on moves and acquisitions.
Uncomment `RE.msg_hook` to print every message the RunEngine processes,
which helps when debugging plans.

### Beam current suspender

```{literalinclude} ../../src/csx_tools/profiles/collection.py
:language: python
:lineno-match:
:start-at: "# Add a suspender"
:end-before: "# Optionally configure baseline"
```

The packaged profile passes a 100 mA threshold to `BeamCurrentSuspender`,
which uses ring current and operating mode to decide whether to suspend a
plan. This is an acquisition safeguard, not a personnel safety interlock.

### Baseline readings

```{literalinclude} ../../src/csx_tools/profiles/collection.py
:language: python
:lineno-match:
:start-at: "# Optionally configure baseline"
```

Reads the listed devices at the start and end of every run and stores the
readings in a separate `baseline` stream. Add devices whose state should
be recorded with every scan, such as slits or mirrors.
