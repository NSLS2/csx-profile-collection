# Collection profile

{file}`src/csx_tools/profiles/collection.py` is the main data
collection profile. It builds a RunEngine with proposal metadata, sends
documents to Tiled, writes JSON logs, connects devices, and installs the
callbacks, suspenders, and baseline readings used by every scan.

Start it with:

```bash
BS_PROFILE=collection pixi run -e dev start
```

```mermaid
flowchart TD
    A["Read TLA and --mock"] --> B["Create RunEngine<br/>and metadata"]
    B --> C["Configure IPython<br/>and JSON logging"]
    C --> D["Connect Tiled<br/>and TiledWriter"]
    D --> E["Initialize devices"]
    E --> F["Callbacks, suspenders,<br/>and baseline"]
```

## Mock mode

Passing `--mock` replaces every beamline service with a local stand-in, so
the profile runs on a laptop or in CI:

| Service | Normal | Mock |
| --- | --- | --- |
| RunEngine metadata | Redis | In-memory dict with a fake proposal |
| Tiled | `https://tiled.nsls2.bnl.gov` | Local `SimpleTiledServer` |
| Devices | Connected over EPICS | Simulated by ophyd-async |
| Data and backups | {file}`/nsls2/data/<tla>/` | {file}`/tmp` |
| JSON logs | {file}`/var/log/bluesky` | {file}`/tmp/bluesky-logs` |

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
variable is set. On machines without them, such as a laptop or CI, set one
in the `start` task's `env` table in {file}`pixi.toml`.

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

Static metadata for every run. Set `beamline_id` to the beamline's ID, for
example `27-ID-1`.

### IPython session

```{literalinclude} ../../src/csx_tools/profiles/collection.py
:language: python
:lineno-match:
:start-at: "# Get the IPython shell"
:end-before: "# Write log records"
```

Only runs in an interactive terminal session, not when the profile is
loaded by the queueserver. It:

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

In mock mode both are a local `SimpleTiledServer`.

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

Devices created inside `init_devices` are named after their variable and
connected in parallel, and each prints its connection status. In mock mode
they are simulated. Add the beamline's devices here.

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

Pauses the running plan when the beam current drops below 100 mA and
resumes it once the beam is back.

### Baseline readings

```{literalinclude} ../../src/csx_tools/profiles/collection.py
:language: python
:lineno-match:
:start-at: "# Optionally configure baseline"
```

Reads the listed devices at the start and end of every run and stores the
readings in a separate `baseline` stream. Add devices whose state should
be recorded with every scan, such as slits or mirrors.
