# Packaged profiles

The scripts in {file}`src/csx_tools/profiles/` set up IPython sessions:
[collection](collection.md) assembles the RunEngine, metadata, storage,
logging and devices for a Bluesky session, and [analysis](analysis.md) reads
saved runs from Tiled without a RunEngine or devices. They do **not** load the
legacy {file}`startup/` directory. For the names in that session, see
[CSX devices and plans](../reference/beamline-session.md).

## Start a profile

`BS_PROFILE` selects the script by file name without `.py`; `--mock` selects
simulated devices and local services. For a complete example, including the
beamline acronym the collection profile requires, use the
[first-run tutorial](../tutorials/first-run.md). Without `--mock` the script
attempts real beamline or Tiled connections.

## Add a profile page

See [how to contribute](../how-to/contribute.md) for page naming,
source excerpts and the documentation build.

```{toctree}
:maxdepth: 1
:glob:

*
```
