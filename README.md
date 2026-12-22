# csx_tools [![CI](https://github.com/NSLS2/csx-profile-collection/actions/workflows/ci.yml/badge.svg)](https://github.com/NSLS2/csx-profile-collection/actions/workflows/ci.yml) [![Docs](https://github.com/NSLS2/csx-profile-collection/actions/workflows/docs.yml/badge.svg)](https://nsls2.github.io/csx-profile-collection/)

Software for the Coherent Soft X-ray Scattering beamline (23-ID-1) at NSLS-II.

**[CSX beamline guide](https://nsls2.github.io/csx-profile-collection/)** ·
[Prepare for beam time](docs/how-to/prepare-for-beamtime.md) ·
[Try a simulated run](docs/tutorials/first-run.md) ·
[Contribute to the guide](docs/how-to/contribute.md)

## Repository layout

| Path | Contents |
| --- | --- |
| `startup/` | Scripts and `csx1` modules loaded by the legacy IPython profile (`--profile-dir=.`) |
| `src/csx_tools/analysis/` | Quick-look comparisons of runs stored in Tiled |
| `src/csx_tools/devices/` | ophyd-async devices |
| `src/csx_tools/plans/` | Bluesky plans |
| `src/csx_tools/utils.py` | Shared helpers used by devices and plans |
| `src/csx_tools/profiles/` | Bluesky profiles (e.g. `collection.py`) |
| `tests/` | Unit tests |
| `tests/startup/` | Tests of the `startup/` profile |
| `docs/` | Sphinx documentation sources (Markdown) |

## Getting started

The environment is managed with [pixi](https://pixi.sh). Install it, clone the
repository and list the available tasks:

```bash
git clone https://github.com/NSLS2/csx-profile-collection.git
cd csx-profile-collection
pixi task list
```

### Try the packaged profile without beamline access

```bash
ENDSTATION_ACRONYM=CSX BS_PROFILE=collection pixi run -e dev start --mock
```

This starts a local Tiled catalog and a simulated storage ring, not the legacy
beamline session. [Follow a reading from collection to retrieval](docs/tutorials/first-run.md).

### Beamline environments

For staff using a configured beamline environment: `pixi run start` loads the
repository root as an IPython profile and executes `startup/`. The `qs-backend`
and `qs-server` tasks in `qs` start the RE Manager for that profile and the
HTTP frontend, respectively. These are **not** simulator launch commands.
See [the CSX tools migration](docs/explanation/profiles-and-package.md).

## Quick look at recent runs

`BS_PROFILE=analysis pixi run -e dev start` opens a read-only Tiled session
without a RunEngine or devices. See the [analysis profile guide](docs/profiles/analysis.md)
for comparing scans, images and metadata while the collection session is busy.

## Development

| Task | Description |
| --- | --- |
| `pixi run tests` | Run the `startup/` profile tests (`test` environment) |
| `pixi run -e dev tests` | Run the `csx_tools` unit tests with coverage |
| `pixi run lint` | Run all pre-commit checks |
| `pixi run docs` | Build the HTML docs into `docs/_build/html` |
| `pixi run docs-live` | Serve the docs with live reload |
| `pixi run update-template` | Update from the copier template |

### Documentation

`docs/index.md` sets the header categories. Add each new Markdown page to its
category’s toctree in `docs/tutorial.md`, `docs/how-to.md`, `docs/reference.md`,
or `docs/explanation.md`. For Python API entries, edit NumPy-style docstrings
under `src/csx_tools/`, not the generated files in `docs/api/`. The
[contribution guide](docs/how-to/contribute.md) covers preview, review and publication.

## License

BSD-3-Clause, see [LICENSE](LICENSE).
