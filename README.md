# csx_tools [![CI](https://github.com/NSLS2/csx-profile-collection/actions/workflows/ci.yml/badge.svg)](https://github.com/NSLS2/csx-profile-collection/actions/workflows/ci.yml) [![Docs](https://github.com/NSLS2/csx-profile-collection/actions/workflows/docs.yml/badge.svg)](https://nsls2.github.io/csx-profile-collection/)

Tools for CSX beamline at NSLS-II

**Documentation:** <https://nsls2.github.io/csx-profile-collection/>

## Repository layout

| Path | Contents |
| --- | --- |
| `startup/` | IPython profile directory (`ipython --profile-dir=.`) |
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

### Start the startup/ profile

The repository root is an IPython profile directory: `startup/` runs in the `terminal`,
`qs`, and `test` environments, which do not install the `csx_tools` package.

```bash
pixi run start
```

### Start the collection profile

Profiles in `src/csx_tools/profiles/` run in the `dev` environment; CI loads each one
with `--mock`.

```bash
BS_PROFILE=collection pixi run -e dev start
```

Add `--mock` to run with simulated devices and metadata (no beamline access needed):

```bash
BS_PROFILE=collection pixi run -e dev start --mock
```

The profile reads the beamline acronym from `ENDSTATION_ACRONYM` or
`BEAMLINE_ACRONYM`; set one in the `start` task's `env` table in `pixi.toml`. See the
[profile documentation](https://nsls2.github.io/csx-profile-collection/profiles/collection.html) for a walkthrough of
what the profile does.

### Queueserver

```bash
pixi run -e qs qs-backend   # RE Manager using the startup/ profile
pixi run -e qs qs-server    # HTTP server on localhost:60610
```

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

Sources live in `docs/` (Markdown, with `docs/index.md` as the entry point) and follow
the [N2SN Docs](https://github.com/NSLS2/n2sndocs) conventions. Each profile has a
walkthrough page in `docs/profiles/`.

The docs are built with Sphinx and published to GitHub Pages by the `Docs` workflow on
every push to `main`; set the repository's Pages source to "GitHub Actions". Pull
requests build the docs (warnings are errors) and upload the result as a
`github-pages` artifact for inspection.

## License

BSD-3-Clause, see [LICENSE](LICENSE).
