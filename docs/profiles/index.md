# Profiles

A profile is an IPython startup script in
{file}`src/csx_tools/profiles/` that sets up a bluesky session:
the RunEngine, metadata, data storage, logging, and devices. Each profile
has a page here that walks through it block by block.

## Start a profile

Set `BS_PROFILE` to the profile's file name, without `.py`:

```bash
BS_PROFILE=collection pixi run -e dev start
```

Add `--mock` to run with simulated devices and metadata, without access to
beamline services:

```bash
BS_PROFILE=collection pixi run -e dev start --mock
```

## Add a profile page

Every profile needs a page in {file}`docs/profiles/` with the same name,
using hyphens instead of underscores (`my_profile.py` becomes
`my-profile.md`). The unit tests fail if a page is missing.

Show the code with `{literalinclude}` and `:start-at:` / `:end-before:`
markers, not by pasting it. If the profile changes so that a marker no
longer matches, the docs build fails, so the page cannot silently drift
from the code.

```{toctree}
:maxdepth: 1
:glob:

*
```
