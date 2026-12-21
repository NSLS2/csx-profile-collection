# The CSX tools migration

```{warning}
The migration is still underway. The [packaged collection profile](../profiles/collection.md)
is not yet a replacement for the [legacy beamline session](../reference/beamline-session.md).
```

CSX is moving reusable definitions from the IPython profile collection in
`startup/` into the Python package at `src/csx_tools/`. Device classes,
acquisition plans and analysis functions can then be imported and tested
without loading a beamline session.

The goal is to keep startup scripts focused on session setup. When a detector
is migrated, its class moves into the package; the profile still creates the
named detector that users see at the prompt.
