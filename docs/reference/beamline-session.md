# Legacy CSX devices and plans

These names belong to the **legacy IPython session** under `startup/`, not to
`csx_tools`. A definition here is not evidence that an instrument is installed,
configured for your sample, or safe to move. For live operation, follow your
CSX local contact's instructions.

## Beam path and endstation

| At the prompt | What it describes | Where it is configured |
| --- | --- | --- |
| `epu1`, `epu2`; `ring_curr` | Elliptically polarizing undulators; storage-ring current readback | [Accelerator](https://github.com/NSLS2/csx-profile-collection/blob/main/startup/csx1/startup/accelerator.py) |
| `pgm.energy`, `m1a`, `m3a` | Monochromator photon energy (eV) and mirrors | [Optics](https://github.com/NSLS2/csx-profile-collection/blob/main/startup/csx1/startup/optics.py) |
| `slt1`, `slt2`, `slt3`, `inout` | Gap/center slits, pinhole stage, and insertable beam block, respectively | [Optics](https://github.com/NSLS2/csx-profile-collection/blob/main/startup/csx1/startup/optics.py) |
| `tardis`; `theta`, `delta`, `gamma` | Diffractometer and its physical sample/detector angles | [TARDIS geometry](https://github.com/NSLS2/csx-profile-collection/blob/main/startup/csx1/startup/tardis.py) |
| `sx`, `say`, `saz`; `sy`, `sz`; `stemp` | Sample-stage axes, virtual sample axes, and temperature controller | [Endstation](https://github.com/NSLS2/csx-profile-collection/blob/main/startup/csx1/startup/endstation.py) |
| `nanop`, `mpx`, `mpy`, `mpz` | Nanopositioner stages and paired axes that preserve a top/bottom offset | [Nanopositioners](https://github.com/NSLS2/csx-profile-collection/blob/main/startup/02-nanops.py) |

**HKL is not three motor angles.** `tardis.position` reports the scattering
vector in the crystal's reciprocal-lattice coordinates `(h, k, l)`;
`tardis.real_position` reports the instrument angles. Converting between them
requires the sample lattice, its orientation (the UB matrix), and the photon
energy. The startup script remaps the [hklpy](https://blueskyproject.io/hklpy/)
axis names and does not establish your sample's orientation.

## Which detector reading did I record?

| Legacy name | Data to expect |
| --- | --- |
| `sclr`, `mcs`, `softglue` | Scaler channels, multichannel-scaler waveforms, and SoftGlue counts, respectively. |
| `cam_dif` vs `cam_dif_hdf5` | Diagnostic camera statistics (such as intensity totals) vs an HDF5 image-writing configuration. A statistics field is not a saved image. |
| `axis_standard`, `axis_cont` | Triggered and continuous/circular-buffer configurations of the **same** AXIS CMOS camera. Both record image files and region-of-interest settings. |

[Detector configuration](https://github.com/NSLS2/csx-profile-collection/blob/main/startup/csx1/startup/detectors.py) ·
[Area detector classes](https://github.com/NSLS2/csx-profile-collection/blob/main/startup/csx1/devices/areadetector.py) ·
[SoftGlue](https://github.com/NSLS2/csx-profile-collection/blob/main/startup/90-softGluescalar.py).
Older runs can contain `fccd` fields; the FastCCD instance is commented out in
this profile. Choose fields from [the recorded run](../how-to/find-a-run.md),
not from today's prompt.

## Measurement plans

| Name | What distinguishes it |
| --- | --- |
| `ct`, `asc`, `rsc` | Short names for `count`, `scan` (absolute positions) and `rel_scan` (offsets from the starting position). |
| [`EfixQ`, `EfixQapprox`](https://github.com/NSLS2/csx-profile-collection/blob/main/startup/csx1/plans/qplans.py) | Step photon energy in eV. `EfixQ` uses the sample orientation to follow a fixed HKL with `theta`, `delta` and `gamma`; `EfixQapprox` uses the starting `theta`/`delta` geometry instead. |
| [`E_ramp`](https://github.com/NSLS2/csx-profile-collection/blob/main/startup/80-eramp.py) | Read detectors during a monochromator energy ramp, with `epu2` tracking the measured energy. This is not a series of settled energy steps. |
| [`pol_L`, `pol_C`](https://github.com/NSLS2/csx-profile-collection/blob/main/startup/99-helper_functions.py) | Select linear or circular polarization. These plans change the undulator and feedback, not just a metadata label. |
| [`spiral_continuous`](https://github.com/NSLS2/csx-profile-collection/blob/main/startup/csx1/plans/nanop.py) | Sample two axes at discrete points on a spiral of increasing radius. Despite the name, this is a step scan. |

## Session services and source boundaries

At the legacy prompt, `RE.state` reports the RunEngine state, `whoami()` reports
who is reading Tiled, and `whichproposal()` reports the `data_session` recorded
in new runs. Changing the reader login does not change the active proposal.

- [`00-nsls2-tools.py`](https://github.com/NSLS2/csx-profile-collection/blob/main/startup/00-nsls2-tools.py)
  sets up `RE`, Tiled, logging and the live table/plots (`bec`), then imports
  [`csx1.startup`](https://github.com/NSLS2/csx-profile-collection/blob/main/startup/csx1/startup/__init__.py).
  IPython executes the other top-level `startup/*.py` files in name order.
  Files ending in `.notnow` and the unimported `csx1/plans/xpcs.py` are not
  part of that namespace.
- [`sd.baseline`](https://github.com/NSLS2/csx-profile-collection/blob/main/startup/csx1/startup/settings.py)
  records context such as angles, monochromator and temperature at run start
  and end. Hiding baseline rows from the terminal does not remove them from
  the recorded run.
- The [legacy shutter suspender](https://github.com/NSLS2/csx-profile-collection/blob/main/startup/csx1/startup/suspenders.py)
  waits on the front-end shutter. The [packaged profile](../profiles/collection.md)
  installs a ring-current suspender instead. Neither defines safe operating
  limits; consult the local contact for an interruption.

See [the CSX tools migration](../explanation/profiles-and-package.md) for where reusable definitions are moving.
