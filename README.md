# drosomark

Two annotation tools for multichannel recordings of Drosophila courtship song.

- **Mark**: an annotator marks every pulse and sine bout by hand, from scratch. The tool never
  proposes or moves a mark, every mark is stored at the exact sample clicked, and each sign-off is
  stamped with the version of the written marking rules it was made under. Use it for a test set.
- **Review**: a detector proposes pulses and sine bouts, and a person accepts, adjusts or rejects
  them. A spot-check pass re-checks a seeded random sample of accepted clips and reports an exact
  upper bound on the share that are wrong, per group. Use it for a training set.

Both work on any number of channels and any sample rate, and read their settings from one YAML file.

Work in progress: not ready for use yet.

## Development

```bash
uv venv --python 3.12 .venv
uv pip install -e ".[app,hdf5,dev]"
.venv/bin/pytest
```
