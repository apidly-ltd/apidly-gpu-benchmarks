# Publishing checklist

Run by the owner of the `apidly-ltd` GitHub organisation. Nothing here is automated.

## Zenodo DOI

1. Sign in to https://zenodo.org with the GitHub account that owns `apidly-ltd`, open Account > GitHub, and switch on `apidly-ltd/apidly-gpu-benchmarks`. (Organisation owner approval for the Zenodo OAuth app may be needed under the organisation's third-party access settings.)
2. Create a GitHub release with tag `v2026.11` (title "Apidly GPU benchmarks, November 2026"). Zenodo archives it and reads `.zenodo.json` for the metadata.
3. Copy the DOI from the Zenodo record, then:
   - add a badge to `README.md`: `[![DOI](https://zenodo.org/badge/DOI/<DOI>.svg)](https://doi.org/<DOI>)`
   - add `doi: <DOI>` to `CITATION.cff` and validate: `uvx cffconvert --validate`
   - commit to main (do not move the release tag).

## Kaggle

1. Replace `[OWNER_KAGGLE]` in `kaggle/dataset-metadata.json` with the Kaggle username that will own the dataset.
2. Put the API token in `~/.kaggle/kaggle.json` (Kaggle > Settings > API).
3. Confirm `kaggle/benchmarks-2026-11.csv` is identical to `data/benchmarks-2026-11.csv` (`cmp`).
4. `kaggle datasets create -p kaggle/` (add `--public` to publish immediately; the default is private).
5. Later versions: `kaggle datasets version -p kaggle/ -m "message"`.
