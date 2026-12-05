# Contributing

Thanks for helping. The data are measurements, so accuracy matters more than volume.

## Report a problem

Open an issue at https://github.com/apidly-ltd/apidly-gpu-benchmarks/issues using the data issue form: the row (GPU class and test), what looks wrong, and your own measurement with the harness version if you have one. Security problems go to hello@apidly.com; see the [security policy](https://github.com/apidly-ltd/apidly-gpu-benchmarks/security/policy).

## Propose a change

- Harness or script fixes: edit `scripts/` and run `python3 scripts/validate.py` before opening a pull request.
- New or corrected measurements: describe how the run was made against `methodology.md`; data files are rebuilt by `scripts/export.py`, so do not edit the CSV or JSON by hand.

Data are CC BY 4.0 ([LICENSE-DATA.txt](./LICENSE-DATA.txt)); scripts are Apache-2.0 ([LICENSE](./LICENSE)). By contributing you agree to those terms.
