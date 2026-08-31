# Releasing imbalanced-spdf to PyPI

Publishing is automated: when you publish a **GitHub Release**, a workflow builds
wheels for Linux / macOS / Windows (Python 3.9–3.13) plus a source distribution,
and uploads them to PyPI. You never build or upload from your laptop.

## One-time setup

1. **Get a PyPI API token**: <https://pypi.org/manage/account/token/>
   (scope it to this project after the first upload, or use an account-wide token
   for the first release).
2. **Add the token to GitHub**: repo → *Settings* → *Secrets and variables* →
   *Actions* → *New repository secret*
   - **Name:** `PYPI_API_TOKEN`
   - **Value:** the `pypi-…` token

## Cut a release

1. Bump the version in **both** places — they must match, and a mismatch has
   shipped before:
   - `pyproject.toml` → `version`
   - `imbalanced_spdf/__init__.py` → `__version__`
2. Add an entry to `docs/release_notes.rst`, moving the *Unreleased* section
   under the new version heading.
3. Commit and push to `main`.
4. On GitHub: *Releases* → *Draft a new release* → create a tag like `v0.1.0`,
   write notes, and **Publish release**.
5. The **Build and publish to PyPI** workflow runs and uploads to PyPI.
   Watch it under the *Actions* tab.

## Dry run (optional)

Trigger the workflow manually (*Actions* → *Build and publish to PyPI* →
*Run workflow*). It builds the wheels and sdist but **skips** the publish step,
so you can confirm the build is green before a real release.

## Test locally before releasing

```bash
python -m pip install build twine
python -m build                       # builds sdist + a wheel into dist/
python -m twine check dist/*          # validates metadata / long description
pip install dist/imbalanced_spdf-*.whl    # smoke-test the built wheel
```

Worth doing at least once from a clean tree. `python -m build --no-isolation`
will happily reuse a stale `imbalanced_spdf.egg-info/`, so delete that and
`build/` first or you will validate metadata that no longer reflects
`pyproject.toml`.

Verify the source distribution really builds the kernel, since that is the path
users on unusual platforms take:

```bash
pip install --force-reinstall --no-cache-dir dist/imbalanced-spdf-*.tar.gz
python -c "import imbalanced_spdf as isp; print(isp.HAVE_CYTHON_KERNEL)"
```

## Notes

- Wheels are built with `cibuildwheel`, configured in `pyproject.toml` under
  `[tool.cibuildwheel]`. That table is load-bearing: without it cibuildwheel
  targets Python versions this project does not claim, attempts
  musllinux / i686 / win32 / PyPy builds that are not tested, and never
  import-tests the wheels it produces. It runs `pytest {project}/tests -q`
  inside each wheel.
- The extension is built against the NumPy in `[build-system].requires`. A module
  built against NumPy 2 stays importable under NumPy >= 1.19, which is why the
  runtime bound can be `numpy>=1.24`.
- Compiled binaries (`*.pyd` / `*.so`) are **not** committed; CI builds them fresh.
- The Cython kernel is **optional**. `imbalanced_spdf/tree.py` falls back to a
  pure-NumPy scan when `imbalanced_spdf._scan` is missing, so a user without a
  compiler still gets a working install — slower, but bit-identical results.
