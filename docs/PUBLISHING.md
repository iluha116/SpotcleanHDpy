# Publishing SpotCleanHD

The distribution name and import name are both `spotcleanhd`. Version `0.1.0`
is prepared as an alpha release.

## Before publishing

1. Review the author name, repository URLs, version, dependencies, and Python
   requirement in `pyproject.toml`.
2. Confirm that no private data, credentials, `.h5ad` files, Matrix Market
   files, or generated results are staged.
3. Run the release checks from a clean virtual environment:

   ```bash
   python -m pip install -e ".[dev]"
   pytest -q
   python -m build
   python -m twine check dist/*
   ```

4. Inspect the two archives in `dist/`. They should contain the package,
   metadata, README, and license, but no data or generated plots.
5. Commit the release, then tag it only when you are ready. PyPI releases are
   immutable: a file for version `0.1.0` cannot be replaced. Any correction
   requires a new version such as `0.1.1`.

The removed plot files still occupy about 25 MiB in the existing Git history.
That size is reasonable for GitHub and does not affect the PyPI archives. It can
only be removed by rewriting history and force-pushing; do that only from a
backup and after coordinating with every clone of the repository.

## Test on TestPyPI first

TestPyPI and PyPI use separate accounts. Create and verify a TestPyPI account,
create an API token, and upload the already-built archives:

```bash
python -m twine upload --repository testpypi dist/*
```

When prompted, use `__token__` as the username and the complete token (including
its `pypi-` prefix) as the password. Do not commit the token or store it in a
shell command.

Test the uploaded wheel in a fresh environment. Install dependencies from PyPI,
then install only SpotCleanHD from TestPyPI so that test-index dependency gaps
cannot select unexpected packages:

```bash
python -m venv /tmp/spotcleanhd-test
source /tmp/spotcleanhd-test/bin/activate
python -m pip install anndata numpy scipy
python -m pip install --index-url https://test.pypi.org/simple/ --no-deps spotcleanhd==0.1.0
python -c "from spotcleanhd import SpotCleanHD; print(SpotCleanHD)"
spotcleanhd --help
```

## Publish to PyPI (recommended: trusted publishing)

The repository includes `.github/workflows/release.yml`. It builds and tests the
package, checks the archives, and publishes only when a GitHub Release is
published. It uses OpenID Connect, so no long-lived PyPI token is stored in
GitHub.

1. Create and verify a PyPI account and enable two-factor authentication.
2. In GitHub, create an environment named `pypi`. Adding a required reviewer is
   strongly recommended.
3. In PyPI account settings, open **Publishing** and add a pending GitHub
   publisher with these exact values:

   - PyPI project name: `spotcleanhd`
   - Owner: `iluha116`
   - Repository: `SpotcleanHDpy`
   - Workflow: `release.yml`
   - Environment: `pypi`

4. Push the reviewed commit and tag:

   ```bash
   git add -A
   git diff --cached
   git commit -m "Prepare SpotCleanHD 0.1.0"
   git tag -a v0.1.0 -m "SpotCleanHD 0.1.0"
   git push origin master
   git push origin v0.1.0
   ```

5. On GitHub, create a release from `v0.1.0` and publish it. Watch the
   **Publish to PyPI** workflow and approve the `pypi` environment if prompted.
6. Verify the project page and install from a new environment:

   ```bash
   python -m pip install spotcleanhd==0.1.0
   python -c "import spotcleanhd; print(spotcleanhd.__version__)"
   ```

A pending publisher does not reserve the name until the first successful
upload, so do not leave a long gap between configuring it and publishing.

## Manual PyPI fallback

If trusted publishing is unavailable, create a PyPI API token and run:

```bash
python -m twine upload dist/*
```

Use `__token__` as the username and the token as the password. Prefer a
project-scoped token after the first release. Never put it in this repository.

Official references: [Python Packaging User Guide](https://packaging.python.org/en/latest/tutorials/packaging-projects/),
[creating a PyPI project with a pending trusted publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/),
and [publishing with a trusted publisher](https://docs.pypi.org/trusted-publishers/using-a-publisher/).
