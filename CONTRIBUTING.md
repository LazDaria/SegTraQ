# Contributing

Contributions are welcome, and they are greatly appreciated! Every little bit helps, and credit will always be given.

You can contribute in many ways:

## Types of Contributions

### Report Bugs

Report bugs at https://github.com/LazDaria/segtraq/issues.

If you are reporting a bug, please include:

- Your operating system name and version.
- Any details about your local setup that might be helpful in troubleshooting.
- Detailed steps to reproduce the bug.

### Fix Bugs

Look through the GitHub issues for bugs. Anything tagged with "bug" and "help wanted" is open to whoever wants to implement it.

### Implement Features

Look through the GitHub issues for features. Anything tagged with "enhancement" and "help wanted" is open to whoever wants to implement it.

### Submit Feedback

The best way to send feedback is to file an issue at https://github.com/LazDaria/segtraq/issues.

If you are proposing a feature:

- Explain in detail how it would work.
- Keep the scope as narrow as possible, to make it easier to implement.
- Remember that this is a volunteer-driven project, and that contributions are welcome :)

## Get Started!

Ready to contribute? Here's how to set up `segtraq` for local development.

1. Fork the `segtraq` repo on GitHub.
2. Clone your fork locally:

   ```sh
   git clone git@github.com:your_name_here/segtraq.git
   ```

3. Install your local copy using uv:
```sh
   curl -LsSf https://astral.sh/uv/install.sh | sh
   cd segtraq/
   uv venv
   source .venv/bin/activate
   uv pip install -e ".[test]"
```

4. Download the test data:
```sh
   mkdir -p tests/data
   curl -L --fail --retry 3 \
          -o test_data.tar.gz \
          "https://zenodo.org/records/24835739/files/segtraq_test_data_v22.tar.gz?download=1"
   tar -xzf test_data.tar.gz -C tests
```
   Test data is not bundled with the repository. This step is required before running the test suite locally.

5. Create a branch for local development:

   ```sh
   git checkout -b name-of-your-bugfix-or-feature
   ```

   Now you can make your changes locally.

6. When you're done making changes, check that your changes pass linting and tests:
```sh
   make qa
   make test
```

7. Commit your changes and push your branch to GitHub:

   ```sh
   git add .
   git commit -m "Your detailed description of your changes."
   git push origin name-of-your-bugfix-or-feature
   ```

8. Submit a pull request through the GitHub website.

## Pull Request Guidelines

Before you submit a pull request, check that it meets these guidelines:

1. The pull request should include tests.
2. If the pull request adds functionality, the docs should be updated. Put your new functionality into a function with a docstring, and add the feature to the list in README.md. If it changes the public API or a recommended workflow, also update [AGENTS.md](AGENTS.md).
3. The pull request should work for Python 3.12 and 3.13. Tests run in GitHub Actions on every pull request to the main branch, make sure that the tests pass for all supported Python versions.

### Write Documentation

Docs are written as jupytext-paired `.py` files under `docs/notebooks/` — no
`.ipynb` files should be committed. To build the docs locally (requires the
test data from step 4 above):

```sh
uv pip install -e ".[docs]"
make docs
```

This executes the notebooks against real data and builds the HTML site into
`docs/_build/html`, together with the text-only versions for AI agents (`llms.txt`,
`llms-full.txt`, see `docs/_ext/llms_txt.py`). Please double-check the resulting HTML pages for correctness.
Maintainers can publish the built site with:

```sh
make deploy-docs
```

## Tips

To run a subset of tests:

```sh
make test tests/test_file.py
```

## Updating Test Data

A reminder for the devs on how to update test data.
To recompute the data for the snapshot tests,
run `python tests/generate_run_all_reference.py --output tests/data/proseg2_run_all.zarr`. 
Turn the data folder into a `.tar.gz` archive (`tar -czvf segtraq_test_data_vX.tar.gz data`),
and upload it to [Zenodo](https://zenodo.org/records/24835739).
Finally, update the download path in the contributing guide, in the GitHub workflows, 
and in test_data_version.txt.

## Dependency Compatibility

The `Dependency compatibility` workflow (`.github/workflows/compatibility.yml`) runs every Monday,
on manual dispatch, and on pull requests that change `pyproject.toml`. It runs the test suite twice:

- **lowest**: every dependency listed in `pyproject.toml` at its lower bound (Python 3.12),
- **latest**: the newest versions available on PyPI (Python 3.13).

If a scheduled run fails, an issue labelled `dependency-compatibility` is opened (or updated),
and it is closed automatically once the check passes again.

Please give every new dependency a lower bound, and add packages that SegTraQ imports directly
to `dependencies` even if another dependency already pulls them in. To reproduce the lowest check locally:

```bash
uv venv -p 3.12 /tmp/segtraq-lowest
VIRTUAL_ENV=/tmp/segtraq-lowest uv pip install --resolution lowest-direct -e ".[test,rctd]"
/tmp/segtraq-lowest/bin/python -m pytest --import-mode=importlib
```

## Code of Conduct

Please note that this project is released with a [Contributor Code of Conduct](CODE_OF_CONDUCT.md). By participating in this project you agree to abide by its terms.
