#!/bin/sh
# Regenerate the pinned requirements files (*.txt) from the *.in files. Run from the repo root:
#   docker run --rm -v "${PWD}:/w" -w /w ghcr.io/astral-sh/uv:0.14.0-python3.13-trixie-slim sh requirements/lock.sh
# Extra arguments are passed to uv, e.g. --upgrade or --upgrade-package mcp.
#
# --universal: one lock file valid for every Python version CI tests (3.11 to 3.13),
#              with environment markers where a package differs between versions.
# --output-file (not -o): Dependabot finds the output file through this flag in the file header.
# Runs inside requirements/, so the headers name plain files (base.txt), as Dependabot expects.
# Keep the uv version in sync with the "lockfiles" job in .github/workflows/tests.yml.
set -eu
cd "$(dirname "$0")"
uv pip compile base.in --universal --python-version 3.11 --output-file base.txt "$@"
uv pip compile dev.in  --universal --python-version 3.11 --output-file dev.txt  "$@"
