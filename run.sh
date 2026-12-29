#!/bin/sh
# Fetch the open data, rebuild every step, and check the numbers against results/final.json.
# Needs uv, git, node and about 3 GB of disk. Most of the time goes on downloads and the vision step.
set -e
cd "$(dirname "$0")"
uv sync -q --all-extras
r="uv run -q python -m unseen"
$r.fetch
$r.data
$r.model
$r.vision valid
$r.vision test
$r.errors valid
$r.final run
$r.export
$r.chart
uv run -q pytest -q
