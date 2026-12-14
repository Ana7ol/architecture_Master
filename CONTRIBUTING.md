# Working together on GitHub

Keep `main` runnable. Give each task a focused branch from current `main`, such as `feature/dimension-bindings`, `fix/shortcut-routing` or `docs/import-examples`. Create a branch for a concrete task and retire it after merge.

A useful request for an agent is short and testable.

> Start from the latest main. On feature/attention-example, add an example with different source and target lengths. Check the scores against the cited equation, regenerate the diagrams, run all checks, and open a PR for review. Leave merging to me.

For a bug, include the smallest failing graph, actual output and expected result. First reproduce the problem in a test. Keep unrelated changes out of the fix. For concurrent work, use separate Git worktrees or assign disjoint files.

## Local checks

```sh
python -m pip install -e '.[dev]'
python -m pytest -q
ruff check src tests
ruff format --check src tests
git diff --check
```

GitHub Actions checks main, feature and fix branches, and pull requests. The [release workflow](docs/use-cases.md#reproduce-the-ci-artifact) publishes tested packages and demos on matching version tags. When changing a graph or the renderer, regenerate the affected examples with `python examples/render_gallery.py` and inspect the resulting SVGs. Keep source PDFs, screenshots, environment files and scratch exports out of commits.

## Review

Explain the change, how to reproduce it and which checks passed. Include a rendered preview for visual changes. Flag assumptions about source material. After review and passing checks, squash-merge the PR, update the local main branch, then remove the finished branch. Tag stable milestones with a version such as `v0.1.0`.
