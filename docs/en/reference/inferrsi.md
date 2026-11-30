# InferRSI source snapshot

[`inferrsi/`](../../../inferrsi/README.md) contains the complete tracked source tree of
[InferMatrixLab/InferRSI](https://github.com/InferMatrixLab/InferRSI), an inference optimization workbench.

## Provenance and layout

- Source revision: [`5798ec47650442c3303f16f423d64328bcd1b08d`][source-revision] (`main`, synced on 2026-11-30).
- All 2,973 tracked files retain their original contents and paths beneath `inferrsi/`, including dotfiles,
  source code, tests, documentation, examples, evidence, plugins, packaged skills and license notices.
- The `inferrsi` distribution uses [`inferrsi/pyproject.toml`](../../../inferrsi/pyproject.toml).
  Install it separately from the root `agentinfer` distribution.
- The copied `inferrsi/.github/` retains upstream workflow and issue templates. GitHub discovers active workflows
  from the repository-root `.github/workflows/`; the nested workflows remain source reference material.
- Root pre-commit hooks exclude this snapshot to preserve upstream formatting. Use InferRSI's own checks below.

### Local patches

A small patch is carried on top of the snapshot until it lands in
[InferMatrixLab/InferRSI](https://github.com/InferMatrixLab/InferRSI); the next snapshot sync would
overwrite it, so re-apply or drop it then:

- `apps/host/targets/git.py` — `repository_identity(repo, exclude=...)` resolves both the exclude root
  and each untracked candidate (a cyclic symlink is left unexcluded and hashed as its target text), so
  an exclude root named through a symlink filters the same output as the directory it points at.
  Covered by `tests/apps/test_runtime.py::RuntimeTests.test_exclude_reached_through_a_symlink_covers_its_target`,
  `test_exclude_does_not_swallow_a_sibling_of_the_symlink_target` and
  `test_exclude_tolerates_an_untracked_symlink_loop`.

## Installation and local checks

Use Python 3.10 or later. `setuptools-scm` normally derives the version from InferRSI's own Git tags.
Supply the version of this snapshot during installation. From the AgentInfer repository root, run the following in Bash.

```bash
cd inferrsi
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_INFERRSI=0.3.5.dev41+g5798ec476 python -m pip install -e ".[dev]"
```

On PowerShell, run these commands from the AgentInfer repository root.

```powershell
cd inferrsi
$env:SETUPTOOLS_SCM_PRETEND_VERSION_FOR_INFERRSI = '0.3.5.dev41+g5798ec476'
python -m pip install -e ".[dev]"
Remove-Item Env:SETUPTOOLS_SCM_PRETEND_VERSION_FOR_INFERRSI
```

Run the CPU smoke checks and lint from `inferrsi/`.

```bash
python -m inferrsi --help
python -m pytest tests/repository/test_smoke.py tests/contracts/test_claim.py
python -m ruff check src tests tools
```

The CPU tests validate workbench behavior; accelerator experiments and performance claims require their own
target environments and evidence. Imported historical results retain their upstream verification scope.

## Documentation

Start with the [InferRSI README](../../../inferrsi/README.md),
[quickstart](../../../inferrsi/docs/quickstart.md),
[operation guide](../../../inferrsi/docs/guides/operations.md), and
[contributor guide](../../../inferrsi/docs/contributing.md).

[source-revision]: https://github.com/InferMatrixLab/InferRSI/tree/5798ec47650442c3303f16f423d64328bcd1b08d
