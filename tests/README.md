# DiffSynth-Studio Testing Guide

`tests/` holds the executable test assets: GPU-free unit tests, self-contained integration test entry points, regression golden data, and shared test utilities. The CI workflow scripts live in the root-level `scripts/` directory, alongside `Jenkinsfile`.

```text
scripts/
├── run_ci.sh                       # Unified CI workflow
├── run_guard.sh                    # Discovers and runs all integration test_*.sh scripts
├── run_lint.sh                     # Python and shell syntax checks
└── run_unit_tests.sh               # GPU-free unit tests

tests/
├── README.md
├── unit/                           # Fast tests without GPUs, models, or datasets
├── integration/
│   └── wanvideo/
│       ├── test_Wan2.1-T2I-14B-relaion_art_mini.sh
│       └── test_Wan2.1-T2V-14B_openvidehd_mini.sh
├── regression/
│   └── wanvideo/
│       └── golden/                 # Reviewed T2I/T2V loss baselines
└── utils/
    └── compare_loss.py             # Loss-curve comparison tool

ci/
└── s5000.env                       # S5000 Jenkins image tag; same level as Jenkinsfile
```

## Integration script contract

Every shell test under `tests/integration/` must be named `test_*.sh`. Each entry point resolves the repository root from its own location, defines its training configuration, runs training, compares the produced loss curve to its golden baseline, writes a `guard_report.json`, and returns a nonzero status on failure. It can be invoked from any current working directory, for example:

```bash
bash /path/to/DiffSynth-Studio-musa-patch/tests/integration/wanvideo/test_Wan2.1-T2I-14B-relaion_art_mini.sh
```

These scripts do not source test-specific CI descriptors or common guard helpers. They still intentionally use the repository's model-training implementation (`examples/wanvideo/model_training/train.py` and `setup_env.sh`), the image's Python environment, and the configured dataset/model mounts.

## CI entry points

Run the complete CI workflow:

```bash
bash scripts/run_ci.sh
```

It performs environment preflight, shell/Python syntax checks, GPU-free unit tests, then discovers and runs every `tests/integration/**/test_*.sh` file. To run all integration tests directly:

```bash
bash scripts/run_guard.sh
```

The workflow scripts resolve paths relative to themselves and can also be called by absolute path from any working directory. Jenkins delegates to `scripts/run_ci.sh`; CI orchestration details remain outside the Jenkinsfile.

For local checks:

```bash
bash scripts/run_lint.sh
bash scripts/run_unit_tests.sh
python -m unittest -v tests.unit.test_compare_loss
```

## CI image configuration

Shared storage paths (`CI_DATASET_ROOT`, `CI_MODEL_ROOT`, `CI_MTWASSETS_ROOT`, `CI_OPENVIDHD_ROOT`, `CI_MODEL_T2V_14B`) are public defaults in `ci/s5000.env`. Internal-only values (`CI_IMAGE`, connection names) come from `$HOME/.local/ci.env`, baked into the CI image. Jenkins overrides all of them via credentials at runtime.

## Local paths for internal development

Training dataset/model paths are set by each developer in their own `~/.bashrc` (see the repo README) — the project tree ships only public placeholders. The integration scripts resolve paths as: environment variable → `CI_*` value from `ci/s5000.env` → public placeholder.

The Jenkins pipeline injects internal values via Jenkins credentials; it does not depend on any per-developer file in the repo.

## Golden baselines

The reviewed baselines are stored under `tests/regression/wanvideo/golden/`:

- `Wan2.1-T2I-14B-relaion_art_loss_golden.csv`
- `Wan2.1-T2V-14B_openvidehd_loss_golden.csv`

They contain the reference loss curves for the corresponding 100-step mini training runs. Jenkins must never regenerate or silently replace golden files; updates require an independent, auditable change.

## Lint policy

The first CI phase keeps lint lightweight:

- Python bytecode compilation with `compileall`.
- Bash syntax validation with `bash -n`.
- Integration shell test naming validation (`test_*.sh`).

Black, Pylint, clang-format, and ShellCheck are not currently enforced.
