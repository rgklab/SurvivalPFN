## R CMD check results

Checked the source tarball with `R CMD check --as-cran` on Apple Silicon macOS
using R 4.6.2.

0 errors | 0 warnings | 1 note

The note reports a new submission. All 42 R test expectations passed.

## Python backend and model weights

SurvivalPFN exposes an R interface for right-censored survival prediction.
Inference runs locally through the published Python package and a pretrained
checkpoint. Users explicitly provision both with `install_survivalpfn()`, which
stores the environment and the verified 75 MB checkpoint in the standard R
user cache. Users may supply a local checkpoint for offline inference.
[Python release](https://pypi.org/project/survivalpfn/0.1.0/),
[Checkpoint and license](https://huggingface.co/shi-ang/SurvivalPFN)

Package installation, namespace loading, examples run by the check, and its
test suite use only R dependencies. The real CPU integration test runs
separately. It passed on Apple Silicon with Python 3.12 and PyTorch 2.15.0,
including fresh-session offline prediction and parity with Python. The
repository includes separate Linux, macOS, and Windows CI jobs.
