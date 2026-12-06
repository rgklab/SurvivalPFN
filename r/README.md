# SurvivalPFN for R

SurvivalPFN predicts event-time distributions from right-censored context data.
The R package runs the pretrained model locally through the published Python
package. [Paper](https://arxiv.org/abs/2605.15488)

## Install and set up

From the repository root, install the R package from the `r` directory.

```r
install.packages(c("digest", "filelock", "reticulate", "survival", "withr"))
install.packages("r", repos = NULL, type = "source")
```

You can also pass the path to the built `survivalpfn_0.1.0.tar.gz` to the second
command. To set up inference, install Python 3.11 or 3.12 and run the following
once from a fresh R session. [Python downloads](https://www.python.org/downloads/)

```r
library(survivalpfn)
install_survivalpfn()
```

This command installs CPU PyTorch and the Python backend in a private virtual
environment. It also downloads the verified 75 MB checkpoint. Both are stored
under `tools::R_user_dir("survivalpfn", "cache")`. Setup targets native Apple
Silicon on macOS 14 or newer, x86-64 Linux with glibc 2.28 or newer, and x64 Windows.

If R cannot find Python, provide its executable path with
`install_survivalpfn(python = "/path/to/python")`. If another Python is already
active, restart R. An activated or project-local environment, or an explicit
`RETICULATE_PYTHON` can take precedence over the new environment. To select the
installed environment directly, run this in a fresh session before any code
initializes Python. [Reticulate environment discovery](https://rstudio.github.io/reticulate/articles/versions.html)

```r
env <- survivalpfn::install_survivalpfn()
reticulate::use_virtualenv(env, required = TRUE)
```

## Fit and predict

```r
library(survivalpfn)
library(survival)

train <- data.frame(
  time = c(1, 2, 3, 4, 5, 6),
  event = c(1, 0, 1, 1, 0, 1),
  age = c(60, 41, 55, 48, 37, 52),
  group = factor(c("a", "a", "b", "a", "b", "b"))
)
query <- data.frame(age = c(42, 58), group = c("a", "b"))

fit <- survivalpfn(Surv(time, event) ~ age + group, data = train)
predict(fit, query)
predict(fit, query, times = c(0, 2, 4, 6))

numeric_fit <- survivalpfn(train["age"], train$time, train$event)
predict(numeric_fit, query["age"])
```

`event` is `1` for an observed event and `0` for right censoring. Times use
the same units throughout. The default prediction gives one median event time
per row. Supplying `times` gives a matrix of survival probabilities with
observations in rows and the requested times in columns. A median can be
`Inf` when the model assigns at least half its probability beyond the finite
prediction grid. Keep the inputs and refit when starting a new R session.

## Use an existing backend or checkpoint

For a Python environment you manage, install `survivalpfn==0.1.0` and a compatible
CPU build of PyTorch into it. Set `RETICULATE_PYTHON` to that environment's
Python executable before Python starts in R. You can then fit with a downloaded
checkpoint file, including with the network disconnected.
[PyPI release](https://pypi.org/project/survivalpfn/0.1.0/),
[Published checkpoint](https://huggingface.co/shi-ang/SurvivalPFN)

```r
Sys.setenv(RETICULATE_PYTHON = "/path/to/venv/bin/python")
fit <- survivalpfn(
  survival::Surv(time, event) ~ age + group,
  data = train,
  model_path = "/path/to/survivalpfn_v0.1.pt"
)
```

To create the package-managed environment while using your own checkpoint,
call `install_survivalpfn(download_model = FALSE)` during setup.
