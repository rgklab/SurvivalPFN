backend_version <- "0.1.0"
checkpoint_name <- "survivalpfn_v0.1.pt"
checkpoint_revision <- "a4ccf9950c73723ca20296f624e649f344e2165a"
checkpoint_sha256 <- "a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb"

cache_dir <- function() {
  tools::R_user_dir("survivalpfn", "cache")
}

backend_dir <- function() {
  file.path(cache_dir(), paste0("r-survivalpfn-", backend_version))
}

backend_ready <- function(path) {
  file.exists(file.path(path, ".ready")) && reticulate::virtualenv_exists(path) &&
    file.exists(reticulate::virtualenv_python(path))
}

resolve_checkpoint <- function(model_path) {
  if (is.null(model_path)) {
    model_path <- file.path(cache_dir(), checkpoint_name)
    if (!readable_file(model_path)) {
      stop("The SurvivalPFN checkpoint is missing. Run `install_survivalpfn()` ",
           "or supply an existing local file in `model_path`.", call. = FALSE)
    }
  } else if (!is_path(model_path) || !readable_file(model_path)) {
    stop("`model_path` must be the path to a readable local checkpoint file.",
         call. = FALSE)
  }
  normalizePath(model_path, winslash = "/", mustWork = TRUE)
}

is_path <- function(path) {
  is.character(path) && length(path) == 1L && !is.na(path) && nzchar(path)
}

readable_file <- function(path) {
  path <- path.expand(path)
  file.exists(path) && !dir.exists(path) && file.access(path, 4L) == 0L
}

import_backend <- function() {
  # A first fit may select an existing environment, but it must not create one.
  withr::local_envvar(c(RETICULATE_USE_MANAGED_VENV = "no"))
  if (!reticulate::py_available() && identical(Sys.getenv("RETICULATE_PYTHON"), "managed")) {
    stop("For SurvivalPFN, set `RETICULATE_PYTHON` to an installed interpreter ",
         "or unset it to use the environment from `install_survivalpfn()`.",
         call. = FALSE)
  }
  env <- backend_dir()
  delay <- if (backend_ready(env)) list(environment = env) else FALSE

  tryCatch({
    metadata <- reticulate::import("importlib.metadata", convert = FALSE, delay_load = delay)
    distribution <- metadata$distribution("survivalpfn")
    version <- reticulate::py_to_r(distribution$version)
    if (!identical(version, backend_version)) {
      stop("Found Python survivalpfn ", version, " but need ", backend_version, ".",
           call. = FALSE)
    }

    # Prefer the installed distribution when the working directory is a source checkout.
    library_path <- reticulate::py_str(distribution$locate_file(""))
    backend <- reticulate::import_from_path("survivalpfn", library_path, convert = FALSE)
    installed <- file.path(library_path, "survivalpfn", "__init__.py")
    if (file.exists(installed) && !identical(
      normalizePath(reticulate::py_to_r(backend[["__file__"]]), winslash = "/"),
      normalizePath(installed, winslash = "/")
    )) {
      stop("A different copy of the Python module `survivalpfn` is already loaded.",
           call. = FALSE)
    }
    backend
  }, error = function(error) {
    stop("Could not load the SurvivalPFN Python backend. Run ",
         "`install_survivalpfn()` and restart R, or set `RETICULATE_PYTHON` ",
         "to a compatible environment before Python initializes.\n",
         conditionMessage(error), call. = FALSE)
  })
}

fit_backend <- function(x, time, event, checkpoint) {
  backend <- import_backend()
  estimator <- backend$SurvivalEstimator(device = "cpu", model_path = checkpoint)
  tryCatch(
    with_cpu_limit(estimator$fit(
      X = reticulate::np_array(x, dtype = "float32"),
      T = reticulate::np_array(as.numeric(time), dtype = "float32"),
      delta = reticulate::np_array(as.numeric(event), dtype = "float32")
    )),
    error = function(error) {
      stop("SurvivalPFN could not fit with checkpoint ", shQuote(checkpoint),
           ".\n", conditionMessage(error), call. = FALSE)
    }
  )
  estimator
}

predict_backend <- function(estimator, x, times) {
  if (reticulate::py_is_null_xptr(estimator)) {
    stop("This SurvivalPFN fit belongs to a previous R session. Refit the model ",
         "with `survivalpfn()` before predicting.", call. = FALSE)
  }

  with_cpu_limit({
    x <- reticulate::np_array(x, dtype = "float32")
    result <- if (is.null(times)) {
      estimator$predict_event_time(x, type = "median")
    } else {
      estimator$S(x, reticulate::np_array(as.numeric(times), dtype = "float32"))
    }
    reticulate::py_to_r(result)
  })
}

with_cpu_limit <- function(code) {
  # scikit-learn provides threadpoolctl for both BLAS and OpenMP runtimes.
  threadpoolctl <- reticulate::import("threadpoolctl", convert = FALSE)
  limits <- threadpoolctl$threadpool_limits(limits = 2L)
  on.exit(limits$restore_original_limits(), add = TRUE)
  force(code)
}
