#' Set up the SurvivalPFN inference backend
#'
#' Create or reuse a private Python environment and acquire the release
#' checkpoint. This one-time setup uses the network and stores its files in
#' the SurvivalPFN R user cache.
#'
#' @param python Path to an existing Python 3.11 or 3.12 executable for
#'   creating the environment. By default, look for a compatible interpreter.
#' @param download_model Whether to download the public checkpoint (about
#'   75 MB). Set to `FALSE` to use an existing checkpoint with
#'   [survivalpfn()]'s `model_path` argument.
#'
#' @return Invisibly, the path to the Python virtual environment.
#'
#' @details
#' The installer uses CPU PyTorch. The R and Python architectures must match.
#' On macOS, the published PyTorch wheel requires native Apple Silicon and
#' macOS 14 or later. Install Python first if a compatible interpreter is
#' unavailable. Restart R after setup if another Python has already been
#' initialized. See the package README for environment selection and offline
#' use.
#'
#' @examples
#' \dontrun{
#' install_survivalpfn()
#' }
#' @export
install_survivalpfn <- function(python = NULL, download_model = TRUE) {
  if (!is.null(python) && !is_path(python)) {
    stop("`python` must be a path to a Python executable.", call. = FALSE)
  }
  if (!is.logical(download_model) || length(download_model) != 1L ||
      is.na(download_model)) {
    stop("`download_model` must be TRUE or FALSE.", call. = FALSE)
  }

  cache <- cache_dir()
  if (!dir.exists(cache) && !dir.create(cache, recursive = TRUE, showWarnings = FALSE) &&
      !dir.exists(cache)) {
    stop("Could not create the SurvivalPFN cache at ", shQuote(cache), ".",
         call. = FALSE)
  }
  lock <- filelock::lock(file.path(cache, "setup.lock"), timeout = 0)
  if (is.null(lock)) {
    stop("SurvivalPFN setup is already running. Retry after it finishes.", call. = FALSE)
  }
  on.exit(filelock::unlock(lock), add = TRUE)

  env <- backend_dir()
  if (!backend_ready(env)) {
    provision_backend(env, python)
  }
  if (download_model) {
    cache_checkpoint(file.path(cache, checkpoint_name))
  }

  if (reticulate::py_available()) {
    active <- normalizePath(reticulate::py_config()$prefix,
                            winslash = "/", mustWork = FALSE)
    installed <- normalizePath(env, winslash = "/", mustWork = FALSE)
    if (!identical(active, installed)) {
      message("Restart R to use the SurvivalPFN Python environment.")
    }
  }
  invisible(env)
}

provision_backend <- function(env, python) {
  platform <- Sys.info()[["sysname"]]
  if (identical(platform, "Darwin") &&
      (!R.version$arch %in% c("aarch64", "arm64") ||
       numeric_version(Sys.info()[["release"]]) < "23")) {
    stop("The bundled installer needs native Apple Silicon R on macOS 14 or later.",
         call. = FALSE)
  }

  venv_exists <- reticulate::virtualenv_exists(env)
  if (!venv_exists || !file.exists(reticulate::virtualenv_python(env))) {
    reticulate::virtualenv_create(
      env, python = find_python(python), packages = FALSE, module = "venv",
      system_site_packages = FALSE, force = venv_exists
    )
  }

  torch <- "torch==2.15.0"
  torch_index <- "https://pypi.org/simple"
  if (platform %in% c("Linux", "Windows")) {
    torch <- paste0(torch, "+cpu")
    torch_index <- "https://download.pytorch.org/whl/cpu"
  }
  pip_options <- c("--no-cache-dir", "--disable-pip-version-check")
  reticulate::virtualenv_install(
    env, packages = torch, pip_options = c(pip_options, "--index-url", torch_index)
  )
  reticulate::virtualenv_install(
    env, packages = paste0("survivalpfn==", backend_version),
    pip_options = c(pip_options, "--index-url", "https://pypi.org/simple")
  )

  if (!file.create(file.path(env, ".ready"))) {
    stop("Could not mark the SurvivalPFN Python environment ready.", call. = FALSE)
  }
}

find_python <- function(python) {
  if (is.null(python)) {
    withr::local_envvar(c(RETICULATE_USE_MANAGED_VENV = "no"))
    python <- tryCatch(
      reticulate::virtualenv_starter(">=3.11,<3.13"),
      error = function(error) NULL
    )
  }
  if (!is_path(python) || !readable_file(python)) {
    stop("Install Python 3.11 or 3.12, then rerun `install_survivalpfn()` ",
         "with `python` set to its executable path.", call. = FALSE)
  }

  python <- normalizePath(python, winslash = "/", mustWork = TRUE)
  probe <- paste(
    "import platform, sys;",
    "print(sys.implementation.name, f'{sys.version_info.major}.{sys.version_info.minor}',",
    "platform.machine())"
  )
  output <- suppressWarnings(system2(
    python, c("-I", "-c", shQuote(probe)), stdout = TRUE, stderr = TRUE
  ))
  arch <- c(amd64 = "x86_64", aarch64 = "arm64")
  normalize_arch <- function(value) {
    value <- tolower(value)
    if (value %in% names(arch)) arch[[value]] else value
  }

  if (length(output) == 1L && is.null(attr(output, "status"))) {
    probe <- strsplit(output, " ", fixed = TRUE)[[1L]]
    if (length(probe) == 3L && probe[[1L]] == "cpython" &&
        probe[[2L]] %in% c("3.11", "3.12") &&
        normalize_arch(probe[[3L]]) == normalize_arch(R.version$arch)) {
      return(python)
    }
  }
  stop("`python` must select CPython 3.11 or 3.12 with the same architecture as R.",
       call. = FALSE)
}

cache_checkpoint <- function(path) {
  if (readable_file(path) && identical(sha256_file(path), checkpoint_sha256)) {
    return(invisible(path))
  }

  url <- paste0("https://huggingface.co/shi-ang/SurvivalPFN/resolve/",
                checkpoint_revision, "/", checkpoint_name)
  temp <- tempfile("checkpoint-", tmpdir = dirname(path))
  on.exit(unlink(temp), add = TRUE)
  withr::local_options(list(timeout = max(600, getOption("timeout"))))
  status <- tryCatch(
    download_checkpoint(url, temp),
    error = function(error) {
      stop("Could not download the SurvivalPFN checkpoint. Retry setup or use ",
           "`model_path` with a local checkpoint.\n", conditionMessage(error),
           call. = FALSE)
    }
  )
  if (status != 0L || !readable_file(temp) ||
      !identical(sha256_file(temp), checkpoint_sha256)) {
    stop("The downloaded SurvivalPFN checkpoint failed verification. Retry setup.",
         call. = FALSE)
  }
  if (!file.rename(temp, path)) {
    stop("Could not move the verified checkpoint to ", shQuote(path), ".",
         call. = FALSE)
  }
  invisible(path)
}

sha256_file <- function(path) {
  digest::digest(file = path, algo = "sha256")
}

download_checkpoint <- function(url, path) {
  utils::download.file(url, path, method = "libcurl", mode = "wb")
}
