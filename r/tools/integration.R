# Run the two phases in separate R sessions. For local parity with an existing
# Python environment, use predict followed by the path to the release weights.
library(survivalpfn)
library(survival)

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) %in% c(1L, 2L), args[[1L]] %in% c("setup", "predict"))
stopifnot(!reticulate::py_available())

if (args[[1L]] == "setup") {
  python <- if (length(args) == 2L) args[[2L]] else unname(Sys.which("python"))
  install_survivalpfn(python = python)
  stopifnot(!reticulate::py_available())
  quit(save = "no")
}

Sys.setenv(HF_HUB_OFFLINE = "1", PIP_NO_INDEX = "1")
model_path <- if (length(args) == 2L) args[[2L]] else NULL
if (is.null(model_path)) {
  env <- install_survivalpfn()
  checkpoint <- file.path(tools::R_user_dir("survivalpfn", "cache"),
                          "survivalpfn_v0.1.pt")
} else {
  checkpoint <- model_path
}
stopifnot(!reticulate::py_available())

train <- data.frame(
  time = seq_len(16), event = rep(c(1, 0, 1, 1), 4),
  x1 = sin(seq_len(16)), x2 = seq_len(16) / 7
)
query <- data.frame(
  x1 = c(-0.8, 0.45, NA), x2 = c(1.1, 0.5, 3.2),
  row.names = c("first", "second", "third")
)
times <- c(10, 0, 5, 1, 50, 5)
fit <- survivalpfn(Surv(time, event) ~ ., data = train, model_path = model_path)
numeric_fit <- survivalpfn(
  as.matrix(train[c("x1", "x2")]), train$time, train$event,
  model_path = checkpoint
)

if (is.null(model_path)) {
  stopifnot(identical(
    normalizePath(reticulate::py_config()$prefix, winslash = "/"),
    normalizePath(env, winslash = "/")
  ))
}

# Create independent reference arrays from Python lists to check row ordering
# and dtype conversion across the R and Python boundary.
numpy <- reticulate::import("numpy", convert = FALSE)
array32 <- function(x) numpy$array(x, dtype = "float32")
rows <- function(x) {
  x <- as.matrix(x)
  x[is.na(x)] <- NaN
  lapply(seq_len(nrow(x)), function(row) as.list(unname(x[row, ])))
}
backend <- reticulate::import("survivalpfn", convert = FALSE)
metadata <- reticulate::import("importlib.metadata", convert = FALSE)
distribution <- metadata$distribution("survivalpfn")
installed <- file.path(reticulate::py_str(distribution$locate_file("")),
                       "survivalpfn", "__init__.py")
stopifnot(file.exists(installed), identical(
  normalizePath(reticulate::py_to_r(backend[["__file__"]]), winslash = "/"),
  normalizePath(installed, winslash = "/")
))
reference <- backend$SurvivalEstimator(
  device = "cpu", model_path = normalizePath(checkpoint, winslash = "/")
)
invisible(reference$fit(
  X = array32(rows(train[c("x1", "x2")])),
  T = array32(as.list(train$time)),
  delta = array32(as.list(train$event))
))
new_x <- array32(rows(query))
median <- as.numeric(reticulate::py_to_r(reference$predict_event_time(new_x)))
curve <- reticulate::py_to_r(reference$S(new_x, array32(as.list(times))))

for (model in list(fit, numeric_fit)) {
  pred_median <- predict(model, query)
  pred_curve <- predict(model, query, times = times)
  stopifnot(
    isTRUE(all.equal(unname(pred_median), median, tolerance = 1e-5)),
    isTRUE(all.equal(unname(pred_curve), curve, tolerance = 1e-5)),
    identical(dim(pred_curve), c(nrow(query), length(times))),
    identical(colnames(pred_curve), as.character(times)),
    identical(rownames(pred_curve), rownames(query)),
    all(pred_curve >= 0 & pred_curve <= 1),
    all(apply(pred_curve[, order(times), drop = FALSE], 1L, diff) <= 1e-6),
    identical(dim(predict(model, query[1, , drop = FALSE], times = 0)), c(1L, 1L))
  )
}

stale_fit <- unserialize(serialize(fit, NULL))
stale_error <- tryCatch(predict(stale_fit, query), error = conditionMessage)
stopifnot(grepl("previous R session", stale_error, fixed = TRUE))
cat("Published-wheel parity, offline prediction, and output shapes verified.\n")
