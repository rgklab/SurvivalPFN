#' Fit SurvivalPFN
#'
#' Use right-censored context data to make predictions with a pretrained
#' SurvivalPFN model. Fitting prepares the supplied context without updating
#' the checkpoint weights.
#'
#' @param x A numeric matrix or data frame of predictors, or a two-sided
#'   formula with a right-censored [survival::Surv()] response.
#' @param time Numeric vector of finite, nonnegative event or censoring times.
#' @param event Vector with `0` for censoring and `1` for an observed event.
#'   Logical indicators are also accepted.
#' @param data A data frame with the variables used in the formula.
#' @param model_path Path to a local checkpoint. By default, use the published
#'   checkpoint acquired by [install_survivalpfn()].
#' @param ... Reserved for future use.
#'
#' @return A fitted object of class `survivalpfn_fit` for use with
#'   [predict()]. Fit objects are valid within the current R session.
#'
#' @details
#' At least two context rows and one predictor column are required. Numeric
#' predictors may contain missing values, which are passed to the model as
#' `NaN`. Formulas use R's model-matrix contrasts for categorical predictors.
#' The package keeps the training encoding for prediction. The model receives
#' inputs as single-precision numbers.
#'
#' @examples
#' \dontrun{
#' install_survivalpfn()
#'
#' train <- data.frame(
#'   time = c(1, 2, 3, 5), event = c(1, 0, 1, 0),
#'   age = c(40, 50, 55, 60)
#' )
#' fit <- survivalpfn(survival::Surv(time, event) ~ age, data = train)
#' predict(fit, data.frame(age = c(45, 58)), times = c(1, 3))
#' }
#' @seealso [install_survivalpfn()], [predict.survivalpfn_fit()]
#' @export
survivalpfn <- function(x, ...) {
  UseMethod("survivalpfn")
}

#' @rdname survivalpfn
#' @export
survivalpfn.default <- function(x, time, event, model_path = NULL, ...) {
  check_unused_arguments(...)
  x <- numeric_predictors(x, "x")
  fit_context(x, time, event, model_path)
}

#' @rdname survivalpfn
#' @export
survivalpfn.formula <- function(x, data, model_path = NULL, ...) {
  check_unused_arguments(...)
  if (!is.data.frame(data)) {
    stop("`data` must be a data frame.", call. = FALSE)
  }

  frame <- stats::model.frame(x, data = data, na.action = stats::na.pass)
  terms <- stats::terms(frame)
  response <- stats::model.response(frame)
  if (!survival::is.Surv(response) || !identical(attr(response, "type"), "right")) {
    stop("The formula must have a right-censored `Surv(time, event)` response.",
         call. = FALSE)
  }
  if (length(attr(terms, "offset"))) {
    stop("The formula cannot include an offset.", call. = FALSE)
  }

  encoded <- stats::model.matrix(terms, frame)
  predictors <- frame[-attr(terms, "response")]
  factor_levels <- lapply(predictors, function(column) {
    if (is.factor(column)) {
      levels(column)
    } else if (is.character(column)) {
      levels(factor(column))
    }
  })
  design <- list(
    terms = stats::delete.response(terms),
    levels = Filter(Negate(is.null), factor_levels),
    contrasts = attr(encoded, "contrasts")
  )

  x <- numeric_predictors(without_intercept(encoded), "The formula's predictors")
  fit_context(x, response[, "time"], response[, "status"], model_path, design)
}

fit_context <- function(x, time, event, model_path, design = NULL) {
  n <- nrow(x)
  if (n < 2L) {
    stop("At least two context rows are required.", call. = FALSE)
  }
  if (!is_time_vector(time) || length(time) != n) {
    stop("`time` must contain one finite, nonnegative time per context row.",
         call. = FALSE)
  }
  if (!is.null(dim(event)) || length(event) != n ||
      !(is_real(event) || is.logical(event)) ||
      !all(event %in% c(0, 1))) {
    stop("`event` must contain one 0 or 1 per context row.", call. = FALSE)
  }

  checkpoint <- resolve_checkpoint(model_path)
  estimator <- fit_backend(x, time, event, checkpoint)
  structure(
    list(
      estimator = estimator,
      n_context = n,
      n_features = ncol(x),
      columns = colnames(x),
      design = design
    ),
    class = "survivalpfn_fit"
  )
}

#' Predict event times or survival probabilities
#'
#' @param object A fitted [survivalpfn()] model from the current R session.
#' @param newdata For a formula fit, a data frame containing the original
#'   predictor variables. For a numeric fit, a matrix or numeric data frame
#'   with the training columns. Match the training column names when present
#'   and use the training column order for an unnamed fit.
#' @param times Optional numeric vector of finite, nonnegative times at which
#'   to evaluate the survival function.
#' @param ... Reserved for future use.
#'
#' @return With `times = NULL`, a numeric vector of predicted median event
#'   times in the units of the fitted outcome. A median can be `Inf` if the
#'   model's finite time grid does not reach a survival probability of 0.5.
#'   Otherwise, a numeric matrix with one row per observation and columns for
#'   `times` in their supplied order. The entries are predicted probabilities
#'   of surviving past those times.
#' @importFrom stats predict
#' @export
predict.survivalpfn_fit <- function(object, newdata, times = NULL, ...) {
  check_unused_arguments(...)
  if (!is.null(times) && !is_time_vector(times)) {
    stop("`times` must be a nonempty vector of finite, nonnegative times.",
         call. = FALSE)
  }

  x <- prediction_matrix(object, newdata)
  result <- predict_backend(object$estimator, x, times)
  if (is.null(times)) {
    return(stats::setNames(as.numeric(result), rownames(x)))
  }

  dimnames(result) <- list(rownames(x), as.character(times))
  result
}

#' @export
print.survivalpfn_fit <- function(x, ...) {
  cat("SurvivalPFN fit\n", x$n_context, " context rows, ", x$n_features,
      " predictor columns\n", sep = "")
  invisible(x)
}

prediction_matrix <- function(object, newdata) {
  if ((is.matrix(newdata) || is.data.frame(newdata)) && !nrow(newdata)) {
    stop("`newdata` must contain at least one row.", call. = FALSE)
  }
  design <- object$design
  if (!is.null(design)) {
    if (!is.data.frame(newdata)) {
      stop("`newdata` must be a data frame for a formula fit.", call. = FALSE)
    }
    frame <- stats::model.frame(
      design$terms, data = newdata, na.action = stats::na.pass, xlev = design$levels
    )
    encoded <- stats::model.matrix(design$terms, frame, contrasts.arg = design$contrasts)
    newdata <- without_intercept(encoded)
  }

  x <- numeric_predictors(newdata, "newdata")
  if (ncol(x) != object$n_features ||
      (!is.null(object$columns) && !setequal(colnames(x), object$columns))) {
    stop("`newdata` must contain the same predictor columns used for fitting.",
         call. = FALSE)
  }
  if (!is.null(object$columns)) {
    x <- x[, object$columns, drop = FALSE]
  }
  x
}

numeric_predictors <- function(x, arg) {
  if (is.data.frame(x) && all(vapply(x, function(column) {
    is_real(column) && is.null(dim(column))
  }, logical(1)))) {
    x <- as.matrix(x)
  }
  if (!is.matrix(x) || !is_real(x) || ncol(x) == 0L) {
    stop(arg, " must provide a numeric matrix or data frame with predictor columns.",
         call. = FALSE)
  }
  if (any(is.infinite(x))) {
    stop(arg, " cannot contain infinite predictor values.", call. = FALSE)
  }
  columns <- colnames(x)
  if (!is.null(columns) && (anyNA(columns) || any(!nzchar(columns)) ||
                           anyDuplicated(columns))) {
    stop(arg, " must have unique, nonempty column names when named.", call. = FALSE)
  }
  storage.mode(x) <- "double"
  # R's NA payload signals during NumPy's conversion to float32.
  x[is.na(x)] <- NaN
  x
}

without_intercept <- function(x) {
  x[, attr(x, "assign") != 0L, drop = FALSE]
}

is_real <- function(x) {
  is.numeric(x) && !is.complex(x)
}

is_time_vector <- function(x) {
  is_real(x) && is.null(dim(x)) && length(x) > 0L &&
    all(is.finite(x)) && all(x >= 0)
}

check_unused_arguments <- function(...) {
  if (...length()) {
    stop("Unused arguments in `...`.", call. = FALSE)
  }
}
