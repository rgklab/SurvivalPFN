test_that("the formula keeps its training encoding and missing values", {
  file <- withr::local_tempfile()
  file.create(file)
  local_mocked_bindings(
    fit_backend = function(x, time, event, checkpoint) {
      list(x = x, time = time, event = event, checkpoint = checkpoint)
    },
    predict_backend = function(estimator, x, times) x,
    .package = "survivalpfn"
  )
  train <- data.frame(
    time = c(0, 2, 3, 4), event = c(0, 1, 0, 1),
    age = c(35, 40, NA, 50), group = factor(c("a", "b", "a", "b"))
  )
  fit <- survivalpfn(survival::Surv(time, event) ~ ., data = train, model_path = file)
  expect_s3_class(fit, "survivalpfn_fit")
  expect_identical(colnames(fit$estimator$x), c("age", "groupb"))
  expect_true(is.nan(fit$estimator$x[3, "age"]))
  expect_equal(unname(fit$estimator$time), train$time)
  expect_equal(unname(fit$estimator$event), train$event)

  newdata <- data.frame(group = factor(c("b", "a"), levels = c("b", "a")), age = 1:2)
  encoded <- predict(fit, newdata, times = c(1, 2))
  expect_identical(unname(encoded), matrix(c(1, 2, 1, 0), nrow = 2))
  expect_error(predict(fit, data.frame(age = 30, group = "c")), "new level")
})

test_that("numeric predictions align columns and keep row and time shapes", {
  file <- withr::local_tempfile()
  file.create(file)
  local_mocked_bindings(
    fit_backend = function(x, time, event, checkpoint) x,
    predict_backend = function(estimator, x, times) {
      if (is.null(times)) {
        x[, 1]
      } else {
        outer(x[, 1], times, "+")
      }
    },
    .package = "survivalpfn"
  )
  x <- cbind(a = 1:3, b = 4:6)
  fit <- survivalpfn(x, c(1, 2, 3), c(TRUE, FALSE, TRUE), model_path = file)
  query <- data.frame(b = 99, a = 5, row.names = "case")
  expect_identical(predict(fit, query), c(case = 5))
  expect_identical(
    predict(fit, query, times = c(2, 0, 2)),
    matrix(c(7, 5, 7), nrow = 1, dimnames = list("case", c("2", "0", "2")))
  )
  expect_identical(dim(predict(fit, query, times = 0)), c(1L, 1L))
  expect_error(predict(fit, data.frame(a = 1, c = 2)), "same predictor columns")
  expect_error(predict(fit, query, times = Inf), "finite, nonnegative")
  expect_error(predict(fit, query, times = numeric()), "nonempty")
  expect_error(predict(fit, query[FALSE, , drop = FALSE]), "at least one row")
})

test_that("invalid inputs fail before backend initialization", {
  state <- reticulate::py_available()
  x <- matrix(1:6, ncol = 2)
  expect_error(survivalpfn(x, c(1, 2), c(0, 1, 1)), "one finite")
  expect_error(survivalpfn(x, c(1, -1, 2), c(0, 1, 1)), "nonnegative")
  expect_error(survivalpfn(x, 1:3, c(0, 1, 2)), "one 0 or 1")
  expect_error(survivalpfn(x, 1:3, c(0, NA, 1)), "one 0 or 1")
  expect_error(survivalpfn(x[1, , drop = FALSE], 1, 1), "two context rows")
  expect_error(survivalpfn(cbind(x, Inf), 1:3, 0:2), "infinite predictor")
  expect_error(survivalpfn(data.frame(x = letters[1:3]), 1:3, 0:2), "numeric")
  expect_error(survivalpfn(x, 1:3, c(1, 0, 1), typo = TRUE), "Unused arguments")
  expect_error(survivalpfn(x, 1:3, c(1, 0, 1), model_path = tempdir()), "readable local")

  d <- data.frame(start = 0, time = 1:3, event = c(0, 1, 1), z = 1:3)
  expect_error(
    survivalpfn(survival::Surv(start, time, event) ~ z, data = d),
    "right-censored"
  )
  expect_error(
    survivalpfn(survival::Surv(time, event) ~ z + offset(z), data = d),
    "cannot include an offset"
  )
  expect_error(survivalpfn(time ~ z, data = d), "right-censored")
  expect_identical(reticulate::py_available(), state)
})
