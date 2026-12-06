test_that("a failed download never replaces a checkpoint and can be retried", {
  cache <- withr::local_tempdir()
  path <- file.path(cache, "checkpoint.pt")
  writeLines("old checkpoint", path)
  downloads <- 0L
  local_mocked_bindings(
    sha256_file = function(path) {
      if (identical(readLines(path), "verified checkpoint")) checkpoint_sha256 else ""
    },
    download_checkpoint = function(url, path) {
      expect_match(url, checkpoint_revision, fixed = TRUE)
      downloads <<- downloads + 1L
      writeLines(if (downloads == 1L) "partial download" else "verified checkpoint", path)
      0L
    },
    .package = "survivalpfn"
  )

  expect_error(cache_checkpoint(path), "failed verification")
  expect_identical(readLines(path), "old checkpoint")
  expect_identical(list.files(cache), "checkpoint.pt")
  expect_identical(cache_checkpoint(path), path)
  expect_identical(cache_checkpoint(path), path)
  expect_identical(readLines(path), "verified checkpoint")
  expect_identical(downloads, 2L)
})

test_that("setup failures release the lock and ready environments are reused", {
  cache <- withr::local_tempdir()
  provision_attempts <- 0L
  local_mocked_bindings(
    cache_dir = function() cache,
    backend_ready = function(path) file.exists(path),
    provision_backend = function(env, python) {
      provision_attempts <<- provision_attempts + 1L
      if (provision_attempts == 1L) stop("provisioning failed")
      dir.create(env)
    },
    .package = "survivalpfn"
  )

  expect_error(install_survivalpfn(download_model = NA), "must be TRUE or FALSE")
  expect_error(install_survivalpfn(download_model = FALSE), "provisioning failed")
  env <- install_survivalpfn(download_model = FALSE)
  expect_identical(env, backend_dir())
  expect_identical(install_survivalpfn(download_model = FALSE), env)
  expect_identical(provision_attempts, 2L)
  expect_false(file.exists(file.path(cache, checkpoint_name)))
})
