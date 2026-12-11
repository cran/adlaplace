# Tests for the Dirichlet-multinomial sum atomics (atomic_dirmult_obs and
# atomic_dirmult_extra). Value/gradient/Hessian vs central finite differences,
# tau regimes including tau = 0, and a tape-size-vs-counts regression.

library(adlaplace)
library(Matrix)

# Build a small case-crossover pack from a data frame with counts, a hum
# covariate, and a stratification. Returns list(model, config, x, ptr).
# by_names: character vector of stratification column names.
dm_pack <- function(counts, hum, by_df, by_names, tau = 0.1, transform_theta = TRUE,
                     num_shards = 1L, compact_tape = TRUE) {
  data <- data.frame(
    count = counts,
    hum = hum,
    by_df,
    year = 2002L
  )
  formula <- dirichlet_multinom(
    count, by = by_names, init = tau
  ) ~ hum + iid(date)
  md <- model_data(formula = formula, data = data, verbose = FALSE)
  obs <- md$observations$count
  og <- obs_groups(
    md$term_data$A,
    elgm_matrix = md$term_data$elgm_matrix,
    num_shards = num_shards
  )
  cfg <- list(
    beta = rep(0.1, nrow(obs@beta_map)),
    gamma = rnorm(nrow(obs@gamma_map), sd = 0.05),
    theta = if (transform_theta) rep(log(tau), nrow(obs@theta_map))
            else rep(tau, nrow(obs@theta_map)),
    transform_theta = transform_theta,
    obs_groups = og,
    compact_tape = compact_tape,
    verbose = FALSE
  )
  x <- c(cfg$beta, cfg$gamma, cfg$theta)
  ptr <- ad_pack_ptr(obs, cfg)
  list(model = obs, config = cfg, x = x, ptr = ptr, md = md)
}

# Central finite-difference Hessian of the joint log density.
fd_hessian <- function(ptr, x, eps = 1e-5) {
  f <- function(xx) adlaplace::joint_log_dens(ptr, xx, negative = FALSE)
  n <- length(x)
  H <- matrix(0, n, n)
  for (i in seq_len(n)) {
    for (j in seq_len(n)) {
      xpp <- x; xpm <- x; xmp <- x; xmm <- x
      xpp[i] <- xpp[i] + eps; xpp[j] <- xpp[j] + eps
      xpm[i] <- xpm[i] + eps; xpm[j] <- xpm[j] - eps
      xmp[i] <- xmp[i] - eps; xmp[j] <- xmp[j] + eps
      xmm[i] <- xmm[i] - eps; xmm[j] <- xmm[j] - eps
      H[i, j] <- (f(xpp) - f(xpm) - f(xmp) + f(xmm)) / (4 * eps * eps)
    }
  }
  H
}

fd_grad <- function(ptr, x, eps = 1e-6) {
  f <- function(xx) adlaplace::joint_log_dens(ptr, xx, negative = FALSE)
  n <- length(x)
  g <- numeric(n)
  for (i in seq_len(n)) {
    xp <- x; xp[i] <- xp[i] + eps
    xm <- x; xm[i] <- xm[i] - eps
    g[i] <- (f(xp) - f(xm)) / (2 * eps)
  }
  g
}

test_that("dirmult atomics: value/grad/Hessian match finite differences", {
  set.seed(42)
  n_strata <- 6L
  n_per <- 4L
  n <- n_strata * n_per
  counts <- rpois(n, lambda = 3)
  hum <- rnorm(n)
  by_df <- data.frame(
    region = rep(1:2, length.out = n),
    date = rep(seq_len(n_strata), each = n_per)
  )
  pk <- dm_pack(counts, hum, by_df, c("region", "date"), tau = 0.2, num_shards = 1L)
  expect_true(is.finite(adlaplace::joint_log_dens(pk$ptr, pk$x, negative = FALSE)))
  g <- as.numeric(adlaplace::grad(pk$ptr, pk$x, negative = FALSE))
  expect_equal(g, fd_grad(pk$ptr, pk$x), tolerance = 1e-5)
  H <- as.matrix(adlaplace::hessian(pk$ptr, pk$x, inner = FALSE, negative = FALSE))
  expect_equal(H, fd_hessian(pk$ptr, pk$x), tolerance = 5e-3)
})

test_that("dirmult atomics: tau regimes including tiny tau and tau=0", {
  set.seed(7)
  n_strata <- 5L
  n_per <- 3L
  n <- n_strata * n_per
  counts <- rpois(n, lambda = 2)
  hum <- rnorm(n)
  by_df <- data.frame(
    region = rep(1:2, length.out = n),
    date = rep(seq_len(n_strata), each = n_per)
  )
  for (tau in c(1e-12, 1e-6, 0.05, 0.5)) {
    pk <- dm_pack(counts, hum, by_df, c("region", "date"), tau = tau, num_shards = 1L)
    expect_true(is.finite(adlaplace::joint_log_dens(pk$ptr, pk$x, negative = FALSE)))
    g <- as.numeric(adlaplace::grad(pk$ptr, pk$x, negative = FALSE))
    expect_true(all(is.finite(g)))
    expect_equal(g, fd_grad(pk$ptr, pk$x), tolerance = 1e-4)
    H <- as.matrix(adlaplace::hessian(pk$ptr, pk$x, inner = FALSE, negative = FALSE))
    expect_true(all(is.finite(H)))
  }
  # tau = 0 in the untransformed parameterization: multinomial limit.
  pk0 <- dm_pack(counts, hum, by_df, c("region", "date"), tau = 0.0, transform_theta = FALSE)
  expect_true(is.finite(adlaplace::joint_log_dens(pk0$ptr, pk0$x, negative = FALSE)))
  g0 <- as.numeric(adlaplace::grad(pk0$ptr, pk0$x, negative = FALSE))
  expect_true(all(is.finite(g0)))
})

test_that("dirmult atomics: count-1-only stratum has no tau dependence in extra", {
  set.seed(11)
  # One stratum with a single count of 1 (N_s = 1 -> no log1p(j*tau) terms),
  # one stratum with larger counts.
  counts <- c(1, 0, 0, 0, 3, 1, 2, 4)
  hum <- rnorm(length(counts))
  by_df <- data.frame(
    region = rep(1:2, length.out = length(counts)),
    date = c(rep(1L, 4), rep(2L, 4))
  )
  pk <- dm_pack(counts, hum, by_df, c("region", "date"), tau = 0.1, num_shards = 1L)
  expect_true(is.finite(adlaplace::joint_log_dens(pk$ptr, pk$x, negative = FALSE)))
  g <- as.numeric(adlaplace::grad(pk$ptr, pk$x, negative = FALSE))
  expect_equal(g, fd_grad(pk$ptr, pk$x), tolerance = 1e-5)
})

test_that("dirmult atomics: tape size is O(categories), not O(total counts)", {
  set.seed(3)
  n_strata <- 6L
  n_per <- 4L
  n <- n_strata * n_per
  by_df <- data.frame(
    region = rep(1:2, length.out = n),
    date = rep(seq_len(n_strata), each = n_per)
  )
  hum <- rnorm(n)
  # Small counts: total ~ n_strata * 2.
  counts_small <- rpois(n, lambda = 1)
  # Large counts: total ~ n_strata * 40 (20x larger), same K and strata.
  counts_large <- rpois(n, lambda = 40)
  pk_small <- dm_pack(counts_small, hum, by_df, c("region", "date"), tau = 0.1, num_shards = 1L)
  pk_large <- dm_pack(counts_large, hum, by_df, c("region", "date"), tau = 0.1, num_shards = 1L)
  sz_small <- adlaplace:::get_tape_sizes(pk_small$ptr, 0L)
  sz_large <- adlaplace:::get_tape_sizes(pk_large$ptr, 0L)
  # The atomic fuses the rising-factorial loop, so tape size should not
  # scale with total counts. Allow a small constant slack for the extra
  # atomic call nodes per stratum.
  expect_lt(abs(sz_large$size_op - sz_small$size_op), 50L)
  expect_lt(sz_large$size_op, 200L)
})

test_that("dirmult atomics: multi-shard compact tape matches full domain", {
  set.seed(13)
  n_strata <- 12L
  n_per <- 5L
  n <- n_strata * n_per
  counts <- rpois(n, lambda = 4)
  hum <- rnorm(n)
  by_df <- data.frame(
    region = rep(1:3, length.out = n),
    date = rep(seq_len(n_strata), each = n_per)
  )
  md <- model_data(
    formula = dirichlet_multinom(count, by = c("region", "date"), init = 0.1) ~
      hum + iid(date),
    data = data.frame(count = counts, hum = hum, by_df, year = 2002L),
    verbose = FALSE
  )
  og <- obs_groups(
    md$term_data$A,
    elgm_matrix = md$term_data$elgm_matrix,
    num_shards = 4L
  )
  build <- function(compact) {
    obs <- md$observations$count
    cfg <- list(
      beta = rep(0.1, nrow(obs@beta_map)),
      gamma = rnorm(nrow(obs@gamma_map), sd = 0.05),
      theta = rep(log(0.1), nrow(obs@theta_map)),
      transform_theta = TRUE,
      obs_groups = og,
      compact_tape = compact,
      verbose = FALSE
    )
    list(ptr = ad_pack_ptr(obs, cfg), cfg = cfg)
  }
  pc <- build(TRUE)
  pf <- build(FALSE)
  x <- c(pc$cfg$beta, pc$cfg$gamma, pc$cfg$theta)
  expect_equal(
    adlaplace::joint_log_dens(pc$ptr, x, negative = FALSE),
    adlaplace::joint_log_dens(pf$ptr, x, negative = FALSE),
    tolerance = 1e-8
  )
  expect_equal(
    as.numeric(adlaplace::grad(pc$ptr, x, negative = FALSE)),
    as.numeric(adlaplace::grad(pf$ptr, x, negative = FALSE)),
    tolerance = 1e-6
  )
})
