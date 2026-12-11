#ifndef ADLAPLACE_LOG_TOOLS_DOUBLE_HPP
#define ADLAPLACE_LOG_TOOLS_DOUBLE_HPP

// Numerically stable log helpers in double precision: double counterparts of
// the AD (CppAD::AD<double>) helpers in log_tools.hpp. Used inside the
// dirmult atomics (and any other double-precision kernel) where the work is
// done off-tape in plain double; keeping them here lets future double
// kernels share the same stable primitives without redefining them.

#include <cmath>
#include <cstddef>
#include <vector>

namespace adlaplace {

// log(1 + exp(z)), stable for large |z|: exp(z) would overflow for z > 700.
inline double softplus_double(double z) {
  if (z > 0.0) return z + std::log1p(std::exp(-z));
  return std::log1p(std::exp(z));
}

// log(exp(a) + exp(b)), stable for large negative inputs.
inline double logaddexp_double(double a, double b) {
  const double m = a > b ? a : b;
  return m + std::log(std::exp(a - m) + std::exp(b - m));
}

// log(sum(exp(eta))). eta must be non-empty.
inline double logsumexp_double(const double *eta, std::size_t n) {
  double m = eta[0];
  for (std::size_t k = 1; k < n; ++k) {
    if (eta[k] > m) m = eta[k];
  }
  double sumexp = 0.0;
  for (std::size_t k = 0; k < n; ++k) {
    sumexp += std::exp(eta[k] - m);
  }
  return std::log(sumexp) + m;
}

// log(exp(a) - exp(b)). Requires a > b; a == b gives -Inf and a < b gives NaN.
inline double logsubexp_double(double a, double b) {
  return a + std::log1p(-std::exp(b - a));
}

}  // namespace adlaplace

#endif
