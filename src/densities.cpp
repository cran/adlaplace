#include "adlaplace/density_data.hpp"
#include "adlaplace/atomics.hpp"
#include "adlaplace/densities.hpp"
#include "adlaplace/dirmult_atomic.hpp"
#include "adlaplace/eta.hpp"
#include "adlaplace/log_tools.hpp"
#include "adlaplace/rviews.hpp"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace {

std::pair<std::size_t, std::size_t> obs_range(
  const Config& config,
  std::size_t ny,
  std::size_t Dgroup) {

  const bool have_shards = config.obs_groups.ncol() > 0;
  std::size_t startP = 0;
  std::size_t endP = 0;
  if (have_shards) {
    startP = static_cast<std::size_t>(config.obs_groups.p[Dgroup]);
    endP = static_cast<std::size_t>(config.obs_groups.p[Dgroup + 1]);
  } else if (Dgroup == 0) {
    endP = ny;
  }
  return {startP, endP};
}

CppAD::AD<double> log_theta_ad(
  const CppAD::vector<CppAD::AD<double>>& x,
  const density_data& model,
  const Config& config) {

  const std::size_t t_global = model.theta_index(0);
  const std::size_t t_row = model.theta_row(0);
  const CppAD::AD<double> thetaIn = x[t_global];
  return transform_theta_at(config, t_row) ? thetaIn : CppAD::log(thetaIn);
}

}  // namespace

CppAD::vector<CppAD::AD<double>> binomial_obs(
  const CppAD::vector<CppAD::AD<double>>& x,
  const density_data& model,
  const Config& config,
  const size_t Dgroup) {

  const size_t ny = model.y.size();
  const auto range = obs_range(config, ny, Dgroup);
  const bool have_shards = config.obs_groups.ncol() > 0;
  const bool have_weights = model.weights.size() == ny;

  CppAD::AD<double> result = 0.0;
  for (size_t DI = range.first; DI < range.second; ++DI) {
    const size_t Dobs = have_shards ? static_cast<size_t>(config.obs_groups.i[DI]) : DI;
    const CppAD::AD<double> eta = eta_at(x, model, Dobs);
    const CppAD::AD<double> ntrials = have_weights
      ? CppAD::AD<double>(model.weights[Dobs])
      : CppAD::AD<double>(1.0);
    result += CppAD::AD<double>(model.y[Dobs]) * eta - ntrials * adlaplace::softplus(eta);
  }

  CppAD::vector<CppAD::AD<double>> out(1);
  out[0] = result;
  return out;
}

CppAD::vector<CppAD::AD<double>> gaussian_obs(
  const CppAD::vector<CppAD::AD<double>>& x,
  const density_data& model,
  const Config& config,
  const size_t Dgroup) {

  const CppAD::AD<double> logSigma = log_theta_ad(x, model, config);
  const CppAD::AD<double> inv2var = CppAD::AD<double>(0.5) * CppAD::exp(-2 * logSigma);

  const size_t ny = model.y.size();
  const auto range = obs_range(config, ny, Dgroup);
  const bool have_shards = config.obs_groups.ncol() > 0;

  CppAD::AD<double> ss = 0.0;
  for (size_t DI = range.first; DI < range.second; ++DI) {
    const size_t Dobs = have_shards ? static_cast<size_t>(config.obs_groups.i[DI]) : DI;
    const CppAD::AD<double> eta = eta_at(x, model, Dobs);
    const CppAD::AD<double> resid = CppAD::AD<double>(model.y[Dobs]) - eta;
    ss += resid * resid;
  }

  CppAD::vector<CppAD::AD<double>> result(1);
  result[0] = -inv2var * ss;
  return result;
}

CppAD::vector<CppAD::AD<double>> gaussian_extra(
  const CppAD::vector<CppAD::AD<double>>& x,
  const density_data& model,
  const Config& config) {

  const CppAD::AD<double> logSigma = log_theta_ad(x, model, config);
  const double ny = static_cast<double>(model.y.size());

  CppAD::vector<CppAD::AD<double>> result(1);
  result[0] = -ny * logSigma - CppAD::AD<double>(ny * ONEHALFLOGTWOPI);
  return result;
}

CppAD::vector<CppAD::AD<double>> nbinom_obs(
  const CppAD::vector<CppAD::AD<double>>& x,
  const density_data& model,
  const Config& config,
  const size_t Dgroup) {

  CppAD::AD<double> logDens1 = 0.0;
  CppAD::AD<double> logDens2 = 0.0;

  const CppAD::AD<double> logTheta = log_theta_ad(x, model, config);
  const CppAD::AD<double> logNbSize = -2 * logTheta;
  const CppAD::AD<double> nbSize = CppAD::exp(logNbSize);

  const size_t ny = model.y.size();
  const auto range = obs_range(config, ny, Dgroup);
  const bool have_shards = config.obs_groups.ncol() > 0;

  for (size_t DI = range.first; DI < range.second; ++DI) {
    const size_t Dobs = have_shards ? static_cast<size_t>(config.obs_groups.i[DI]) : DI;
    const CppAD::AD<double> eta = eta_at(x, model, Dobs);
    const CppAD::AD<double> diff = eta - logNbSize;
    const CppAD::AD<double> logRplusMu = logNbSize + adlaplace::softplus(diff);

    logDens1 += model.y[Dobs] * eta;
    logDens2 += -logRplusMu * (model.y[Dobs] + nbSize);
  }

  CppAD::vector<CppAD::AD<double>> result(1);
  result[0] = logDens1 + logDens2;
  return result;
}

CppAD::vector<CppAD::AD<double>> nbinom_extra(
  const CppAD::vector<CppAD::AD<double>>& x,
  const density_data& model,
  const Config& config) {

  const CppAD::AD<double> logTheta = log_theta_ad(x, model, config);
  const CppAD::AD<double> logNbSize = -2 * logTheta;
  const CppAD::AD<double> nbSize = CppAD::exp(logNbSize);
  const CppAD::AD<double> lgammaNbSize = lgamma_ad(nbSize);
  const CppAD::AD<double> sizeLogSize = nbSize * logNbSize;

  const std::size_t ny = model.y.size();
  CppAD::AD<double> logDens1 = 0.0;
  for (std::size_t D = 0; D < ny; ++D) {
    logDens1 += lgamma_ad(model.y[D] + nbSize);
  }

  CppAD::AD<double> logDens2 = static_cast<double>(ny) * (sizeLogSize - lgammaNbSize);

  double constants = 0.0;
  for (std::size_t D = 0; D < ny; ++D) {
    constants += std::lgamma(model.y[D] + 1.0);
  }
  logDens2 -= constants;

  CppAD::vector<CppAD::AD<double>> result(1);
  result[0] = logDens1 + logDens2;
  return result;
}

namespace {

int gamma_group_index(const density_data& model, std::size_t Dobs) {
  if (model.weights.size() == 0) {
    return 0;
  }
  if (model.weights.size() != model.y.size()) {
    Rcpp::stop("gamma weights must be empty or length(y)");
  }
  const double w = model.weights[Dobs];
  if (!std::isfinite(w) || w < 0.0) {
    Rcpp::stop("gamma group index must be a non-negative finite value");
  }
  const int g = static_cast<int>(std::lround(w));
  const int n_theta = static_cast<int>(model.theta_global.size());
  if (g < 0 || g >= n_theta) {
    Rcpp::stop("gamma group %d out of range [0, %d)", g, n_theta);
  }
  return g;
}

CppAD::AD<double> gamma_shape_ad(
  const CppAD::vector<CppAD::AD<double>>& x,
  const density_data& model,
  const Config& config,
  int group) {

  const std::size_t t_global = model.theta_index(group);
  const std::size_t t_row = model.theta_row(group);
  const CppAD::AD<double> log_cv = transform_theta_at(config, t_row)
    ? x[t_global]
    : CppAD::log(x[t_global]);
  return CppAD::exp(CppAD::AD<double>(-2.0) * log_cv);
}

}  // namespace

CppAD::vector<CppAD::AD<double>> gamma_obs(
  const CppAD::vector<CppAD::AD<double>>& x,
  const density_data& model,
  const Config& config,
  const size_t Dgroup) {

  const size_t ny = model.y.size();
  for (size_t D = 0; D < ny; ++D) {
    if (!(model.y[D] > 0.0)) {
      Rcpp::stop("gamma observations must be strictly positive");
    }
  }

  const auto range = obs_range(config, ny, Dgroup);
  const bool have_shards = config.obs_groups.ncol() > 0;
  CppAD::AD<double> result = 0.0;

  for (size_t DI = range.first; DI < range.second; ++DI) {
    const size_t Dobs = have_shards ? static_cast<size_t>(config.obs_groups.i[DI]) : DI;
    const int group = gamma_group_index(model, Dobs);
    const CppAD::AD<double> shape = gamma_shape_ad(x, model, config, group);
    const CppAD::AD<double> eta = eta_at(x, model, Dobs);
    const double y = model.y[Dobs];
    result += -shape * eta - shape * CppAD::AD<double>(y) * CppAD::exp(-eta);
  }

  CppAD::vector<CppAD::AD<double>> out(1);
  out[0] = result;
  return out;
}

CppAD::vector<CppAD::AD<double>> gamma_extra(
  const CppAD::vector<CppAD::AD<double>>& x,
  const density_data& model,
  const Config& config) {

  const size_t ny = model.y.size();
  CppAD::AD<double> result = 0.0;
  for (size_t D = 0; D < ny; ++D) {
    if (!(model.y[D] > 0.0)) {
      Rcpp::stop("gamma observations must be strictly positive");
    }
    const int group = gamma_group_index(model, D);
    const CppAD::AD<double> shape = gamma_shape_ad(x, model, config, group);
    result += shape * CppAD::log(shape) - lgamma_ad(shape) +
      (shape - CppAD::AD<double>(1.0)) * CppAD::AD<double>(std::log(model.y[D]));
  }

  CppAD::vector<CppAD::AD<double>> out(1);
  out[0] = result;
  return out;
}

CppAD::vector<CppAD::AD<double>> poisson_obs(
  const CppAD::vector<CppAD::AD<double>>& x,
  const density_data& model,
  const Config& config,
  const size_t Dgroup) {

  const bool have_offset = !config.offset.empty();
  if (have_offset &&
      config.offset.size() != 1 &&
      config.offset.size() != model.y.size()) {
    Rcpp::stop(
      "config$offset must have length 1 or length(y) (%d), got %d",
      static_cast<int>(model.y.size()), static_cast<int>(config.offset.size()));
  }

  const size_t ny = model.y.size();
  const auto range = obs_range(config, ny, Dgroup);
  const bool have_shards = config.obs_groups.ncol() > 0;

  CppAD::AD<double> linear = 0.0;
  CppAD::AD<double> expsum = 0.0;
  double constants = 0.0;

  for (size_t DI = range.first; DI < range.second; ++DI) {
    const size_t Dobs = have_shards ? static_cast<size_t>(config.obs_groups.i[DI]) : DI;
    const CppAD::AD<double> eta = eta_at(x, model, Dobs);

    const double off = have_offset
      ? (config.offset.size() == 1 ? config.offset[0] : config.offset[Dobs])
      : 0.0;
    const double y = model.y[Dobs];

    linear += y * eta;
    expsum += CppAD::exp(eta + off);
    constants += y * off - std::lgamma(y + 1.0);
  }

  CppAD::vector<CppAD::AD<double>> result(1);
  result[0] = linear - expsum + CppAD::AD<double>(constants);
  return result;
}

namespace {

CppAD::vector<CppAD::AD<double>> compute_eta_for_stratum(
  const size_t Dstrata,
  const density_data& model,
  const CppAD::vector<CppAD::AD<double>>& x) {

  const size_t n_strata = static_cast<size_t>(model.elgm_matrix.ncol());
  if (Dstrata >= n_strata) {
    Rcpp::stop(
      "dirichlet_multinomial stratum index %d out of range [0, %d)",
      static_cast<int>(Dstrata),
      static_cast<int>(n_strata)
    );
  }
  if (Dstrata + 1 >= static_cast<size_t>(model.elgm_matrix.p.size())) {
    Rcpp::stop(
      "elgm_matrix column pointer missing for stratum %d",
      static_cast<int>(Dstrata)
    );
  }

  const size_t startHere = model.elgm_matrix.p[Dstrata];
  const size_t endHere = model.elgm_matrix.p[Dstrata + 1];
  const size_t NinStrata = endHere - startHere;

  CppAD::vector<CppAD::AD<double>> etaHere(NinStrata);
  for (size_t j = 0, k = startHere; j < NinStrata; ++j, ++k) {
    const size_t Deta = static_cast<size_t>(model.elgm_matrix.i[k]);
    etaHere[j] = eta_at(x, model, Deta);
  }
  return etaHere;
}

struct TauScale {
  CppAD::AD<double> log_tau_sq;
};

CppAD::AD<double> accumulate_contrib_for_stratum(
  const size_t Dstrata,
  const density_data& model,
  const CppAD::vector<CppAD::AD<double>>& etaHere,
  const CppAD::AD<double>& logTauSq) {

  const size_t startHere = model.elgm_matrix.p[Dstrata];
  const size_t endHere = model.elgm_matrix.p[Dstrata + 1];
  const size_t NinStrata = endHere - startHere;

  // Build the per-stratum payload (counts in elgm_matrix column order) and
  // register it with the obs atomic. The atomic evaluates the rising-
  // factorial sum in double; only eta and log(tau^2) remain on the tape.
  adlaplace::dirmult::ObsPayload pay;
  pay.y.resize(NinStrata);
  for (size_t j = 0, k = startHere; j < NinStrata; ++j, ++k) {
    const size_t idx = static_cast<size_t>(model.elgm_matrix.i[k]);
    pay.y[j] = static_cast<int>(model.y[idx]);
  }
  const std::size_t call_id = adlaplace::dirmult::register_dirmult_obs(std::move(pay));

  CppAD::vector<CppAD::AD<double>> ax(NinStrata + 1);
  for (size_t j = 0; j < NinStrata; ++j) ax[j] = etaHere[j];
  ax[NinStrata] = logTauSq;
  CppAD::vector<CppAD::AD<double>> ay(1);
  adlaplace::dirmult::call_dirmult_obs(call_id, ax, ay);
  return ay[0];
}

TauScale tau_scale_from_x(
  const CppAD::vector<CppAD::AD<double>>& x,
  const density_data& model,
  const Config& config) {

  const std::size_t t_global = model.theta_index(0);
  const std::size_t t_row = model.theta_row(0);
  const CppAD::AD<double> tau_in = x[t_global];
  if (transform_theta_at(config, t_row)) {
    // tau_in = log(tau); log(tau^2) = 2 log(tau).
    return TauScale{2.0 * tau_in};
  }
  // Untransformed: tau_in = tau. At tau = 0 the density reduces to the
  // multinomial limit (independent of tau), so log(tau^2) is a constant
  // rather than log(0) on the tape; this keeps grad_tau = 0 finite.
  const double tau_val = CppAD::Value(tau_in);
  if (tau_val == 0.0) {
    return TauScale{CppAD::AD<double>(-700.0)};
  }
  return TauScale{2.0 * CppAD::log(tau_in)};
}

}  // namespace

CppAD::vector<CppAD::AD<double>> dirichlet_multinomial(
  const CppAD::vector<CppAD::AD<double>>& x,
  const density_data& model,
  const Config& config,
  const size_t Dgroup) {

  CppAD::AD<double> result1 = 0.0;
  CppAD::vector<CppAD::AD<double>> result(1);

  const bool have_shards = config.obs_groups.ncol() > 0;
  const size_t startP = have_shards ? config.obs_groups.p[Dgroup] : Dgroup;
  const size_t endP = have_shards ? config.obs_groups.p[Dgroup + 1] : Dgroup + 1;

  const TauScale tau_scale = tau_scale_from_x(x, model, config);

  for (size_t DstrataI = startP; DstrataI < endP; ++DstrataI) {
    const size_t Dstrata = have_shards ? config.obs_groups.i[DstrataI] : DstrataI;
    const auto etaHere = compute_eta_for_stratum(Dstrata, model, x);
    const auto contrib = accumulate_contrib_for_stratum(
      Dstrata, model, etaHere, tau_scale.log_tau_sq);
    result1 += contrib;
  }

  result[0] = result1;
  return result;
}

CppAD::vector<CppAD::AD<double>> dirichlet_multinomial_extra(
  const CppAD::vector<CppAD::AD<double>>& x,
  const density_data& model,
  const Config& config) {

  const TauScale tau_scale = tau_scale_from_x(x, model, config);
  const size_t Nstrata = static_cast<size_t>(model.elgm_matrix.ncol());

  // Build the extra payload: stratum totals and the data-only constant
  // log(N!) - sum log(y!) precomputed in double.
  adlaplace::dirmult::ExtraPayload pay;
  pay.N.resize(Nstrata);
  double log_const = 0.0;
  for (size_t Dstrata = 0; Dstrata < Nstrata; ++Dstrata) {
    int sumYhere = 0;
    const size_t endHere = model.elgm_matrix.p[Dstrata + 1];
    for (size_t DobsI = model.elgm_matrix.p[Dstrata]; DobsI < endHere; ++DobsI) {
      const size_t Dobs = static_cast<size_t>(model.elgm_matrix.i[DobsI]);
      const double yk = model.y[Dobs];
      sumYhere += static_cast<int>(yk);
      log_const -= std::lgamma(1.0 + yk);
    }
    pay.N[Dstrata] = sumYhere;
    log_const += std::lgamma(1.0 + static_cast<double>(sumYhere));
  }
  pay.log_const = log_const;
  const std::size_t call_id = adlaplace::dirmult::register_dirmult_extra(std::move(pay));

  CppAD::vector<CppAD::AD<double>> ax(1);
  ax[0] = tau_scale.log_tau_sq;
  CppAD::vector<CppAD::AD<double>> ay(1);
  adlaplace::dirmult::call_dirmult_extra(call_id, ax, ay);

  CppAD::vector<CppAD::AD<double>> out(1);
  out[0] = ay[0];
  return out;
}

CppAD::vector<CppAD::AD<double>> exp_prior(
  const CppAD::vector<CppAD::AD<double>>& x,
  const density_data& model,
  const Config& config) {

  if (model.y.size() < 1) {
    Rcpp::stop("exp_prior requires y[0] = rate");
  }
  const double rate = model.y[0];
  if (!(rate > 0.0)) {
    Rcpp::stop("exp_prior rate must be positive");
  }

  const CppAD::AD<double> logSd = log_theta_ad(x, model, config);
  const CppAD::AD<double> sd = CppAD::exp(logSd);
  // Exp(rate) on SD plus Jacobian from u = log(sd): log λ - λ e^u + u
  CppAD::vector<CppAD::AD<double>> out(1);
  out[0] = CppAD::AD<double>(std::log(rate)) - CppAD::AD<double>(rate) * sd + logSd;

  if (config.verbose) {
    Rcpp::Rcout << "exp_prior rate " << rate << " logSd " << logSd
                << " contrib " << out[0] << "\n";
  }
  return out;
}
