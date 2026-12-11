#include "adlaplace/chol_update.hpp"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include <Rcpp.h>
#include <Rinternals.h>
#include "adlaplace/backend.hpp"
#include "adlaplace/rviews.hpp"

namespace {

// Upper-triangle CSC (Eigen column-major): entry (row, col) in column max(row, col).
double sym_entry(
	size_t row,
	size_t col,
	const Eigen::SparseMatrix<double>& A)
{
	const size_t c = std::max(row, col);
	const size_t r = std::min(row, col);
	for (Eigen::SparseMatrix<double>::InnerIterator it(A, static_cast<int>(c)); it; ++it) {
		if (static_cast<size_t>(it.row()) == r) {
			return it.value();
		}
	}
	return 0.0;
}

} // namespace

// Numeric LDL of P H P' in permuted ordering; H is original (upper CSC), perm 0-based.
// Fills unit-lower L (off-diagonal in x_out, pattern p_out/i_out) and diagonal D.
// Returns log(det) = sum(log(D)); NA_REAL if factorization D is invalid.
double chol_update(
	const Eigen::SparseMatrix<double>& H,
	const std::vector<int>& perm,
	const std::vector<int>& p_out,
	const std::vector<int>& i_out,
	std::vector<double>& x_out,
	std::vector<double>& d_out)
{
	if (H.rows() != H.cols()) {
		Rcpp::stop("chol_update: H must be square");
	}
	const size_t n = static_cast<size_t>(H.rows());
	std::vector<int> H_p(n + 1, 0);
	std::vector<int> H_i;
	std::vector<double> H_x;
	H_i.reserve(static_cast<std::size_t>(H.nonZeros()));
	H_x.reserve(static_cast<std::size_t>(H.nonZeros()));

	for (size_t c = 0; c < n; ++c) {
		H_p[c] = static_cast<int>(H_i.size());
		for (size_t r = 0; r <= c; ++r) {
			const double v = sym_entry(r, c, H);
			if (v != 0.0) {
				H_i.push_back(static_cast<int>(r));
				H_x.push_back(v);
			}
		}
	}
	H_p[n] = static_cast<int>(H_i.size());

	return adlaplace::chol::chol_update_csc(
		H_p, H_i, H_x, perm, p_out, i_out, x_out, d_out
	);
}

void linv_update(
	const std::vector<int>& L_p,
	const std::vector<int>& L_i,
	const std::vector<double>& L_x,
	const std::vector<int>& Linv_p,
	const std::vector<int>& Linv_i,
	std::vector<double>& Linv_x)
{
	if (L_p.size() < 1) {
		Rcpp::stop("linv_update: L_p is empty");
	}
	const std::size_t n = L_p.size() - 1;
	if (Linv_p.size() != n + 1) {
		Rcpp::stop("linv_update: Linv_p length must be nrow + 1");
	}
	if (L_x.size() != L_i.size()) {
		Rcpp::stop("linv_update: L_i and L_x length must match");
	}
	Linv_x.assign(Linv_i.size(), 0.0);

	// Pattern-restricted sparse forward substitution for L x = e_j.
	// Scatter only into rows present in Linv(:,j) so values match the old
	// dense-k / linear-scan fill (and Matrix::solve on the symbolic pattern).
	std::vector<double> x(n, 0.0);
	std::vector<unsigned> stamp(n, 0);
	unsigned epoch = 0;

	for (std::size_t j = 0; j < n; ++j) {
		++epoch;
		if (epoch == 0) {
			std::fill(stamp.begin(), stamp.end(), 0);
			epoch = 1;
		}

		x[j] = 1.0;
		int prev = -1;
		const std::size_t col_begin = static_cast<std::size_t>(Linv_p[j]);
		const std::size_t col_end = static_cast<std::size_t>(Linv_p[j + 1]);
		for (std::size_t pos = col_begin; pos < col_end; ++pos) {
			const int i = Linv_i[pos];
			if (i <= prev) {
				Rcpp::stop("linv_update: Linv column not strictly increasing");
			}
			stamp[static_cast<std::size_t>(i)] = epoch;
			prev = i;
		}

		for (std::size_t pos = col_begin; pos < col_end; ++pos) {
			const std::size_t k = static_cast<std::size_t>(Linv_i[pos]);
			if (k < j) {
				continue;
			}
			const double xk = x[k];
			if (xk == 0.0) {
				continue;
			}
			for (std::size_t lpos = static_cast<std::size_t>(L_p[k]);
			     lpos < static_cast<std::size_t>(L_p[k + 1]);
			     ++lpos) {
				const std::size_t i = static_cast<std::size_t>(L_i[lpos]);
				if (i <= k) {
					continue;
				}
				if (stamp[i] == epoch) {
					x[i] -= L_x[lpos] * xk;
				}
			}
		}

		bool cleared_j = false;
		for (std::size_t pos = col_begin; pos < col_end; ++pos) {
			const std::size_t row = static_cast<std::size_t>(Linv_i[pos]);
			Linv_x[pos] = x[row];
			x[row] = 0.0;
			if (row == j) {
				cleared_j = true;
			}
		}
		if (!cleared_j) {
			x[j] = 0.0;
		}
	}
}

double csc_entry_sorted(
	const std::size_t row,
	const std::size_t col,
	const std::vector<int>& p,
	const std::vector<int>& i,
	const std::vector<double>& x)
{
	// Matrix CSC columns are strictly increasing; linv_update also stops if not.
	const auto begin = i.begin() + p[col];
	const auto end = i.begin() + p[col + 1];
	const auto it = std::lower_bound(begin, end, static_cast<int>(row));
	if (it != end && static_cast<std::size_t>(*it) == row) {
		return x[static_cast<std::size_t>(it - i.begin())];
	}
	return 0.0;
}

void half_h_inv_update(
	const std::vector<int>& Linv_p,
	const std::vector<int>& Linv_i,
	const std::vector<double>& Linv_x,
	const std::vector<double>& d,
	const std::vector<int>& perm_inv,
	const std::vector<int>& half_H_inv_p,
	const std::vector<int>& half_H_inv_i,
	std::vector<double>& half_H_inv_x)
{
	if (Linv_p.size() < 1) {
		Rcpp::stop("half_h_inv_update: Linv_p is empty");
	}
	const std::size_t n = Linv_p.size() - 1;
	if (Linv_x.size() != Linv_i.size()) {
		Rcpp::stop("half_h_inv_update: Linv_i and Linv_x length must match");
	}
	if (d.size() != n) {
		Rcpp::stop("half_h_inv_update: d length must equal nrow");
	}
	if (perm_inv.size() != n) {
		Rcpp::stop("half_h_inv_update: perm_inv length must equal nrow");
	}
	if (half_H_inv_p.size() != n + 1) {
		Rcpp::stop("half_h_inv_update: half_H_inv_p length must be nrow + 1");
	}
	if (half_H_inv_x.size() != half_H_inv_i.size()) {
		half_H_inv_x.assign(half_H_inv_i.size(), 0.0);
	} else {
		std::fill(half_H_inv_x.begin(), half_H_inv_x.end(), 0.0);
	}

	for (std::size_t col = 0; col < n; ++col) {
		const double scale = 1.0 / std::sqrt(d[col]);
		for (std::size_t pos = static_cast<std::size_t>(half_H_inv_p[col]);
		     pos < static_cast<std::size_t>(half_H_inv_p[col + 1]);
		     ++pos) {
			const std::size_t row = static_cast<std::size_t>(half_H_inv_i[pos]);
			const std::size_t perm_row = static_cast<std::size_t>(perm_inv[row]);
			half_H_inv_x[pos] =
				csc_entry_sorted(col, perm_row, Linv_p, Linv_i, Linv_x) * scale;
		}
	}
}

void h_inv_update(
	const std::vector<int>& half_H_inv_p,
	const std::vector<int>& half_H_inv_i,
	const std::vector<double>& half_H_inv_x,
	const std::vector<int>& H_inv_p,
	const std::vector<int>& H_inv_i,
	std::vector<double>& H_inv_x)
{
	if (half_H_inv_p.size() < 1) {
		Rcpp::stop("h_inv_update: half_H_inv_p is empty");
	}
	const std::size_t n = half_H_inv_p.size() - 1;
	if (half_H_inv_x.size() != half_H_inv_i.size()) {
		Rcpp::stop("h_inv_update: half_H_inv_i and half_H_inv_x length must match");
	}
	if (H_inv_p.size() != n + 1) {
		Rcpp::stop("h_inv_update: H_inv_p length must be nrow + 1");
	}
	if (H_inv_x.size() != H_inv_i.size()) {
		H_inv_x.assign(H_inv_i.size(), 0.0);
	} else {
		std::fill(H_inv_x.begin(), H_inv_x.end(), 0.0);
	}

	std::vector<std::vector<std::pair<int, double>>> rows_by_col(n);
	for (std::size_t col = 0; col < n; ++col) {
		for (std::size_t pos = static_cast<std::size_t>(half_H_inv_p[col]);
		     pos < static_cast<std::size_t>(half_H_inv_p[col + 1]);
		     ++pos) {
			rows_by_col[col].emplace_back(
				half_H_inv_i[pos],
				half_H_inv_x[pos]
			);
		}
	}

	std::vector<std::vector<std::pair<int, double>>> row_entries(n);
	for (std::size_t col = 0; col < n; ++col) {
		for (const auto& entry : rows_by_col[col]) {
			row_entries[static_cast<std::size_t>(entry.first)].emplace_back(
				static_cast<int>(col),
				entry.second
			);
		}
	}

	for (std::size_t col = 0; col < n; ++col) {
		for (std::size_t pos = static_cast<std::size_t>(H_inv_p[col]);
		     pos < static_cast<std::size_t>(H_inv_p[col + 1]);
		     ++pos) {
			const std::size_t row = static_cast<std::size_t>(H_inv_i[pos]);
			if (row > col) {
				continue;
			}
			const auto& a = row_entries[row];
			const auto& b = row_entries[col];
			std::size_t ia = 0;
			std::size_t ib = 0;
			double sum = 0.0;
			while (ia < a.size() && ib < b.size()) {
				if (a[ia].first < b[ib].first) {
					++ia;
				} else if (a[ia].first > b[ib].first) {
					++ib;
				} else {
					sum += a[ia].second * b[ib].second;
					++ia;
					++ib;
				}
			}
			H_inv_x[pos] = sum;
		}
	}
}

namespace {

void copy_csc_pi_from_s4(
	const Rcpp::S4& mat,
	std::vector<int>& p_out,
	std::vector<int>& i_out)
{
	CscMatrix m(mat);
	p_out = std::move(m.p);
	i_out = std::move(m.i);
}

CholPattern chol_pattern_from_list(const Rcpp::List& cil, const int n_gamma) {
	CholPattern pattern;
	pattern.n = n_gamma;
	if (n_gamma == 0) {
		return pattern;
	}

	if (!cil.containsElementNamed("L1") ||
	    !cil.containsElementNamed("Linv") ||
	    !cil.containsElementNamed("perm") ||
	    !cil.containsElementNamed("perm_inv") ||
	    !cil.containsElementNamed("half_H_inv") ||
	    !cil.containsElementNamed("H_inv")) {
		Rcpp::stop(
			"chol_inner_list must contain L1, Linv, perm, perm_inv, half_H_inv, and H_inv"
		);
	}

	const Rcpp::S4 L1 = cil["L1"];
	const Rcpp::S4 Linv = cil["Linv"];
	const Rcpp::S4 half_H_inv = cil["half_H_inv"];
	const Rcpp::S4 H_inv = cil["H_inv"];
	const Rcpp::IntegerVector perm_r = cil["perm"];
	const Rcpp::IntegerVector perm_inv_r = cil["perm_inv"];

	const Rcpp::IntegerVector L1_dim = L1.slot("Dim");
	if (L1_dim.size() < 1 || static_cast<int>(L1_dim[0]) != n_gamma) {
		Rcpp::stop(
			"chol_inner_list$L1 nrow (%d) must equal Ngamma (%d)",
			static_cast<int>(L1_dim[0]),
			n_gamma
		);
	}
	if (perm_r.size() != n_gamma || perm_inv_r.size() != n_gamma) {
		Rcpp::stop("chol_inner_list perm vectors must have length Ngamma");
	}

	copy_csc_pi_from_s4(L1, pattern.L1_p, pattern.L1_i);
	copy_csc_pi_from_s4(Linv, pattern.Linv_p, pattern.Linv_i);
	copy_csc_pi_from_s4(half_H_inv, pattern.half_H_inv_p, pattern.half_H_inv_i);
	copy_csc_pi_from_s4(H_inv, pattern.H_inv_p, pattern.H_inv_i);
	if (cil.containsElementNamed("trace_columns")) {
		const Rcpp::S4 trace_columns = cil["trace_columns"];
		copy_csc_pi_from_s4(
			trace_columns,
			pattern.trace_columns_p,
			pattern.trace_columns_i
		);
	}
	if (cil.containsElementNamed("hinv_q_index")) {
		const Rcpp::List idx = cil["hinv_q_index"];
		const R_xlen_t n_idx = idx.size();
		pattern.hinv_q_index_p.assign(static_cast<std::size_t>(n_idx) + 1, 0);
		pattern.hinv_q_index_i.clear();
		int acc = 0;
		for (R_xlen_t s = 0; s < n_idx; ++s) {
			SEXP el = idx[s];
			if (el != R_NilValue) {
				const Rcpp::IntegerVector v(el);
				pattern.hinv_q_index_i.insert(
					pattern.hinv_q_index_i.end(), v.begin(), v.end());
				acc += static_cast<int>(v.size());
			}
			pattern.hinv_q_index_p[static_cast<std::size_t>(s) + 1] = acc;
		}
	}

	pattern.perm.resize(static_cast<std::size_t>(n_gamma));
	pattern.perm_inv.resize(static_cast<std::size_t>(n_gamma));
	for (int j = 0; j < n_gamma; ++j) {
		// hessian_map() stores 0-based perm / perm_inv (inner Hessian uses index1 = FALSE).
		pattern.perm[static_cast<std::size_t>(j)] = perm_r[j];
		pattern.perm_inv[static_cast<std::size_t>(j)] = perm_inv_r[j];
	}

	return pattern;
}

} // namespace

void ad_fun_attach_chol_pattern_from_list(ad_pack& shards, const Rcpp::List& hessian_pack) {
	if (shards.chol_pattern.n > 0) {
		return;
	}
	if (!shards.hessians_attached) {
		Rcpp::stop("attach Hessian templates before chol pattern");
	}

	const int inner_n = static_cast<int>(shards.hessian_inner.rows());
	if (inner_n == 0) {
		shards.chol_pattern = CholPattern();
		return;
	}

	if (!hessian_pack.containsElementNamed("chol_inner_list")) {
		Rcpp::stop("hessian_pack must contain chol_inner_list from hessian_map()");
	}

	const Rcpp::List cil = hessian_pack["chol_inner_list"];
	if (cil.size() == 0) {
		Rcpp::stop(
			"chol_inner_list is empty but Ngamma = %d; symbolic LDL pattern is required",
			inner_n
		);
	}

	shards.chol_pattern = chol_pattern_from_list(cil, inner_n);
	if (shards.chol_pattern.n != inner_n) {
		Rcpp::stop(
			"inner chol pattern dimension (%d) does not match inner Hessian template (%d)",
			shards.chol_pattern.n,
			inner_n
		);
	}
}
