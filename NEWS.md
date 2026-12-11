# adlaplace 0.7.5

* Speed up sparse `Linv` fill (`linv_update`) and `half_H_inv` lookups after
  the outer Hessian, matching `Matrix::solve` flop order.
* Add `psd()` generic and an `iwp` method for the predictive SD of an
  integrated Wiener process (knot-spacing scaled).
* Add `psd_prior()` to build an exponential PC prior on that predictive SD.
