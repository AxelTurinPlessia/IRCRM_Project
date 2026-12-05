"""Hull--White curve fitting, futures adjustments, and caplet pricing."""

from bisect import bisect_right
from math import exp, expm1, log, sqrt

from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr


def black_caplet_price(forward, strike, expiry, payment_annuity, volatility):
    """Black caplet price, with payment_annuity = accrual times discount factor."""
    stddev = volatility * sqrt(expiry)
    if stddev == 0:
        return payment_annuity * max(forward - strike, 0.0)
    d1 = log(forward / strike) / stddev + 0.5 * stddev
    return payment_annuity * (forward * ndtr(d1) - strike * ndtr(d1 - stddev))


def implied_black_volatility(price_at_vol, target):
    """Invert a Black caplet price or a sum of Black caplet prices."""
    upper = 1.0
    while price_at_vol(upper) < target and upper < 16:
        upper *= 2
    return brentq(lambda vol: price_at_vol(vol) - target, 0.0, upper, xtol=1e-14)


def caplet_prices(start, end, p_start, p_end, strike, beta=-0.25, sigma=0.01):
    """Forward- and backward-looking caplet values per unit notional."""
    accrual = end - start

    def loading(t):
        return expm1(beta * t) / beta if beta else t

    variance_l = (sigma * loading(accrual)) ** 2 * loading(2 * start) / 2
    variance_r = variance_l + sigma ** 2 * quad(lambda u: loading(u) ** 2, 0, accrual)[0]
    bond_strike = 1 + accrual * strike
    log_moneyness = log(p_start / (bond_strike * p_end))

    def price(variance):
        stddev = variance ** 0.5
        d1 = log_moneyness / stddev + 0.5 * stddev
        d2 = d1 - stddev
        return p_start * ndtr(d1) - bond_strike * p_end * ndtr(d2)

    return price(variance_l), price(variance_r)


def sr3_convexity_adjustment(start, end, accrual, discount_ratio, beta=-0.25, sigma=0.01):
    """Backward-looking futures rate minus forward rate, in decimal units."""
    def loading(t):
        return expm1(beta * t) / beta if beta else t

    before_start = loading(end - start) * quad(
        lambda u: exp(beta * (start - u)) * loading(end - u), 0, start
    )[0]
    during_accrual = quad(lambda u: loading(end - u) ** 2, start, end)[0]
    covariance = sigma ** 2 * (before_start + during_accrual)
    return discount_ratio * expm1(covariance) / accrual


def initial_fit_rows(times, discounts, beta=-0.25, sigma=0.01):
    """Compare discount factors and forwards at the knots and interval midpoints."""
    log_discounts = [log(price) for price in discounts]
    slopes = [(left - right) / (end - start)
              for left, right, start, end in zip(
                  log_discounts, log_discounts[1:], times, times[1:])]
    initial_rate = slopes[0]

    def loading(t):
        return expm1(beta * t) / beta

    def vasicek_forward(t):
        return initial_rate * exp(beta * t) - 0.5 * (sigma * loading(t)) ** 2

    def shift(t):
        return slopes[bisect_right(times, t) - 1] - vasicek_forward(t)

    midpoints = [(a + b) / 2 for a, b in zip(times, times[1:])]
    for t in sorted([*times, *midpoints]):
        interval = min(bisect_right(times, t) - 1, len(slopes) - 1)
        reference = exp(log_discounts[interval] - slopes[interval] * (t - times[interval]))
        # Gaussian expectation for the unshifted Vasicek discount factor.
        variance = quad(lambda s: (sigma * loading(s)) ** 2, 0, t)[0]
        log_vasicek = -initial_rate * loading(t) + 0.5 * variance
        knots = [knot for knot in times if 0 < knot < t]
        integrated_shift = quad(shift, 0, t, points=knots)[0] if t else 0.0
        fitted = exp(log_vasicek - integrated_shift)
        # A right-hand forward needs a segment beyond the evaluation point.
        if t < times[-1]:
            target_forward = slopes[interval]
            fitted_forward = vasicek_forward(t) + shift(t)
            yield t, reference, fitted, fitted - reference, target_forward, fitted_forward
        else:
            yield t, reference, fitted, fitted - reference, None, None
