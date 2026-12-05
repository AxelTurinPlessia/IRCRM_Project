"""Run the numerical parts through Question 4(i): python3 main.py."""

import csv
from functools import partial
from math import log
from pathlib import Path

import numpy as np

from src.bootstrap import DiscountCurve, bootstrap, reprice_quote
from src.curve_plots import plot_caplet_volatilities, plot_curve_comparison, plot_curves
from src.hull_white import (black_caplet_price, caplet_prices, implied_black_volatility,
                            initial_fit_rows, sr3_convexity_adjustment)
from src.market_data import SPOT_DATE, act360, act365, annual_payment_dates, load_quotes
from src.smoothing import calibrate_curve


ROOT = Path(__file__).resolve().parent


def main() -> None:
    quotes = load_quotes(ROOT / "data" / "table1_sofr_quotes.csv")
    curve = bootstrap(quotes)
    output = ROOT / "results" / "question_1a" / "discount_curve.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", "discount_factor", "source"])
        for maturity, discount in sorted(curve.discounts.items()):
            writer.writerow([maturity.isoformat(), format(discount, ".17g"),
                             curve.sources[maturity]])
    print(f"Spot date: {SPOT_DATE}")
    print(f"Bootstrapped {len(curve.discounts) - 1} future nodes plus the spot node.")
    print(f"Saved: {output.relative_to(ROOT)}")

    output = ROOT / "results" / "question_1b" / "repricing.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    max_abs_error_bp = 0.0
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["instrument", "market_quote", "repriced_quote", "quote_error_bp"])
        for quote in quotes:
            repriced = reprice_quote(curve, quote)
            # One hundredth of a quotation point is one basis point.
            error_bp = 100.0 * (repriced - quote.quote)
            max_abs_error_bp = max(max_abs_error_bp, abs(error_bp))
            displayed_error_bp = round(error_bp, 4) or 0.0
            writer.writerow([quote.instrument, f"{quote.quote:.4f}",
                             f"{repriced:.4f}", f"{displayed_error_bp:.4f}"])
    print(f"Repriced {len(quotes)} quotes. Maximum absolute error: {max_abs_error_bp:.3g} bp.")
    print(f"Saved: {output.relative_to(ROOT)}")

    # Table 2 uses the overnight maturity and annual swap dates at 1Y and quoted tenors.
    maturities = annual_payment_dates(curve.spot, 1)
    maturities.extend(quote.maturity for quote in quotes if quote.kind in ("ON", "OIS"))
    output = ROOT / "results" / "question_1c" / "zero_coupon_bonds.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    times, yields = [], []
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["maturity", "discount_factor", "time_act365", "spot_rate_percent"])
        for maturity in sorted(maturities):
            discount = curve.discounts[maturity]
            time_to_maturity = act365(curve.spot, maturity)
            spot_rate_percent = -100.0 * log(discount) / time_to_maturity
            times.append(time_to_maturity)
            yields.append(spot_rate_percent / 100.0)
            writer.writerow([maturity.isoformat(), discount, time_to_maturity, spot_rate_percent])
    print(f"Saved: {output.relative_to(ROOT)}")

    output = ROOT / "figures" / "question_1d_curves.pdf"
    plot_curves(curve, maturities, output)
    print(f"Saved: {output.relative_to(ROOT)}")

    output = ROOT / "results" / "question_2a" / "calibration.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    fitted_curves = {}
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "beta_0", "beta_1", "beta_2", "beta_3",
                         "a_1", "a_2", "yield_rmse_bp"])
        for name, decay_count in (("NS", 1), ("NSS", 2)):
            fitted, rmse_bp = calibrate_curve(times, yields, decay_count)
            fitted_curves[name] = fitted
            beta_3 = fitted.betas[3] if decay_count == 2 else ""
            a_2 = fitted.decay_rates[1] if decay_count == 2 else ""
            writer.writerow([name, *fitted.betas[:3], beta_3, fitted.decay_rates[0], a_2, rmse_bp])
            print(f"{name} yield RMSE: {rmse_bp:.4f} bp")
    print(f"Saved: {output.relative_to(ROOT)}")

    repricing = {}
    for name, fitted in fitted_curves.items():
        # Evaluate the fitted curve at every reset and payment date used in 1(b).
        discounts = {date: float(fitted.discount(act365(curve.spot, date)))
                     for date in curve.discounts}
        dated_curve = DiscountCurve(curve.spot, discounts)
        repricing[name] = []
        for quote in quotes:
            repriced = reprice_quote(dated_curve, quote)
            repricing[name].append((repriced, 100.0 * (repriced - quote.quote)))
        worst_quote, (_, worst_error) = max(zip(quotes, repricing[name]),
                                             key=lambda item: abs(item[1][1]))
        print(f"{name} largest absolute quote error: {worst_quote.instrument} "
              f"({worst_error:+.4f} bp signed)")

    output = ROOT / "results" / "question_2b" / "repricing.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["instrument", "market_quote", "ns_quote", "ns_error_bp",
                         "nss_quote", "nss_error_bp"])
        for quote, ns, nss in zip(quotes, repricing["NS"], repricing["NSS"]):
            writer.writerow([quote.instrument, f"{quote.quote:.4f}",
                             *(f"{value:.4f}" for value in (*ns, *nss))])
    print(f"Saved: {output.relative_to(ROOT)}")

    output = ROOT / "figures" / "question_2c_curve_comparison.pdf"
    plot_curve_comparison(curve, maturities, fitted_curves, output)
    print(f"Saved: {output.relative_to(ROOT)}")

    output = ROOT / "results" / "question_4b" / "initial_curve_fit.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    discounts = [curve.discounts[maturity] for maturity in sorted(maturities)]
    rows = list(initial_fit_rows([0.0, *times], [1.0, *discounts]))
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_act365", "bootstrap_discount", "hull_white_discount",
                         "discount_error", "bootstrap_forward", "hull_white_forward"])
        writer.writerows(rows)
    print(f"Hull--White maximum absolute discount error: {max(abs(row[3]) for row in rows):.3g}")
    print(f"Saved: {output.relative_to(ROOT)}")

    # Use the Table 2 interpolation as the initial Hull--White curve.
    initial_curve = DiscountCurve(curve.spot, dict(zip(
        [curve.spot, *sorted(maturities)], [1.0, *discounts]
    )))
    output = ROOT / "results" / "question_4d" / "sr3_convexity.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["instrument", "start", "end", "forward_rate_percent",
                         "futures_rate_percent", "adjustment_bp"])
        for quote in quotes:
            if quote.kind != "SR3":
                continue
            accrual = act360(quote.start, quote.maturity)
            ratio = initial_curve.discount(quote.start) / initial_curve.discount(quote.maturity)
            forward = (ratio - 1.0) / accrual
            adjustment = sr3_convexity_adjustment(
                act365(curve.spot, quote.start), act365(curve.spot, quote.maturity), accrual, ratio
            )
            writer.writerow([quote.instrument, quote.start, quote.maturity, 100 * forward,
                             100 * (forward + adjustment), 10_000 * adjustment])
    print(f"Saved: {output.relative_to(ROOT)}")

    cap_times = np.arange(1, 21) / 4.0  # T_0 = 0.25, T_19 = 5
    cap_discounts = np.exp(np.interp(cap_times, [0.0, *times], np.log([1.0, *discounts])))
    cap_annuity = 0.25 * cap_discounts[1:].sum()
    cap_strike = (cap_discounts[0] - cap_discounts[-1]) / cap_annuity
    print(f"ATM cap strike: {cap_strike:.4%}")

    caplet_rows = []
    for start, end, p_start, p_end in zip(cap_times, cap_times[1:], cap_discounts, cap_discounts[1:]):
        forward, backward = caplet_prices(start, end, p_start, p_end, cap_strike)
        caplet_rows.append((start, end, 10_000 * forward, 10_000 * backward))
    total_l = sum(row[2] for row in caplet_rows)
    total_r = sum(row[3] for row in caplet_rows)
    output = ROOT / "results" / "question_4g" / "cap_prices.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["start", "end", "forward_looking_bp", "backward_looking_bp"])
        writer.writerows(caplet_rows)
        writer.writerow(["Cap total", "", total_l, total_r])
    print(f"Cap prices: {total_l:.4f} bp (forward-looking), {total_r:.4f} bp (backward-looking)")
    print(f"Saved: {output.relative_to(ROOT)}")

    caplet_vols = []
    black_prices_l, black_prices_r = [], []
    for (start, end, price_l, price_r), p_start, p_end in zip(
            caplet_rows, cap_discounts, cap_discounts[1:]):
        accrual = end - start
        forward = (p_start / p_end - 1) / accrual
        price_at_l = partial(black_caplet_price, forward, cap_strike, start, accrual * p_end)
        price_at_r = partial(black_caplet_price, forward, cap_strike, end, accrual * p_end)
        black_prices_l.append(price_at_l)
        black_prices_r.append(price_at_r)
        vol_l = implied_black_volatility(price_at_l, price_l / 10_000)
        vol_r = implied_black_volatility(price_at_r, price_r / 10_000)
        caplet_vols.append((start, end, 100 * vol_l, 100 * vol_r))

    cap_vol_l = implied_black_volatility(
        lambda vol: sum(price(vol) for price in black_prices_l), total_l / 10_000)
    cap_vol_r = implied_black_volatility(
        lambda vol: sum(price(vol) for price in black_prices_r), total_r / 10_000)
    output = ROOT / "results" / "question_4h" / "black_implied_volatilities.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["start", "end", "forward_looking_vol_percent", "backward_looking_vol_percent"])
        writer.writerows(caplet_vols)
        writer.writerow(["Flat cap vol", "", 100 * cap_vol_l, 100 * cap_vol_r])
    print(f"Flat cap implied vols: {cap_vol_l:.4%} (forward-looking), {cap_vol_r:.4%} (backward-looking)")
    print(f"Saved: {output.relative_to(ROOT)}")

    output = ROOT / "figures" / "question_4i_implied_volatilities.pdf"
    plot_caplet_volatilities(caplet_vols, output)
    print(f"Saved: {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
