import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib.lines import Line2D

from pathlib import Path

FILE_PATH = Path(__file__).resolve().parent / "data.xlsx"

SHEET_NAME = "zoo_biomass_nutrients"

MONTHS = ["August", "September", "November"]
NUTRIENTS = {"TC": "TC_mg_m2", "TN": "TN_mg_m2", "TP": "TP_mg_m2"}
BIOMASS = "total_biomass_mg_m2"
TIMES = {
    "17": pd.to_datetime("17:00").time(),
    "23": pd.to_datetime("23:00").time(),
    "06": pd.to_datetime("06:00").time(),
}
LAYERS = {"meta": "Metalimnion", "hypo": "Hypolimnion"}

ERROR_MULTIPLIER = 1.96

INPUT_NAMES = [
    "meta_n17", "meta_n23", "meta_n06", "meta_b17", "meta_b23", "meta_b06",
    "hypo_n17", "hypo_n23", "hypo_n06", "hypo_b17", "hypo_b23", "hypo_b06",
]
INPUT_INDEX = {name: i for i, name in enumerate(INPUT_NAMES)}

######################################################################################################################################
def prepare_time_column(series):
    parsed = pd.to_datetime(series.astype(str).str.slice(0, 8), errors = "coerce")
    return parsed.dt.time


def numeric_values(values):
    return pd.to_numeric(pd.Series(values), errors = "coerce").dropna().to_numpy(float)

def make_ci(estimate, se):
    if not np.isfinite(estimate) or not np.isfinite(se):
        return np.nan, np.nan
    return estimate - ERROR_MULTIPLIER * se, estimate + ERROR_MULTIPLIER * se

######################################################################################################################################
def monthly_variable_statistics(data, value_column):
    rows = []
    
    for month in MONTHS:
        x = numeric_values(data.loc[data["month"].eq(month), value_column])
        n = len(x)
        mean = float(np.mean(x))
        
        if n >= 2:
            sd = float(np.std(x, ddof = 1))
            var_mean = float(np.var(x, ddof = 1) / n)
            se = float(np.sqrt(var_mean))
        else:
            sd = np.nan
            var_mean = np.nan
            se = np.nan
            
        rows.append({
            "Month": month,
            "Variable column": value_column,
            "Mean": mean,
            "Sample SD": sd,
            "Within-month SE": se,
            "Within-month variance of mean": var_mean,
            "n": n,
            "Within-month variance estimable": n >= 2,
        })
    return pd.DataFrame(rows)

def equal_month_statistics(data, value_column):
    monthly = monthly_variable_statistics(data, value_column)
    means = monthly["Mean"].to_numpy(float)
    m = len(means)
    variance = float(np.var(means, ddof = 1) / m)
    monthly["Equal month weight"] = 1.0 / m
    monthly["Contribution to equal-month mean"] = monthly["Mean"] / m
    return {
        "mean": float(np.mean(means)),
        "se": float(np.sqrt(variance)),
        "variance": variance,
        "sample_sd": float(np.std(means, ddof=1)),
        "n": int(monthly["n"].sum()),
        "number_of_months": m,
        "monthly_details": monthly,
    }

######################################################################################################################################
def monthly_covariance_statistics(data, nutrient_column):
    rows = []
    
    for month in MONTHS:
        d = data.loc[data["month"].eq(month)].copy()
        n = pd.to_numeric(d[nutrient_column], errors="coerce")
        b = pd.to_numeric(d[BIOMASS], errors="coerce")
        complete = pd.DataFrame({"nutrient": n, "biomass": b}).dropna()
        n_n = int(n.notna().sum())
        n_b = int(b.notna().sum())
        n_pair = len(complete)
        nutrient_mean = float(n.mean())
        biomass_mean = float(b.mean())
        
        if n_pair >= 2:
            cov_rep = float(complete["nutrient"].cov(complete["biomass"]))
            corr_rep = float(complete["nutrient"].corr(complete["biomass"]))
            cov_means = float(n_pair * cov_rep / (n_n * n_b))
        else:
            cov_rep = np.nan
            corr_rep = np.nan
            cov_means = np.nan
            
        rows.append({
            "Month": month,
            "Nutrient mean": nutrient_mean,
            "Biomass mean": biomass_mean,
            "Nutrient n": n_n,
            "Biomass n": n_b,
            "Paired n": n_pair,
            "Replicate covariance": cov_rep,
            "Replicate correlation": corr_rep,
            "Within-month covariance of means": cov_means,
            "Within-month covariance estimable": n_pair >= 2,
        })
    return pd.DataFrame(rows)

def equal_month_covariance(data, nutrient_column):
    monthly = monthly_covariance_statistics(data, nutrient_column)
    paired_means = monthly[["Nutrient mean", "Biomass mean"]].dropna()
    m = len(paired_means)
    covariance_among_months = float(
        paired_means["Nutrient mean"].cov(paired_means["Biomass mean"])
    )
    covariance_of_equal_means = covariance_among_months / m
    correlation_among_months = float(
        paired_means["Nutrient mean"].corr(paired_means["Biomass mean"])
    )
    monthly["Covariance among monthly means"] = covariance_among_months
    monthly["Covariance of equal-month means"] = covariance_of_equal_means
    monthly["Correlation among monthly means"] = correlation_among_months
    return {
        "covariance_of_means": float(covariance_of_equal_means),
        "monthly_details": monthly,
    }

######################################################################################################################################
def collect_input_statistics(data, nutrient_name, nutrient_column):

    means = {}
    ses = {}
    variances = {}
    sample_sizes = {}
    covariances = {}

    for layer_code, layer_name in LAYERS.items():

        layer_data = data.loc[
            data["layer"].eq(layer_name)
        ].copy()

        for time_code, time_value in TIMES.items():

            group = layer_data.loc[
                layer_data["time"].eq(time_value)
            ].copy()
            nr = equal_month_statistics(group, nutrient_column)
            br = equal_month_statistics(group, BIOMASS)
            cr = equal_month_covariance(group, nutrient_column)
            nk = f"{layer_code}_n{time_code}"
            bk = f"{layer_code}_b{time_code}"
            means[nk] = nr["mean"]
            ses[nk] = nr["se"]
            variances[nk] = nr["variance"]
            sample_sizes[nk] = nr["n"]
            means[bk] = br["mean"]
            ses[bk] = br["se"]
            variances[bk] = br["variance"]
            sample_sizes[bk] = br["n"]
            covariances[(nk, bk)] = cr["covariance_of_means"]

    mean_vector = np.array([means[x] for x in INPUT_NAMES], dtype=float)
    se_vector = np.array([ses[x] for x in INPUT_NAMES], dtype=float)
    variance_vector = np.array([variances[x] for x in INPUT_NAMES], dtype=float)
    n_vector = np.array([sample_sizes[x] for x in INPUT_NAMES], dtype=int)
    return {
        "means": means,
        "standard_errors": ses,
        "variances": variances,
        "sample_sizes": sample_sizes,
        "mean_vector": mean_vector,
        "se_vector": se_vector,
        "variance_vector": variance_vector,
        "n_vector": n_vector,
        "nutrient_biomass_covariances": covariances,
    }

def build_covariance_matrix(stats):
    matrix = np.diag(stats["variance_vector"])
    
    for (nk, bk), value in stats["nutrient_biomass_covariances"].items():
        i, j = INPUT_INDEX[nk], INPUT_INDEX[bk]
        matrix[i, j] = value
        matrix[j, i] = value
        
    if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12):
        raise ValueError("Covariance matrix is not symmetric.")
    eigenvalues = np.linalg.eigvalsh(matrix)
    scale = max(float(np.max(np.diag(matrix))), 1.0)
    
    if float(np.min(eigenvalues)) < -(1e-10 * scale):
        raise ValueError(
            "Covariance matrix is not positive semidefinite. "
            f"Minimum eigenvalue={float(np.min(eigenvalues)):.8g}."
        )
    return matrix

######################################################################################################################################
def layer_export_and_gradient(means, layer):
    n23, n06 = means[f"{layer}_n23"], means[f"{layer}_n06"]
    b17, b23, b06 = means[f"{layer}_b17"], means[f"{layer}_b23"], means[f"{layer}_b06"]
    a = n06 - n23
    d = b06 - b23
    m = b17 - b23
    gradient = np.zeros(len(INPUT_NAMES), float)

    if abs(d) <= 1e-12:
        print(
            f"WARNING: {layer} biomass denominator is very small: "
            f"{d:.12g}"
        )

    estimate = a * m / d
    gradient[INPUT_INDEX[f"{layer}_n06"]] = m / d
    gradient[INPUT_INDEX[f"{layer}_n23"]] = -m / d
    gradient[INPUT_INDEX[f"{layer}_b17"]] = a / d
    gradient[INPUT_INDEX[f"{layer}_b06"]] = -a * m / d**2
    gradient[INPUT_INDEX[f"{layer}_b23"]] = a * (m - d) / d**2
    
    return {"estimate": estimate, "gradient": gradient, "numerator": a, "denominator": d, "migrant": m}

def transport_and_gradient(means):
    meta_change = means["meta_n23"] - means["meta_n17"]
    hypo_change = means["hypo_n23"] - means["hypo_n17"]
    
    if abs(meta_change) <= 1e-12:
        print(
            f"WARNING: Metalimnion nutrient change is very small: "
            f"{meta_change:.12g}"
        )
    if abs(hypo_change) <= 1e-12:
        print(
            f"WARNING: Hypolimnion nutrient change is very small: "
            f"{hypo_change:.12g}"
        )
    
    gradient = np.zeros(len(INPUT_NAMES), float)
    gradient[INPUT_INDEX["meta_n23"]] = np.sign(meta_change)
    gradient[INPUT_INDEX["meta_n17"]] = -np.sign(meta_change)
    gradient[INPUT_INDEX["hypo_n23"]] = np.sign(hypo_change)
    gradient[INPUT_INDEX["hypo_n17"]] = -np.sign(hypo_change)
    
    return {
        "estimate": abs(meta_change) + abs(hypo_change),
        "gradient": gradient,
        "meta_change": meta_change,
        "hypo_change": hypo_change,
    }

def propagate_delta(estimate, gradient, covariance_matrix):
    
    if not np.isfinite(estimate) or not np.all(np.isfinite(gradient)):
        return {"estimate": estimate, "variance": np.nan, "se": np.nan, "ci_low": np.nan, "ci_high": np.nan, "ci_width": np.nan, "ci_excludes_zero": False}
    variance = float(gradient @ covariance_matrix @ gradient.T)
    tolerance = 1e-12 * max(abs(float(estimate))**2, float(np.max(np.diag(covariance_matrix))), 1.0)
    
    if variance < 0 and variance >= -tolerance:
        variance = 0.0
    
    if variance < 0:
        raise ValueError(f"Propagated variance is negative: {variance:.8g}")
    se = float(np.sqrt(variance))
    low, high = make_ci(estimate, se)
    
    return {
        "estimate": estimate,
        "variance": variance,
        "se": se,
        "ci_low": low,
        "ci_high": high,
        "ci_width": high - low,
        "ci_excludes_zero": bool(low > 0 or high < 0),
    }

def calculate_fluxes(stats):
    means = stats["means"]
    sigma = build_covariance_matrix(stats)
    meta = layer_export_and_gradient(means, "meta")
    hypo = layer_export_and_gradient(means, "hypo")
    transport = transport_and_gradient(means)
    meta_d = propagate_delta(meta["estimate"], meta["gradient"], sigma)
    hypo_d = propagate_delta(hypo["estimate"], hypo["gradient"], sigma)
    total_estimate = meta["estimate"] + hypo["estimate"]
    total_gradient = meta["gradient"] + hypo["gradient"]
    total_d = propagate_delta(total_estimate, total_gradient, sigma)
    transport_d = propagate_delta(transport["estimate"], transport["gradient"], sigma)
    net_estimate = total_estimate - transport["estimate"]
    net_gradient = total_gradient - transport["gradient"]
    net_d = propagate_delta(net_estimate, net_gradient, sigma)
    total_transport_cov = float(total_gradient @ sigma @ transport["gradient"].T)
    net_check = total_d["variance"] + transport_d["variance"] - 2.0 * total_transport_cov
    
    if not np.isclose(net_check, net_d["variance"], rtol=1e-8, atol=1e-10):
        raise ValueError("Net variance identity check failed.")
    
    return {
        "meta": meta, "meta_delta": meta_d,
        "hypo": hypo, "hypo_delta": hypo_d,
        "transport": transport, "transport_delta": transport_d,
        "total_delta": total_d, "total_gradient": total_gradient,
        "net_delta": net_d, "net_gradient": net_gradient,
        "covariance_matrix": sigma,
        "total_transport_covariance": total_transport_cov,
        "net_variance_check": net_check,
    }

######################################################################################################################################
def flux_row(nutrient, method_label, flux):
    t, m, h, o, n = flux["transport_delta"], flux["meta_delta"], flux["hypo_delta"], flux["total_delta"], flux["net_delta"]
    row = {"Variable": nutrient, "Method": method_label, "Months": ", ".join(MONTHS)}
    for prefix, result in [
        ("Gross Upward Flux", t),
        ("Meta Export", m),
        ("Hypo Export", h),
        ("Total Outward Export", o),
        ("Net Export", n),
    ]:
        row[f"{prefix} Estimate"] = result["estimate"]
        row[f"{prefix} Variance"] = result["variance"]
        row[f"{prefix} SE"] = result["se"]
        row[f"{prefix} CI Low"] = result["ci_low"]
        row[f"{prefix} CI High"] = result["ci_high"]
        row[f"{prefix} CI Width"] = result["ci_width"]
        row[f"{prefix} CI Excludes Zero"] = result["ci_excludes_zero"]
    row["Covariance Total Export and Transport"] = flux["total_transport_covariance"]
    row["Net Variance Check"] = flux["net_variance_check"]
    row["Meta Biomass Denominator"] = flux["meta"]["denominator"]
    row["Hypo Biomass Denominator"] = flux["hypo"]["denominator"]
    row["CI Multiplier"] = ERROR_MULTIPLIER
    return row

######################################################################################################################################

df = pd.read_excel(FILE_PATH, sheet_name=SHEET_NAME)
required = {"month", "layer", "time", BIOMASS, *NUTRIENTS.values()}
missing = required.difference(df.columns)

df["month"] = df["month"].astype(str).str.strip()
df["layer"] = df["layer"].replace({"EPI": "Epilimnion", "META": "Metalimnion", "HYPO": "Hypolimnion"})
df["time"] = prepare_time_column(df["time"])
df = df.loc[df["month"].isin(MONTHS)].copy()

missing_months = [m for m in MONTHS if m not in set(df["month"])]

######################################################################################################################################
flux_rows = []

for nutrient_name, nutrient_column in NUTRIENTS.items():
    weighted = collect_input_statistics(df, nutrient_name, nutrient_column)
    weighted_flux = calculate_fluxes(weighted)
    flux_rows.append(flux_row(nutrient_name, "Equal month weighting", weighted_flux))

flux_results = pd.DataFrame(flux_rows)

######################################################################################################################################
def transform_downward(estimate, low, high):
    if not np.all(np.isfinite([estimate, low, high])):
        return np.nan, np.nan, np.nan
    return -estimate, -high, -low


def vertical_ci(ax, x, low, high, color, cap = 0.055):
    if np.all(np.isfinite([x, low, high])):
        ax.vlines(x, low, high, color = color, linewidth = 2.0, zorder = 1)
        ax.hlines([low, high], x - cap, x + cap, color = color, linewidth = 2.0, zorder = 1)


def net_lines(ax, x, estimate, low, high, color, half_width = 0.21):
    if np.all(np.isfinite([estimate, low, high])):
        ax.hlines(estimate, x - half_width, x + half_width, color = color, linewidth = 2.6, zorder = 14)
        ax.hlines([low, high], x - half_width, x + half_width, color = color, linestyle="--", linewidth = 1.8, zorder = 14)


variables = ["TC", "TN", "TP"]
panel_titles = {"TC": "C", "TN": "N", "TP": "P"}
colors = {"transport": "#DCEEFF", "total": "#6696B4"}
error_colors = {"transport": "#005082", "total": "#3B2E40", "net": "#D55E00"}
ylims = {"TC": (-1100, 400), "TN": (-250, 100), "TP": (-15, 10)}
y_major = {"TC": 200, "TN": 50, "TP": 5}
ylabels = {
    "TC": "Mean Estimated Flux (mg m$^{-2}$ d$^{-1}$)",
    "TN": " ",
    "TP": " ",
}

weighted_plot = flux_results.loc[flux_results["Method"] == "Equal month weighting"].set_index("Variable").loc[variables]

fig, axes = plt.subplots(1, 3, figsize = (15, 7))

for ax, variable in zip(axes, variables):
    row = weighted_plot.loc[variable]
    t, tl, th = row["Gross Upward Flux Estimate"], row["Gross Upward Flux CI Low"], row["Gross Upward Flux CI High"]
    o, ol, oh = transform_downward(row["Total Outward Export Estimate"], row["Total Outward Export CI Low"], row["Total Outward Export CI High"])
    n, nl, nh = transform_downward(row["Net Export Estimate"], row["Net Export CI Low"], row["Net Export CI High"])
    vertical_ci(ax, -0.06, tl, th, error_colors["transport"])
    vertical_ci(ax, 0.06, ol, oh, error_colors["total"])
    ax.bar(0, t, width = 0.50, color = colors["transport"], edgecolor = "black", linewidth = 0.6, zorder = 3)
    ax.bar(0, o, width = 0.50, color = colors["total"], edgecolor = "black", linewidth = 0.6, zorder = 3)
    net_lines(ax, 0, n, nl, nh, error_colors["net"])
    ax.axhline(0, color = "black", linewidth = 1, zorder = 5)
    ax.set_ylim(ylims[variable])
    ax.yaxis.set_major_locator(MultipleLocator(y_major[variable]))
    ax.set_xlim(-0.40, 0.40)
    ax.set_xticks([])
    ax.tick_params(axis = "y", labelsize = 15)
    ax.set_title(panel_titles[variable], fontsize = 18, fontweight = "bold")
    ax.set_ylabel(ylabels[variable], fontsize = 18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

legend_handles = [
    plt.Rectangle((0, 0), 1, 1, facecolor = colors["transport"], edgecolor = "black"),
    plt.Rectangle((0, 0), 1, 1, facecolor = colors["total"], edgecolor = "black"),
    Line2D([0], [0], color=error_colors["net"], linewidth = 2.4),
]
legend_labels = [
    "Gross upward flux (95% CI)",
    "Gross outward export (95% CI)",
    "Net export (solid: mean, dashed: 95% CI)",
]

fig.legend(legend_handles, legend_labels, loc = "lower center", bbox_to_anchor = (0.5, 0.02), ncol = 3, frameon = False, fontsize = 15)
fig.tight_layout(rect = [0, 0.12, 1, 0.93])

plt.show()