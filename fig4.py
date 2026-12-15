import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
from matplotlib.legend_handler import HandlerTuple

from pathlib import Path

FILE_PATH = Path(__file__).resolve().parent / "data.xlsx"

df = pd.read_excel(FILE_PATH, sheet_name='zoo_biomass_nutrients')

df_copy = df.copy()

##############################################################################################################################################################
df_copy['real_time_CEST'] = df_copy['real_time_CEST'].astype(str).str.slice(0, 5)
df_copy['real_time_CEST'] = pd.to_datetime(df_copy['real_time_CEST'], format = '%H:%M')

df_copy['real_time_shifted'] = df_copy['real_time_CEST'].apply(lambda t: t + pd.Timedelta(days=1) if t.hour < 14 else t)

df_copy['layer'] = df_copy['layer'].replace({'EPI': 'Epilimnion', 'META': 'Metalimnion', 'HYPO': 'Hypolimnion'})

##############################################################################################################################################################
periods = ['Around Midnight', 'Around Sunrise']

variables = [("total_biomass_mg_m2", "Mean zooplankton biomass"), ("TC_mg_m2", "Mean carbon"), ("TN_mg_m2", "Mean nitrogen"), ("TP_mg_m2", "Mean phosphorus")]

layers = ['Epilimnion', 'Metalimnion', 'Hypolimnion']
layer_short = ['epi', 'meta', 'hypo']

colors = {'baseline': '#A6CEE3', 'migrants': '#FDBF6F', 'migrated': '#FBE6C9', 'total': '#009E73', 'residual': '#7A7A7A'}

error_colors = {'baseline': '#005082', 'migrants': '#D55E00', 'total':    '#3B2E40'}

layer_bg = {'Epilimnion': '#DCEEFF', 'Metalimnion': '#1D63B3', 'Hypolimnion': '#778FA3'}

y_settings = {
    'total_biomass_mg_m2': {
        'Epilimnion': {'ylim': (0, 1200), 'step': 600},
        'Metalimnion': {'ylim': (0, 1200),  'step': 600},
        'Hypolimnion': {'ylim': (0, 600),  'step': 300},
    },
    'TC_mg_m2': {
        'Epilimnion': {'ylim': (0, 600), 'step': 300},
        'Metalimnion': {'ylim': (0, 400),  'step': 200},
        'Hypolimnion': {'ylim': (0, 200),  'step': 100},
    },
    'TN_mg_m2': {
        'Epilimnion': {'ylim': (0, 120), 'step': 60},
        'Metalimnion': {'ylim': (0, 120), 'step': 60},
        'Hypolimnion': {'ylim': (0, 60), 'step': 30},
    },
    'TP_mg_m2': {
        'Epilimnion': {'ylim': (0, 20), 'step': 10},
        'Metalimnion': {'ylim': (0, 16), 'step': 8},
        'Hypolimnion': {'ylim': (0, 6), 'step': 3},
    }
}

axis_labels = {
    'total_biomass_mg_m2': 'Mean Zooplankton Biomass \n(mg m$^{-2}$)',
    'TC_mg_m2': 'Mean Carbon Content (C)\n(mg m$^{-2}$)',
    'TN_mg_m2': 'Mean Nitrogen Content (N)\n(mg m$^{-2}$)',
    'TP_mg_m2': 'Mean Phosphorus Content (P)\n(mg m$^{-2}$)'
}

#####################################################################################################################
all_components = []

def compute_components(df_month, var):
    
    time_stats = (df_month.groupby(['layer', 'time'])['real_time_shifted'].agg(time_median = 'median').reset_index())
    df_mean = (df_month.groupby(['layer', 'time'])[var].agg(['mean', 'std', 'count']).reset_index().merge(time_stats, on = ['layer', 'time']).sort_values('time_median'))
    df_mean['se'] = (df_mean['std']/ np.sqrt(df_mean['count']))

    def get(layer):
        return df_mean[df_mean['layer'] == layer].reset_index(drop=True)
    
    epi = get('Epilimnion')
    meta = get('Metalimnion')
    hypo = get('Hypolimnion')

    def delta(df, i, j):
        d = df.loc[j, 'mean'] - df.loc[i, 'mean']
        sd = (df.loc[j, 'se']**2 + df.loc[i, 'se']**2)**0.5
        return d, sd

    epi_d1, epi_se1 = delta(epi, 0, 1)
    epi_d2, epi_se2 = delta(epi, 1, 2)

    meta_d1, meta_se1 = delta(meta, 0, 1)
    meta_d2, meta_se2 = delta(meta, 1, 2)

    hypo_d1, hypo_se1 = delta(hypo, 0, 1)
    hypo_d2, hypo_se2 = delta(hypo, 1, 2)

    epi_mig_1 = -(meta_d1 + hypo_d1)
    epi_res_1 = epi_d1 - epi_mig_1
    epi_mid = (
        epi.loc[0,'mean'], epi.loc[0,'se'],
        epi_mig_1, (meta_se1**2 + hypo_se1**2)**0.5,
        epi_res_1, epi_se1,
        epi.loc[1,'mean'], epi.loc[1,'se']
    )

    meta_mid = (
        meta_d1, meta_se1,
        meta.loc[1,'mean'], meta.loc[1,'se']
    )

    hypo_mid = (
        hypo_d1, hypo_se1,
        hypo.loc[1,'mean'], hypo.loc[1,'se']
    )

    epi_mig_2 = -(meta_d2 + hypo_d2)
    epi_res_2 = epi_d2 - epi_mig_2
    epi_sun = (
        epi.loc[2,'mean'], epi.loc[2,'se'],
        epi.loc[1, 'mean'], epi.loc[1, 'se'],
        epi_mig_2, (meta_se2**2 + hypo_se2**2)**0.5,
        epi_res_2, epi_se2
    )

    meta_sun = (
        meta.loc[2,'mean'], epi.loc[2,'se'], 
        meta.loc[1,'mean'], meta.loc[1,'se'],
        meta_d2, meta_se2
    )

    hypo_sun = (
        hypo.loc[2,'mean'], hypo.loc[2,'se'],
        hypo.loc[1,'mean'], hypo.loc[1,'se'],
        hypo_d2, hypo_se2
    )

    return epi_mid, meta_mid, hypo_mid, epi_sun, meta_sun, hypo_sun

####################################################################################################################
for var, _ in variables:
    result = compute_components(df_copy, var)
    if result is None:
        continue

    epi_mid, meta_mid, hypo_mid, epi_sun, meta_sun, hypo_sun = result

    b, b_se, m, m_se, r, r_se, tot, tot_se = epi_mid
    all_components.extend([
        [var, "Around Midnight", "Epilimnion", "baseline", b, b_se],
        [var, "Around Midnight", "Epilimnion", "migrants", m, m_se],
        [var, "Around Midnight", "Epilimnion", "residual", r, r_se],
        [var, "Around Midnight", "Epilimnion", "total", tot, tot_se],
    ])

    m, m_se, tot, tot_se = meta_mid
    all_components.extend([
        [var, "Around Midnight", "Metalimnion", "migrants", m, m_se],
        [var, "Around Midnight", "Metalimnion", "total", tot, tot_se],
    ])

    m, m_se, tot, tot_se = hypo_mid
    all_components.extend([
        [var, "Around Midnight", "Hypolimnion", "migrants", m, m_se],
        [var, "Around Midnight", "Hypolimnion", "total", tot, tot_se],
    ])

    tot, tot_se, b, b_se, m, m_se, r, r_se = epi_sun
    all_components.extend([
        [var, "Around Sunrise", "Epilimnion", "total", tot, tot_se],
        [var, "Around Sunrise", "Epilimnion", "baseline", b, b_se],
        [var, "Around Sunrise", "Epilimnion", "migrants", m, m_se],
        [var, "Around Sunrise", "Epilimnion", "residual", r, r_se],
    ])

    tot, tot_se, b, b_se, m, m_se = meta_sun
    all_components.extend([
        [var, "Around Sunrise", "Metalimnion", "total", tot, tot_se],
        [var, "Around Sunrise", "Metalimnion", "baseline", b, b_se],
        [var, "Around Sunrise", "Metalimnion", "migrants", m, m_se],
    ])

    tot, tot_se, b, b_se, m, m_se = hypo_sun
    all_components.extend([
        [var, "Around Sunrise", "Hypolimnion", "total", tot, tot_se],
        [var, "Around Sunrise", "Hypolimnion", "baseline", b, b_se],
        [var, "Around Sunrise", "Hypolimnion", "migrants", m, m_se],
    ])

###############################################################################################################################
all_components_df = pd.DataFrame(all_components, columns = ["variable", "period", "layer", "component", "value", "se"])

fig, outer_axes = plt.subplots(len(variables), 1, figsize = (10, 14))

fig.text(0.36, 0.975, "Midnight (Upward Migration)", ha = "center", va = "top", fontsize = 12, fontweight="bold")
fig.text(0.74, 0.975, "Around Sunrise (Downward Migration)", ha="center", va="top", fontsize=12, fontweight="bold")

plt.subplots_adjust(hspace = 0.12, bottom = 0.12, top = 0.95)

x_base = np.array([0.1, 0.9])
x_midline = (x_base[0] + x_base[1]) / 2
width = 0.15
err_shift = width * 0.2

for idx, (var, _) in enumerate(variables):
    outer_ax = outer_axes[idx]

    for spine in outer_ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.2)

    outer_ax.set_xticks([])
    outer_ax.set_yticks([])
    outer_ax.set_ylabel(axis_labels.get(var, var), rotation = 90, labelpad = 25, fontsize = 12)

    inner_axes = []

    for i, layer in enumerate(layers):
        ax = outer_ax.inset_axes([0.08, 0.69 - i*0.32, 0.91, 0.24])
        inner_axes.append(ax)
        
        ax.axvline(x_midline, linestyle = '--', color = 'black', linewidth = 1, dashes = (4, 4), zorder = 10)
        alpha = 0.5 if layer in ['Epilimnion', 'Hypolimnion'] else 0.25
        ax.axvspan(x_base[0] - 0.6, x_base[1] + 0.6, facecolor = layer_bg[layer], alpha = alpha, zorder = 0)

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)

        ax.set_xticks([])
        ax.set_ylabel("")
        ax.tick_params(axis = 'y', labelsize = 13)

        settings = y_settings.get(var, {}).get(layer, None)
        
        if settings:
            ax.set_ylim(settings['ylim'])
            ax.yaxis.set_major_locator(MultipleLocator(settings['step']))
        else:
            ax.set_ylim(0, 1)
            ax.yaxis.set_major_locator(MultipleLocator(0.5))
            ax.minorticks_off()

#########################################################################################################################################
        for k, period in enumerate(periods):
            subset = all_components_df[
                (all_components_df['variable'] == var) &
                (all_components_df['layer'] == layer) &
                (all_components_df['period'] == period)
            ]
        
            vals = dict(zip(subset['component'], subset['value']))
            errs = dict(zip(subset['component'], subset['se']))
            x = x_base[k]

            if period == 'Around Midnight':
        
                if layer == 'Epilimnion':
                    b = vals.get('baseline', 0)
                    m = vals.get('migrants', 0)
                    t = vals.get('total', 0)
                    r = vals.get('residual', 0)
                    b_err = errs.get('baseline', 0)
                    m_err = errs.get('migrants', 0)

                    ax.bar(x, t, width, color = 'none', edgecolor = 'black', linewidth = 2)
                    ax.bar(x, b, width, color = colors['baseline'], edgecolor = 'black', linewidth = 1.5, linestyle = ':')
                    ax.bar(x, m, width, bottom = b, color = colors['migrants'], edgecolor = 'black', linewidth = 1.5, linestyle = ':')
                    ax.bar(x, r, width, bottom = b + m, color = colors['residual'], edgecolor = 'black', linewidth = 1.5, linestyle = ':')
        
                    ax.errorbar(x + err_shift, b, yerr = b_err, fmt = 'none', ecolor = error_colors['baseline'], capsize = 4, linewidth = 2)
                    ax.errorbar(x, b + m, yerr=m_err, fmt='none', ecolor=error_colors['migrants'], capsize=4, linewidth=1.5)
        
                else:
        
                    m = vals.get('migrants', 0)
                    t = vals.get('total', 0)
                    m_plot = abs(m)
                    m_err = errs.get('migrants', 0)
        
                    ax.bar(x, t, width, color = 'white', edgecolor = 'black', linewidth = 2)
                    ax.bar(x, m_plot, width, bottom = t, color = colors['migrated'], edgecolor = 'black', linewidth = 1.5, linestyle = ':')
                    ax.errorbar(x, t + m_plot, yerr = m_err, fmt = 'none', ecolor = error_colors['migrants'], capsize = 4, linewidth = 1.5)

            else:
        
                if layer == 'Epilimnion':
        
                    t = vals.get('total', 0)
                    m = vals.get('migrants', 0)
                    m_plot = abs(m)
                    m_err = errs.get('migrants', 0)
                    
                    ax.bar(x, t, width, color = 'white', edgecolor = 'black', linewidth = 2)
                    ax.bar(x, m_plot, width, bottom = t, color = colors['migrated'], edgecolor = 'black', linewidth = 1.5, linestyle = ':')
                    ax.errorbar(x, t + m_plot, yerr = m_err, fmt = 'none', ecolor = error_colors['migrants'], capsize = 4, linewidth = 1.5)
        
                else:
        
                    t = vals.get('total', 0)
                    b = vals.get('baseline', 0)
                    m = vals.get('migrants', 0)
                    b_err = errs.get('baseline', 0)
                    m_err = errs.get('migrants', 0)
        
                    ax.bar(x, t, width, facecolor = 'none', edgecolor = 'black', linewidth = 2)
                    ax.bar(x, b, width, color = colors['baseline'], edgecolor = 'black', linewidth = 1.5, linestyle = ':')
                    ax.bar(x, m, width, bottom = b, color = colors['migrants'], edgecolor = 'black', linewidth = 1.5, linestyle = ':')
                    ax.errorbar(x + err_shift, b, yerr = b_err, fmt = 'none', ecolor = error_colors['baseline'], capsize = 4, linewidth = 2)
                    ax.errorbar(x, b + m, yerr = m_err, fmt = 'none', ecolor = error_colors['migrants'], capsize = 4, linewidth = 1.5)

        if idx == len(variables) - 1 and layer == 'Hypolimnion':
            ax.set_xticks(x_base)
            ax.set_xticklabels(['Midnight', 'Sunrise'], fontsize=14)
            ax.tick_params(axis = 'x', pad = 14)
        else:
            ax.set_xticks([])

    for i in range(2):
        outer_ax.plot(
            [0.06, 0.97],
            [0.69 - i*0.32 - 0.045, 0.69 - i*0.285 - 0.045],
            transform = outer_ax.transAxes,
            linestyle = '--',
            color = 'gray',
            linewidth = 0.8
        )

handles = [
    Patch(facecolor=colors['baseline'], edgecolor = 'black', linewidth = 1.5, linestyle = ':', label = 'Pre-existing (± SE)'),
    Patch(facecolor = colors['migrants'], edgecolor = 'black', linewidth = 1.5, linestyle = ':', label = 'Observed Redistributed Loss (± SE)'),
    Patch(facecolor = colors['migrated'], edgecolor = 'black', linewidth = 1.5, linestyle = ':', label = 'Observed Redistributed Gain (± SE)'),
    Patch(facecolor = 'none', edgecolor = 'black', linewidth = 2, label = 'Observed Mean Total'),
    Patch(facecolor = colors['residual'], edgecolor = 'black', linewidth = 1.5, linestyle = ':', label = 'Residual (Observed mean total - Redistributed Gain - Pre-exisiting)')
]

labels = [
    'Pre-existing (± SE)',
    'Observed Gain from DVM (± SE)',
    'Observed Loss from DVM (± SE)',
    'Mean total at specific sampling period',
    'Residual/ Remainder\n(Mean total - Gain - Pre-exisiting)',
]

fig.legend(handles, labels, handler_map = {tuple: HandlerTuple(ndivide = None, pad = 0.0)}, loc = 'lower center', ncol = 2, frameon = False, fontsize=12)

plt.subplots_adjust(hspace = 0.10, bottom = 0.085, top = 0.95)
plt.show()