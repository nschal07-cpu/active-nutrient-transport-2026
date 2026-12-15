import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

from pathlib import Path

FILE_PATH = Path(__file__).resolve().parent / "data.xlsx"

df = pd.read_excel(FILE_PATH, sheet_name='zoo_biomass_nutrients')

df_copy = df.copy()

#################################################################################################################
df_copy['layer'] = df_copy['layer'].replace({'EPI': 'Epilimnion', 'META': 'Metalimnion', 'HYPO': 'Hypolimnion'})

df_copy['time'] = pd.to_datetime(df_copy['time'].astype(str),format = '%H:%M:%S')

df_copy['real_time_shifted'] = pd.to_datetime(df_copy['real_time_CEST'].astype(str), format = '%H:%M:%S')

df_copy.loc[df_copy['real_time_shifted'].dt.hour < 14, 'real_time_shifted'] += pd.Timedelta(days=1)

time_stats = (
    df_copy
    .groupby(['month', 'time'])['real_time_shifted']
    .agg(
        time_median = 'median',
        time_min = 'min',
        time_max = 'max'
    )
    .reset_index()
)

time_stats['time_str'] = (time_stats['time'].dt.strftime('%H:%M:%S'))

time_categories = {'17:00:00': 'Afternoon', '23:00:00': 'Midnight', '06:00:00': 'Around Sunrise'}

time_stats['time_category'] = (time_stats['time_str'].map(time_categories))

df_copy = df_copy.merge(
    time_stats[
        ['month', 'time', 'time_category']
    ],
    on = ['month', 'time'],
    how = 'left'
)

time_order = ['Afternoon', 'Midnight', 'Around Sunrise']

###################################################################################################
variables = [
    (
        "total_biomass_mg_m2",
        "Mean zooplankton biomass\n(mg m$^{-2}$)"
    ),
    (
        "TC_mg_m2",
        "Mean carbon content (C)\n(mg m$^{-2}$)"
    ),
    (
        "TN_mg_m2",
        "Mean nitrogen content (N)\n(mg m$^{-2}$)"
    ),
    (
        "TP_mg_m2",
        "Mean phosphorus content (P)\n(mg m$^{-2}$)"
    )
]

layers = ['Epilimnion', 'Metalimnion', 'Hypolimnion']

layer_styles = {
    'Epilimnion': {
        'marker': 'o',
        'color': '#56B4E9'
    },
    'Metalimnion': {
        'marker': 's',
        'color': '#E69F00'
    },
    'Hypolimnion': {
        'marker': '^',
        'color': '#D55E00'
    }
}

ylims = {
    "total_biomass_mg_m2": (0, 1000),
    "TC_mg_m2": (0, 500),
    "TN_mg_m2": (0, 100),
    "TP_mg_m2": (0, 15)
}

ylocator = {
    "total_biomass_mg_m2": 200,
    "TC_mg_m2": 100,
    "TN_mg_m2": 20,
    "TP_mg_m2": 3
}

####################################################################################################################
fig, axs = plt.subplots(nrows = len(variables), ncols = len(layers), figsize = (10, 15), sharex = True)

for row, (var, ylabel) in enumerate(variables):

    for col, layer in enumerate(layers):
        ax = axs[row, col]

        df_layer = (df_copy[df_copy['layer'] == layer].dropna(subset=[var]).copy())

        df_layer[var] = pd.to_numeric(df_layer[var],errors='coerce')

        df_mean = (df_layer.groupby('time_category')[var].agg(['mean', 'std', 'count']).reset_index())

        df_mean['se'] = (df_mean['std']/ np.sqrt(df_mean['count']))
        
        df_mean['time_category'] = pd.Categorical(df_mean['time_category'], categories =time_order, ordered = True)

        df_mean = (df_mean.sort_values('time_category'))

        x = np.arange(len(time_order))

        ax.scatter(
            x,
            df_mean['mean'],
            s = 90,
            marker = layer_styles[layer]['marker'],
            facecolor = layer_styles[layer]['color'],
            edgecolor = 'black',
            linewidth = 0.8,
            zorder = 4
        )

        ax.errorbar(
            x,
            df_mean['mean'],
            yerr = df_mean['se'],
            fmt = 'none',
            ecolor = 'black',
            elinewidth = 1.5,
            capsize = 4,
            zorder = 3
        )

        ax.set_ylim(ylims[var])
        
        ax.yaxis.set_major_locator(MultipleLocator(ylocator[var]))
        
        ax.tick_params(axis = 'both', labelsize = 11)
        
        if col == 0:
            ax.tick_params(axis = 'y', left = True, labelleft = True)
        
            ax.set_ylabel(ylabel, fontsize = 14)
        
            ax.yaxis.set_label_coords(-0.25, 0.5)
        
        else:
            ax.tick_params(axis = 'y', left = True, labelleft=False)
        
        if row == 0:
            ax.set_title(layer, fontsize = 16, fontweight = 'bold')
        
        ax.set_xticks(x)
        
        if row == len(variables) - 1:
            ax.set_xticklabels(
                [
                    'Afternoon',
                    'Midnight',
                    'Around\nSunrise'
                ],
                fontsize = 12
            )
        else:
            ax.set_xticklabels([])

plt.tight_layout(rect=[0, 0.05, 1, 1])

plt.show()