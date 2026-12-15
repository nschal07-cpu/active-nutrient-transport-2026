import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mtick

from pathlib import Path

FILE_PATH = Path(__file__).resolve().parent / "supporting_data.xlsx"

df = pd.read_excel(FILE_PATH)

###################################################################################################################################################################
months = ['August', 'September', 'November']

main_taxa = ['Calanoida', 'Cyclopoida', 'Daphniidae', 'Leptodoridae']

plot_taxa = main_taxa + ['Others']

color_map = {'Calanoida': '#D55E00', 'Cyclopoida': '#E69F00', 'Daphniidae': '#337538', 'Leptodoridae': 'lightgray', 'Others': 'black'}

thermocline_depth = {'August': 10, 'September': 10, 'November': 30}

periods = ['Afternoon', 'Night']

###################################################################################################################################################################
df_copy = df.copy()

df_copy['month'] = df_copy['object_date'].dt.month_name()

time_parsed = pd.to_datetime(df_copy['object_time'].astype(str).str[-8:], format='%H:%M:%S', errors='coerce')

df_copy['hour'] = (time_parsed.dt.hour + time_parsed.dt.minute / 60)

df_copy.loc[(df_copy['hour'] >= 14) & (df_copy['hour'] < 18), 'period'] = 'Afternoon'

df_copy.loc[(df_copy['hour'] >= 21) & (df_copy['hour'] < 24), 'period'] = 'Night'

df_copy['individual_m2'] = (pd.to_numeric(df_copy['acq_sub_part'], errors='coerce') / pd.to_numeric(df_copy['sample_net_surf'], errors='coerce'))

#######################################################################################################################################################################
df_whole = df_copy.loc[(df_copy['object_depth_min'] >= 0) & (df_copy['object_depth_max'] <= 100) & (df_copy['object_depth_min'] < df_copy['object_depth_max'])].copy()

df_copy['boundary'] = df_copy['month'].map(thermocline_depth)

df_epi = df_copy.loc[(df_copy['object_depth_min'] >= 0) & (df_copy['object_depth_max'] <= df_copy['boundary']) & (df_copy['object_depth_min'] < df_copy['object_depth_max'])].copy()

#######################################################################################################################################################################
datasets = {'Whole water column': df_whole, 'Epilimnion': df_epi}

proportions = {}

expected_index = pd.MultiIndex.from_product([months, periods], names = ['month', 'period'])

for dataset_name, data in datasets.items():
    event_taxa = (
        data.groupby(
            [
                'object_date',
                'object_time',
                'month',
                'period',
                'object_annotation_category'
            ],
            as_index = False
        )['individual_m2']
        .sum()
    )

    event_pivot = event_taxa.pivot_table(
        index = [
            'object_date',
            'object_time',
            'month',
            'period'
        ],
        columns = 'object_annotation_category',
        values = 'individual_m2',
        aggfunc = 'sum',
        fill_value = 0
    )

    event_pivot = event_pivot.reindex(columns = plot_taxa, fill_value = 0)

    monthly_mean = (event_pivot.groupby(level = ['month', 'period']).mean())

    monthly_mean = monthly_mean.reindex(expected_index)

    prop = monthly_mean.div(monthly_mean.sum(axis = 1).replace(0, np.nan), axis = 0)

    proportions[dataset_name] = prop

#######################################################################################################################################################################
fig, axes = plt.subplots(1, 2, figsize = (15, 7),sharey = True)

panel_settings = [('Whole water column', '(A)', 'Entire water column'),('Epilimnion', '(B)', 'Epilimnion')]

x_positions = np.array([0, 1, 3, 4, 6, 7])

x_labels = ['Afternoon', 'Night', 'Afternoon', 'Night', 'Afternoon', 'Night']

for ax, (dataset_name, panel_letter, panel_title) in zip(axes, panel_settings):
    prop = proportions[dataset_name]
    bottom = np.zeros(len(x_positions))

    for object_annotation_category in plot_taxa:
        values = np.array(
            [
                prop.loc[(month, period), object_annotation_category]
                for month in months
                for period in periods
            ],
            dtype = float
        )

        ax.bar(x_positions, values, bottom = bottom, color = color_map[object_annotation_category], edgecolor = 'black', linewidth = 0.7, width = 0.75)
        bottom += np.nan_to_num(values, nan = 0.0)

    ax.set_title(f'{panel_letter}   {panel_title}', fontsize = 15, fontweight = 'bold',pad = 25)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels, fontsize = 11, rotation = 45, ha = 'right')
    month_centers = [0.5, 3.5, 6.5]

    for center, month in zip(month_centers, months): ax.text(center, -0.23, month, transform = ax.get_xaxis_transform(), ha = 'center', fontsize = 13, fontweight = 'bold')

    for separator in [2, 5]: ax.axvline(separator, color = 'lightgray', linestyle = ':', linewidth = 1)

    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1))
    ax.tick_params(axis = 'y', labelsize = 14)
    ax.tick_params(axis = 'x', labelsize = 12)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    ax.set_xlim(-0.7, 7.7)

axes[0].set_ylabel('Proportion of different zooplankton taxa (%)', fontsize = 15)

legend_labels = {
    'Calanoida': 'Calanoid',
    'Cyclopoida': 'Cyclopoid',
    'Daphniidae': 'Daphnia',
    'Leptodoridae': 'Leptodora',
    'Others': 'Others'
}

legend_handles = [
    mpatches.Patch(
        facecolor=color_map[object_annotation_category],
        edgecolor='black',
        label=legend_labels[object_annotation_category]
    )
    for object_annotation_category in plot_taxa
]

fig.legend(handles = legend_handles, loc = 'lower center', bbox_to_anchor = (0.5, -0.02), ncol = 5, frameon = False, fontsize = 14)

plt.tight_layout()

plt.show()