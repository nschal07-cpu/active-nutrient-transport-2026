import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from pathlib import Path


#########################################################################################################################
FILE_PATH = Path(__file__).resolve().parent / "supporting_data.xlsx"

df = pd.read_excel(FILE_PATH)

df_copy = df.copy()

##########################################################################################################################


df_copy['layer'] = df_copy['layer'].replace({'EPI': 'Epilimnion', 'META': 'Metalimnion', 'HYPO': 'Hypolimnion'})

df_copy['time'] = pd.to_datetime(df_copy['time'].astype(str), format ='%H:%M:%S')

df_copy['real_time_shifted'] = pd.to_datetime(df_copy['real_time_CEST'].astype(str),format ='%H:%M:%S')

df_copy.loc[df_copy['real_time_shifted'].dt.hour < 14, 'real_time_shifted'] += pd.Timedelta(days =1)

##################################################################################################################################
time_stats = (df_copy.groupby(['month', 'time'])['real_time_shifted'].agg(time_median='median').reset_index())

time_stats['time_str'] = (time_stats['time'].dt.strftime('%H:%M:%S'))

time_stats['median_str'] = (time_stats['time_median'].dt.strftime('%H:%M'))

time_labels = {'17:00:00': 'Afternoon', '23:00:00': 'Around\nMidnight', '06:00:00': 'Around\nSunrise'}

time_stats['time_period'] = (time_stats['time_str'].map(time_labels))

time_stats['time_label'] = time_stats.apply(lambda row: f"{row['time_period']}\n({row['median_str']})", axis = 1)

df_copy = df_copy.merge(time_stats[['month', 'time', 'time_period', 'time_label']], on = ['month', 'time'], how = 'left')

##################################################################################################################################
months_to_plot = ['August', 'September', 'November']

variables = [
    ("total_biomass_mg_m2",
     "Zooplankton biomass\n(mg m$^{-2}$)"),

    ("TC_mg_m2",
     "Carbon content (C)\n(mg m$^{-2}$)"),

    ("TN_mg_m2",
     "Nitrogen content (N)\n(mg m$^{-2}$)"),

    ("TP_mg_m2",
     "Phosphorus content (P)\n(mg m$^{-2}$)")
]

ylims = {"total_biomass_mg_m2": (0, 1600), "TC_mg_m2": (0, 800), "TN_mg_m2": (0, 150), "TP_mg_m2": (0, 25)}

ylocator = {"total_biomass_mg_m2": 300, "TC_mg_m2": 200, "TN_mg_m2": 50, "TP_mg_m2": 5}

summary_rows = []

########################################################################################
fig, axs = plt.subplots(nrows = 4, ncols = 3, figsize = (14, 16), sharey = 'row')
 
time_order = ['Afternoon', 'Around\nMidnight', 'Around\nSunrise']

for col, month in enumerate(months_to_plot):
    df_month = (df_copy[df_copy['month'] == month].copy())

    label_map = (df_month[['time_period', 'time_label']].set_index('time_period')['time_label'].to_dict())

    for row, (var, ylabel) in enumerate(variables):
        ax = axs[row, col]

        df_var = (df_month.dropna(subset = [var]).copy())

        df_var[var] = pd.to_numeric(df_var[var], errors = 'coerce')

        df_sum = (df_var.groupby(['replicate', 'time_period'])[var].sum().reset_index())

        df_mean = (df_sum.groupby('time_period')[var].agg(['mean', 'std']).reset_index())

        df_mean['time_period'] = pd.Categorical(df_mean['time_period'], categories = time_order, ordered = True)

        df_mean = df_mean.sort_values('time_period')

        df_mean['display_label'] = (df_mean['time_period'].map(label_map))
        
        for _, r in df_mean.iterrows():
            summary_rows.append({"Month": month, "Variable": var, "Time": r['time_period'], "Mean": r['mean'], "SD": r['std']})

        ax.bar(df_mean['display_label'], df_mean['mean'], yerr = df_mean['std'], color = '#56B4E9', edgecolor = 'black', capsize = 5)

        ax.set_ylim(ylims[var])

        ax.yaxis.set_major_locator(MultipleLocator(ylocator[var]))

        ax.tick_params(axis = 'x', labelsize = 14)

        ax.tick_params(axis = 'y', labelsize = 12)

        if col == 0:
            ax.set_ylabel(ylabel, fontsize = 14)

        if row == 0:
            ax.set_title(month, fontsize = 16, fontweight = 'bold')
            
        summary_df = pd.DataFrame(summary_rows)

for row in range(len(variables) - 1):
    for col in range(len(months_to_plot)):
        axs[row, col].tick_params(axis = 'x', labelbottom = False, bottom = True, length = 4)

plt.tight_layout()
plt.show()