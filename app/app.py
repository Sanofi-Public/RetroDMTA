import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt
from natsort import natsorted
from glob import glob
import os

from page import exploitation, exploration, ee, eda, tmaps, interactive_tmaps

sns.set_theme(context='paper', style='ticks')
plt.rcParams.update({
    'axes.titlesize': 12,           # Title font size
    'axes.labelsize': 10,           # Axis label font size
    'xtick.labelsize': 10,          # X-axis tick label font size
    'ytick.labelsize': 10,          # Y-axis tick label font size
    'legend.fontsize': 8,           # Legend font size
    'lines.linewidth': 1,           # Line width
    'lines.markersize': 8,          # Marker size
    'axes.grid': False,             # Show grid
})

def get_available_suffixes(base_path, dataset):
    """Get available suffixes for a dataset from experiments folder."""
    experiment_dirs = glob(os.path.join(base_path, 'experiments', f'{dataset}-*'))
    suffixes = []
    for exp_dir in experiment_dirs:
        dir_name = os.path.basename(exp_dir)
        if dir_name.startswith(f'{dataset}-'):
            suffix = dir_name[len(dataset)+1:]
            suffixes.append(suffix)
    return natsorted(suffixes)


def main():

    st.set_page_config('Visualization App', layout="wide")

    base_path = f".."

    dataset = st.sidebar.selectbox(
        label = 'Dataset',
        options = natsorted([path.split('/')[-1] for path in glob(os.path.join(base_path, 'data/*')) if 'raw' not in path and 'common' not in path])
        )

    # Get available suffixes for the selected dataset
    available_suffixes = get_available_suffixes(base_path, dataset)
    
    if available_suffixes:
        suffix_options = ['(none)'] + available_suffixes
        selected_suffix = st.sidebar.selectbox(
            label = 'Experiment Suffix',
            options = suffix_options,
            index = 0
        )
        suffix = None if selected_suffix == '(none)' else selected_suffix
    else:
        suffix = None

    tab = st.sidebar.radio(
        label = "**Tab**", 
        options = [
            'Exploratory Data Analysis', 
            'Exploitation', 
            'Exploration', 
            'Exploitation / Exploration trade-off', 
            'TMAPs', 
            'Interactive TMAP', 
            ]
            )

    if tab == 'Exploratory Data Analysis':
        eda.show(base_path, dataset, suffix)
    elif tab == 'Exploitation':
        exploitation.show(base_path, dataset, suffix)
    elif tab == 'Exploration':
        exploration.show(base_path, dataset, suffix)
    elif tab == 'Exploitation / Exploration trade-off':
        ee.show(base_path, dataset, suffix)
    elif tab == 'TMAPs':
        tmaps.show(base_path, dataset, suffix)
    elif tab == 'Interactive TMAP':
        interactive_tmaps.show(base_path, dataset, suffix)

if __name__ == "__main__":
    main()