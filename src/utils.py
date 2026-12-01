import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LinearSegmentedColormap
from tqdm import tqdm
from collections import Counter
import plotly.graph_objects as go
import plotly.express as px
from scipy import stats
from statsmodels.tsa.arima.model import ARIMA
import re
from pathlib import Path
from textwrap import dedent
import nibabel as nib
from nilearn import datasets
from skimage import measure


def parse_properties(s, feature_names):
    """
    Parse a comma-separated string of numeric properties into a NumPy array.

    Parameters
    ----------
    s : str
        A string containing comma-separated numeric values.
    feature_names : list
        List of feature names to determine expected output length.

    Returns
    -------
    np.ndarray
        Array of floats parsed from the string, or NaNs if parsing fails.
    """
    try:
        return np.array(list(map(float, s.split(","))))
    except Exception:
        return np.full(len(feature_names), np.nan)


def enrich_dataframe(df_concatenated, feature_names, output_path="data/reddit_hyperlinks_full.parquet"):
    """
    Parse the 'PROPERTIES' column, expand it into individual columns,
    merge them with the original DataFrame, and save the result.

    Parameters
    ----------
    df_concatenated : pd.DataFrame
        The input DataFrame with a 'PROPERTIES' column.
    feature_names : list
        List of new column names for the parsed values.
    output_path : str, optional
        Path to save the resulting DataFrame (default: Parquet file).

    Returns
    -------
    pd.DataFrame
        The enriched DataFrame containing expanded properties.
    """
    # --- Parse the PROPERTIES column ---
    props = df_concatenated["PROPERTIES"].apply(lambda s: parse_properties(s, feature_names))
    props_df = pd.DataFrame(props.tolist(), columns=feature_names)

    # --- Merge parsed features and drop the original column ---
    df_full = pd.concat(
        [df_concatenated.drop(columns=["PROPERTIES"]).reset_index(drop=True),
         props_df.reset_index(drop=True)],
        axis=1
    )

    # --- Save the enriched dataframe ---
    if output_path.endswith(".parquet"):
        df_full.to_parquet(output_path, index=False)
    elif output_path.endswith(".csv"):
        df_full.to_csv(output_path, index=False)
    else:
        raise ValueError("Output file must be .parquet or .csv")

    print("Final dataframe shape:", df_full.shape)
    return df_full



def filter_dominant_categories(
    df,
    name_col="Name_clean",
    category_col="Category1",
    count_col="category_count",
    diff_threshold=2,
    dominant_col_name="Dominant_Category",
    verbose=True
):
    """
    Keep only the dominant category for each unique name if its count is at least
    `diff_threshold` higher than the second most frequent one. Otherwise, discard
    the entire name group.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing category counts.
    name_col : str, optional
        Column name for subreddit (or entity) identifier.
    category_col : str, optional
        Column name for the original category.
    count_col : str, optional
        Column name for the category count.
    diff_threshold : int, optional
        Minimum difference between the top two category counts to keep the top one.
    dominant_col_name : str, optional
        Name of the column for the selected dominant category in the output.
    verbose : bool, optional
        If True, prints a summary after filtering.

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame containing one dominant category per name,
        with the column renamed to `dominant_col_name`.
    """

    def _filter_group(group):
        # Sort by count descending
        group_sorted = group.sort_values(by=count_col, ascending=False)

        # If only one category exists, keep it
        if len(group_sorted) == 1:
            return group_sorted

        # Get top two category counts
        top_count = group_sorted.iloc[0][count_col]
        second_count = group_sorted.iloc[1][count_col]

        # Keep only if the top count is significantly higher
        if top_count - second_count >= diff_threshold:
            return group_sorted.iloc[[0]]
        else:
            return pd.DataFrame()  # discard entire group

    #Apply filtering per group (future-proof with include_groups=False)
    df_filtered = (
        df.groupby(name_col, group_keys=False)
          .apply(_filter_group)
          .reset_index(drop=True)
    )
    # Alternative (pandas >= 2.5.0):
    # df_filtered = (
    #     df.groupby(name_col, group_keys=False, include_groups=False)
    #     .apply(_filter_group)
    #     .reset_index(drop=True)
    # )

    # Rename the category column to indicate it's the dominant one
    df_filtered = df_filtered.rename(columns={category_col: dominant_col_name})

    if verbose:
        total_subreddits = df[name_col].nunique()
        kept_subreddits = df_filtered[name_col].nunique()
        dropped_subreddits = total_subreddits - kept_subreddits
        print(f" Dominant category filtering complete:")
        print(f"   - Total subreddits: {total_subreddits}")
        print(f"   - Kept: {kept_subreddits} ({kept_subreddits/total_subreddits:.1%})")
        print(f"   - Dropped: {dropped_subreddits} ({dropped_subreddits/total_subreddits:.1%})")
        print(f"   - Output column renamed to: '{dominant_col_name}'")

    return df_filtered




def plot_sentiment_flow_heatmap(sentiment_by_pair: pd.DataFrame,
                                positive_col: str = 'Positive %',
                                figsize=(16, 12),
                                vmin=40,
                                vmax=100):
    """
    Plot a heatmap showing sentiment flow between Reddit categories.

    Parameters
    ----------
    sentiment_by_pair : pd.DataFrame
        DataFrame indexed by (source_category, target_category) or with
        MultiIndex columns, containing a column with positive sentiment percentages.
    positive_col : str, optional
        Name of the column in sentiment_by_pair representing positive sentiment percentage.
    figsize : tuple, optional
        Figure size of the plot.
    vmin, vmax : int, optional
        Min and max values for the heatmap color scale.

    Returns
    -------
    None
        Displays the heatmap plot.
    """

    # Copy & prepare data
    data = sentiment_by_pair.copy()
    data['Positive_ratio'] = data[positive_col]

    # Pivot to wide format for heatmap
    heatmap_data = data['Positive_ratio'].unstack()

    # Mask missing or zero values
    mask = heatmap_data.isna() | (heatmap_data == 0)

    # Custom smooth colormap: red -> yellow -> green
    custom_cmap = LinearSegmentedColormap.from_list(
        "custom_RdYlGn", ["#d73027", "#fee08b", "#1a9850"], N=256
    )

    # Plot setup
    plt.figure(figsize=figsize)
    sns.set_theme(style="white")

    ax = sns.heatmap(
        heatmap_data,
        cmap=custom_cmap,
        annot=True,
        fmt=".1f",
        linewidths=0.4,
        linecolor="white",
        mask=mask,
        cbar_kws={'label': 'Positive Sentiment (%)'},
        vmin=vmin,
        vmax=vmax,
        square=True,
    )

    # Styling
    plt.title(
        "Sentiment Flow Between Reddit Categories\n(Green = Mostly Positive, Red = Mostly Negative)",
        fontsize=18,
        pad=30,
        weight='bold'
    )
    plt.xlabel('Target Category', fontsize=13)
    plt.ylabel('Source Category', fontsize=13)
    plt.xticks(rotation=45, ha='right', fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    plt.gca().set_facecolor('#e5e5e5')  # background color for masked cells

    # Grid styling
    for _, spine in ax.spines.items():
        spine.set_visible(True)
        spine.set_linewidth(1.2)
        spine.set_color('#dddddd')

    plt.tight_layout()
    plt.show()



def plot_category_counts(df: pd.DataFrame,
                         category_col: str = "Category1",
                         top_n: int = None,
                         figsize=(12, 6),
                         title: str = "Category Counts",
                         xlabel: str = "Category",
                         ylabel: str = "Count"):
    counts = df[category_col].value_counts()
    if top_n is not None:
        counts = counts.head(top_n)

    plt.figure(figsize=figsize)

    # Create a DataFrame for seaborn to handle properly
    plot_data = counts.reset_index()
    plot_data.columns = [category_col, 'count']

    # Use color directly without palette, or map a colormap if you want
    sns.barplot(x=category_col, y='count', data=plot_data, color="steelblue")

    plt.title(title, fontsize=16)
    plt.xlabel(xlabel, fontsize=14)
    plt.ylabel(ylabel, fontsize=14)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()
    
    
def compute_sentiment_stats(df: pd.DataFrame,
                            category_col: str,
                            sentiment_col: str = 'LINK_SENTIMENT') -> pd.DataFrame:
    """
    Compute sentiment counts and percentages grouped by a category column.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the data.
    category_col : str
        Name of the category column to group by (e.g., 'Category1_SOURCE' or 'Category1_TARGET').
    sentiment_col : str, optional
        Name of the sentiment column containing sentiment labels (default 'LINK_SENTIMENT').

    Returns
    -------
    pd.DataFrame
        DataFrame indexed by category_col with columns:
        - counts of each sentiment label
        - 'Total' counts per category
        - 'Positive %' percentage of positive sentiment (sentiment == 1)
        - 'Negative %' percentage of negative sentiment (sentiment == -1)
    """
    # Group by category and sentiment, count occurrences
    sentiment_counts = df.groupby(category_col)[sentiment_col].value_counts().unstack(fill_value=0)

    # Total counts per category
    sentiment_counts['Total'] = sentiment_counts.sum(axis=1)

    # Calculate positive and negative percentages safely
    sentiment_counts['Positive %'] = (sentiment_counts.get(1, 0) / sentiment_counts['Total']) * 100
    sentiment_counts['Negative %'] = (sentiment_counts.get(-1, 0) / sentiment_counts['Total']) * 100

    # Optional: sort by Positive % descending
    sentiment_counts = sentiment_counts.sort_values('Positive %', ascending=False)

    return sentiment_counts



def plot_sentiment_comparison(stats_df: pd.DataFrame,
                              title: str = "Positive vs Negative Sentiment by Category",
                              top_n: int = 20,
                              figsize=(14, 7),
                              category_label: str = "Category"):
    """
    Plot a grouped bar chart comparing Positive % and Negative % sentiment by category.

    Parameters
    ----------
    stats_df : pd.DataFrame
        DataFrame with 'Positive %' and 'Negative %' columns.
    title : str, optional
        Plot title.
    top_n : int, optional
        Number of top categories (by Positive %) to plot.
    figsize : tuple, optional
        Figure size.
    category_label : str, optional
        Label for x-axis.

    Returns
    -------
    None
    """
    # Select top_n categories by Positive %
    plot_data = stats_df.head(top_n).reset_index()

    # Melt to long format for seaborn grouped barplot
    df_melt = plot_data.melt(id_vars=plot_data.columns[0], 
                             value_vars=['Positive %', 'Negative %'], 
                             var_name='Sentiment', 
                             value_name='Percentage')

    plt.figure(figsize=figsize)
    palette = {'Positive %': 'seagreen', 'Negative %': 'indianred'}

    sns.barplot(
        data=df_melt,
        x=plot_data.columns[0],
        y='Percentage',
        hue='Sentiment',
        palette=palette
    )

    plt.title(title, fontsize=18)
    plt.xlabel(category_label, fontsize=14)
    plt.ylabel('Sentiment Percentage (%)', fontsize=14)
    plt.ylim(0, 100)
    plt.xticks(rotation=45, ha='right')
    plt.legend(title='Sentiment')
    plt.tight_layout()
    plt.show()



def analyze_subreddit_bin_continuity(df_merged: pd.DataFrame,
                                     subreddit_name: str,
                                     bin_sizes: list,
                                     bin_labels: list,
                                    ):
    """
    Analyze the continuity of activity for a specific subreddit across different bin sizes.

    Parameters
    ----------
    df_merged : pd.DataFrame
        DataFrame containing hyperlink data with 'TIMESTAMP', 'SOURCE_SUBREDDIT', 'TARGET_SUBREDDIT'.
    subreddit_name : str
        Name of the subreddit to analyze.
    bin_sizes : list
        List of bin size frequencies (e.g., ['6h', '12h', '1D']).
    bin_labels : list
        List of corresponding labels for bin sizes (e.g., ['6 hours', '12 hours', '1 day']).
    plot_results : bool, optional
        Whether to plot the suitability of each bin size (default True).

    Returns
    -------
    None
        Prints concise analysis results and optionally plots suitability.
    """
    # Get global min and max TIMESTAMP
    global_min_ts = df_merged['TIMESTAMP'].min()
    global_max_ts = df_merged['TIMESTAMP'].max()
    print(f"Global TIMESTAMP range: {global_min_ts} to {global_max_ts}")

    # Filter hyperlinks for the specified subreddit (source or target)
    sub_df = df_merged[(df_merged['SOURCE_SUBREDDIT'] == subreddit_name) | 
                       (df_merged['TARGET_SUBREDDIT'] == subreddit_name)].copy()
    print(f"Number of hyperlinks for '{subreddit_name}': {len(sub_df)}")

    if sub_df.empty:
        print(f"No hyperlinks found for '{subreddit_name}'.")
        return

    # Set TIMESTAMP as index
    sub_df = sub_df.set_index('TIMESTAMP')
    
    suitability = []
    for freq, label in zip(bin_sizes, bin_labels):
        # Calculate total bins in global range
        dummy_series = pd.Series(index=pd.date_range(start=global_min_ts, end=global_max_ts, freq=freq))
        total_global_bins = len(dummy_series)
        
        # Resample by freq, count hyperlinks per bin
        binned_counts = sub_df.resample(freq).size()
        
        # Check for empty bins (count == 0)
        empty_bins = (binned_counts == 0).sum()
        total_bins = len(binned_counts)
        non_empty_bins = total_bins - empty_bins
        
        is_continuous = empty_bins == 0
        status = "continuous" if is_continuous else "not continuous"
        print(f"{label}: {non_empty_bins}/{total_bins} filled ({status})")
        
        suitability.append((label, is_continuous))
    


def get_continuous_subreddits_with_categories(df_merged: pd.DataFrame,
                                             reference_subreddit: str = 'circlebroke2',
                                             freq: str = '1ME'):
    """
    Identify subreddits with continuous monthly activity and extract their categories.

    Parameters
    ----------
    df_merged : pd.DataFrame
        DataFrame containing hyperlink data with 'TIMESTAMP', 'SOURCE_SUBREDDIT', 'TARGET_SUBREDDIT', 'Category1_SOURCE', 'Category1_TARGET'.
    reference_subreddit : str, optional
        Name of the subreddit to use as reference for time range (default 'circlebroke2').
    freq : str, optional
        Frequency for binning (default '1ME' for month-end).

    Returns
    -------
    dict
        Dictionary with subreddit names as keys and list of categories as values.
    """
    # Get time range from reference subreddit
    try:
        ref_df = df_merged[(df_merged['SOURCE_SUBREDDIT'] == reference_subreddit) | 
                           (df_merged['TARGET_SUBREDDIT'] == reference_subreddit)].copy()
        min_ts = ref_df['TIMESTAMP'].min()
        max_ts = ref_df['TIMESTAMP'].max()
    except (KeyError, ValueError):
        min_ts = df_merged['TIMESTAMP'].min()
        max_ts = df_merged['TIMESTAMP'].max()

    # Get unique subreddits
    unique_subs = set(df_merged['SOURCE_SUBREDDIT']).union(set(df_merged['TARGET_SUBREDDIT']))

    # Create bins
    bins = pd.date_range(start=min_ts, end=max_ts, freq=freq)
    total_bins = len(bins) - 1

    continuous_subs = []
    for sub in unique_subs:
        sub_df = df_merged[(df_merged['SOURCE_SUBREDDIT'] == sub) | 
                           (df_merged['TARGET_SUBREDDIT'] == sub)].copy()
        if sub_df.empty:
            continue
        sub_df['bin'] = pd.cut(sub_df['TIMESTAMP'], bins=bins, include_lowest=True)
        filled_bins = sub_df['bin'].nunique()
        if filled_bins == total_bins:
            continuous_subs.append(sub)

    # Save continuous subreddits to CSV
    import os
    if not os.path.exists('data'):
        os.makedirs('data')
    pd.DataFrame({'subreddit': continuous_subs}).to_csv('data/continuous_subreddits.csv', index=False)

    # Get categories
    subreddit_categories = {}
    for sub in continuous_subs:
        cats = set()
        source_df = df_merged[df_merged['SOURCE_SUBREDDIT'] == sub]
        if not source_df.empty:
            cats.update(source_df['Category1_SOURCE'].unique())
        target_df = df_merged[df_merged['TARGET_SUBREDDIT'] == sub]
        if not target_df.empty:
            cats.update(target_df['Category1_TARGET'].unique())
        subreddit_categories[sub] = [cat for cat in cats if pd.notna(cat)]

    # Collect category counts
    cat_counts = Counter()
    for cats in subreddit_categories.values():
        for cat in cats:
            cat_counts[cat] += 1

    # Plot barplot of subreddits per category
    categories = list(cat_counts.keys())
    counts = list(cat_counts.values())

    plt.figure(figsize=(12, 6))
    plt.bar(categories, counts, color='skyblue')
    plt.xlabel('Category')
    plt.ylabel('Number of Subreddits')
    plt.title('Number of Continuous Subreddits per Category')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

    return subreddit_categories


def plot_time_series_top_subreddits(df_merged: pd.DataFrame,
                                   continuous_subreddits_csv: str,
                                   n: int = 1,
                                   plot_uncertainty: bool = True):
    """
    Plot monthly time series for the top_n continuous subreddits based on 6 selected LIWC features in a 2x3 grid.

    Parameters
    ----------
    df_merged : pd.DataFrame
        DataFrame containing hyperlink data with TIMESTAMP, SOURCE_SUBREDDIT, TARGET_SUBREDDIT.
    continuous_subreddits_csv : str
        Path to CSV file containing the list of continuous subreddits (column 'subreddit').
    n : int, optional
        Number of top subreddits to plot (default 1).
    plot_uncertainty : bool, optional
        Whether to plot uncertainty bands (std) around the mean (default True).

    Returns
    -------
    None
        Displays the plot.
    """
    # Load continuous subreddits from CSV
    continuous_subreddits_df = pd.read_csv(continuous_subreddits_csv)
    continuous_subreddits = continuous_subreddits_df['subreddit'].tolist()

    # Select top_n subreddits
    top_subreddits = continuous_subreddits[:n]

    # Filter DataFrame
    df_filtered = df_merged[
        df_merged['SOURCE_SUBREDDIT'].isin(top_subreddits) |
        df_merged['TARGET_SUBREDDIT'].isin(top_subreddits)
    ].copy()

    # Create unified SUBREDDIT column
    def get_subreddit(row):
        if row['SOURCE_SUBREDDIT'] in top_subreddits:
            return row['SOURCE_SUBREDDIT']
        if row['TARGET_SUBREDDIT'] in top_subreddits:
            return row['TARGET_SUBREDDIT']
        return None

    df_filtered['SUBREDDIT'] = df_filtered.apply(get_subreddit, axis=1)
    df_plot = df_filtered.dropna(subset=['SUBREDDIT'])

    # Define features
    features = [
        ('LIWC_Affect', 'Emotional Network'),
        ('LIWC_Social', 'Social Cognition Network'),
        ('LIWC_CogMech', 'Cognitive Control Network'),
        ('LIWC_Bio', 'Perceptual/Somatic Network'),
        ('LIWC_Achiev', 'Life/Motivation Network'),
        ('LIWC_Time', 'Abstract Conceptual Network')
    ]

    # Create 2x3 grid
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    plt.style.use('seaborn-v0_8-whitegrid')

    for i, (col, network_name) in enumerate(features):
        ax = axes.flat[i]
        
        for subreddit_name in top_subreddits:
            sub_df = df_plot[df_plot['SUBREDDIT'] == subreddit_name].copy()
            if not sub_df.empty:
                sub_df.set_index('TIMESTAMP', inplace=True)
                monthly_data = sub_df[col].resample('ME').agg(['mean', 'std']).dropna()
                ax.plot(monthly_data.index, monthly_data['mean'], label=subreddit_name, marker='o', linestyle='-', markersize=2)
                if plot_uncertainty:
                    ax.fill_between(monthly_data.index, 
                                   monthly_data['mean'] - monthly_data['std'], 
                                   monthly_data['mean'] + monthly_data['std'], 
                                   alpha=0.3)
        
        ax.set_title(f'{network_name}\n({col})', fontsize=14)
        ax.set_xlabel('Date', fontsize=10)
        ax.set_ylabel(f'Average {col} (with std shading)', fontsize=10)
        
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.3)

    # Add legend
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, title='Subreddit', loc='upper right', bbox_to_anchor=(0.98, 0.98))

    plt.tight_layout(rect=[0, 0, 0.88, 1])
    plt.show()


def plot_category_correlation_heatmap(df_merged: pd.DataFrame,
                                      subreddit_to_category: dict,
                                      liwc_column: str = 'LIWC_Numbers',
                                      output_file: str = "correlation_heatmap_categories.png"):
    """
    Aggregate time series by category and plot correlation heatmap.

    Parameters
    ----------
    df_merged : pd.DataFrame
        DataFrame containing hyperlink data with TIMESTAMP, SOURCE_SUBREDDIT, TARGET_SUBREDDIT.
    subreddit_to_category : dict
        Dictionary mapping subreddit names to categories.
    liwc_column : str, optional
        LIWC column to use for time series (default 'LIWC_Numbers').
    output_file : str, optional
        Output file name for the heatmap.

    Returns
    -------
    None
        Displays and saves the heatmap.
    """
    # Create subreddit time series
    subreddit_timeseries = {}
    for sub_name in subreddit_to_category.keys():
        sub_df = df_merged[
            (df_merged['SOURCE_SUBREDDIT'] == sub_name) |
            (df_merged['TARGET_SUBREDDIT'] == sub_name)
        ].copy()
        if not sub_df.empty:
            sub_df.set_index('TIMESTAMP', inplace=True)
            subreddit_timeseries[sub_name] = sub_df[liwc_column].resample('ME').mean()

    # Combine into DataFrame
    timeseries_df = pd.concat(subreddit_timeseries, axis=1)

    # Aggregate by category
    category_to_subreddits = {}
    for sub, cat in subreddit_to_category.items():
        if cat not in category_to_subreddits:
            category_to_subreddits[cat] = []
        category_to_subreddits[cat].append(sub)

    category_timeseries = {}
    for category, sub_list in category_to_subreddits.items():
        category_timeseries[category] = timeseries_df[sub_list].mean(axis=1)

    category_df = pd.concat(category_timeseries, axis=1)

    # Compute correlation
    correlation_matrix = category_df.corr()

    # Plot heatmap
    plt.style.use('default')
    fig, ax = plt.subplots(figsize=(14, 12))

    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap='coolwarm',
        fmt=".2f",
        linewidths=.5,
        ax=ax
    )

    ax.set_title(f'Correlation Matrix between Categories (based on {liwc_column})', fontsize=16, pad=20)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()

    plt.savefig(output_file, dpi=300)
    print(f"Heatmap saved as {output_file}")
    plt.show()


def plot_category_correlation_heatmap_from_csv(df_merged: pd.DataFrame,
                                               continuous_subreddits_csv: str):
    """
    Load continuous subreddits from CSV, aggregate time series by category for each of 6 LIWC features, compute correlations, and plot 6 heatmaps in a 2x3 grid.

    Parameters
    ----------
    df_merged : pd.DataFrame
        DataFrame containing hyperlink data with TIMESTAMP, SOURCE_SUBREDDIT, TARGET_SUBREDDIT, Category1_SOURCE, Category1_TARGET.
    continuous_subreddits_csv : str
        Path to CSV file containing continuous subreddits (column 'subreddit').

    Returns
    -------
    None
        Displays the 2x3 grid of heatmaps.
    """
    # Load continuous subreddits
    continuous_df = pd.read_csv(continuous_subreddits_csv)
    continuous_subs = continuous_df['subreddit'].tolist()
    
    # Get categories for each subreddit
    subreddit_to_category = {}
    for sub in continuous_subs:
        cats = set()
        source_df = df_merged[df_merged['SOURCE_SUBREDDIT'] == sub]
        if not source_df.empty:
            cats.update(source_df['Category1_SOURCE'].dropna().unique())
        target_df = df_merged[df_merged['TARGET_SUBREDDIT'] == sub]
        if not target_df.empty:
            cats.update(target_df['Category1_TARGET'].dropna().unique())
        if cats:
            subreddit_to_category[sub] = list(cats)[0]  # Take first category if multiple
    
    print(f"Loaded {len(subreddit_to_category)} subreddits with categories.")
    
    # Choose one feature as example: LIWC_Affect (Emotional Network)
    col = 'LIWC_Affect'
    network_name = 'Emotional Network'
    
    # Create single plot
    fig, ax = plt.subplots(figsize=(14, 12))
    plt.style.use('default')
    
    # Create subreddit time series for this feature
    subreddit_timeseries = {}
    for sub_name in subreddit_to_category.keys():
        sub_df = df_merged[
            (df_merged['SOURCE_SUBREDDIT'] == sub_name) |
            (df_merged['TARGET_SUBREDDIT'] == sub_name)
        ].copy()
        if not sub_df.empty:
            sub_df.set_index('TIMESTAMP', inplace=True)
            subreddit_timeseries[sub_name] = sub_df[col].resample('ME').mean()
    
    timeseries_df = pd.concat(subreddit_timeseries, axis=1)
    
    # Aggregate by category
    category_to_subreddits = {}
    for sub, cat in subreddit_to_category.items():
        if cat not in category_to_subreddits:
            category_to_subreddits[cat] = []
        category_to_subreddits[cat].append(sub)
    
    category_timeseries = {}
    for category, sub_list in category_to_subreddits.items():
        category_timeseries[category] = timeseries_df[sub_list].mean(axis=1)
    
    category_df = pd.concat(category_timeseries, axis=1)
    
    # Compute correlation
    correlation_matrix = category_df.corr()
    
    # Plot heatmap
    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap='coolwarm',
        fmt=".2f",
        linewidths=.5,
        ax=ax
    )
    
    ax.set_title(f'Correlation Matrix between Categories\n({network_name} - {col})', fontsize=16, pad=20)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    
    plt.tight_layout()
    plt.show()


def plot_category_time_series_by_category(df_merged: pd.DataFrame,
                                               continuous_subreddits_csv: str,
                                               plot_uncertainty: bool = True):
    """
    Aggregate time series by category for each of 6 LIWC features, compute mean and std per bin,
    and plot time series with uncertainty bands in a 2x3 grid.

    Parameters
    ----------
    df_merged : pd.DataFrame
        DataFrame containing hyperlink data with TIMESTAMP, SOURCE_SUBREDDIT, TARGET_SUBREDDIT, Category1_SOURCE, Category1_TARGET.
    continuous_subreddits_csv : str
        Path to CSV file containing continuous subreddits (column 'subreddit').
    plot_uncertainty : bool, optional
        Whether to plot uncertainty bands (std) around the mean (default True).

    Returns
    -------
    None
        Displays the 2x3 grid of time series plots with uncertainty.
    """
    # Load continuous subreddits
    continuous_df = pd.read_csv(continuous_subreddits_csv)
    continuous_subs = continuous_df['subreddit'].tolist()
    
    # Get categories for each subreddit
    subreddit_to_category = {}
    for sub in continuous_subs:
        cats = set()
        source_df = df_merged[df_merged['SOURCE_SUBREDDIT'] == sub]
        if not source_df.empty:
            cats.update(source_df['Category1_SOURCE'].dropna().unique())
        target_df = df_merged[df_merged['TARGET_SUBREDDIT'] == sub]
        if not target_df.empty:
            cats.update(target_df['Category1_TARGET'].dropna().unique())
        if cats:
            subreddit_to_category[sub] = list(cats)[0]  # Take first category if multiple
    
    print(f"Loaded {len(subreddit_to_category)} subreddits with categories.")
    
    # Define features
    features = [
        ('LIWC_Affect', 'Emotional Network'),
        ('LIWC_Social', 'Social Cognition Network'),
        ('LIWC_CogMech', 'Cognitive Control Network'),
        ('LIWC_Bio', 'Perceptual/Somatic Network'),
        ('LIWC_Achiev', 'Life/Motivation Network'),
        ('LIWC_Time', 'Abstract Conceptual Network')
    ]
    
    # Create 2x3 grid
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    plt.style.use('seaborn-v0_8-whitegrid')
    
    for i, (col, network_name) in enumerate(features):
        ax = axes.flat[i]
        
        # Create subreddit time series for this feature
        subreddit_timeseries = {}
        for sub_name in subreddit_to_category.keys():
            sub_df = df_merged[
                (df_merged['SOURCE_SUBREDDIT'] == sub_name) |
                (df_merged['TARGET_SUBREDDIT'] == sub_name)
            ].copy()
            if not sub_df.empty:
                sub_df.set_index('TIMESTAMP', inplace=True)
                subreddit_timeseries[sub_name] = sub_df[col].resample('ME').mean()
        
        timeseries_df = pd.concat(subreddit_timeseries, axis=1)
        
        # Aggregate by category: mean and std
        category_to_subreddits = {}
        for sub, cat in subreddit_to_category.items():
            if cat not in category_to_subreddits:
                category_to_subreddits[cat] = []
            category_to_subreddits[cat].append(sub)
        
        for category, sub_list in category_to_subreddits.items():
            cat_series = timeseries_df[sub_list].mean(axis=1)
            cat_std = timeseries_df[sub_list].std(axis=1)
            ax.plot(cat_series.index, cat_series, label=category, marker='o', linestyle='-', markersize=2)
            if plot_uncertainty:
                ax.fill_between(cat_series.index, 
                               cat_series - cat_std, 
                               cat_series + cat_std, 
                               alpha=0.3)
        
        ax.set_title(f'{network_name}\n({col})', fontsize=14)
        ax.set_xlabel('Date', fontsize=10)
        ax.set_ylabel(f'Average {col} (with std shading)', fontsize=10)
        
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.3)
    
    # Add legend
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, title='Category', loc='lower center', bbox_to_anchor=(0.5, -0.1), ncol=min(len(labels), 5))
    
    plt.tight_layout(rect=[0, 0, 1, 0.9])
    plt.show()


######## OLD IMPLEMENTATION - PEARSON CORRELATION ########
"""
def plot_category_correlation_heatmap(df_merged: pd.DataFrame,
                                      subreddit_to_category: dict,
                                      liwc_column: str = 'LIWC_Numbers',
                                      output_file: str = "correlation_heatmap_categories.png"):
    # Create subreddit time series
    subreddit_timeseries = {}
    for sub_name in subreddit_to_category.keys():
        sub_df = df_merged[
            (df_merged['SOURCE_SUBREDDIT'] == sub_name) |
            (df_merged['TARGET_SUBREDDIT'] == sub_name)
        ].copy()
        if not sub_df.empty:
            sub_df.set_index('TIMESTAMP', inplace=True)
            subreddit_timeseries[sub_name] = sub_df[liwc_column].resample('ME').mean()

    # Combine into DataFrame
    timeseries_df = pd.concat(subreddit_timeseries, axis=1)

    # Aggregate by category
    category_to_subreddits = {}
    for sub, cat in subreddit_to_category.items():
        if cat not in category_to_subreddits:
            category_to_subreddits[cat] = []
        category_to_subreddits[cat].append(sub)

    category_timeseries = {}
    for category, sub_list in category_to_subreddits.items():
        category_timeseries[category] = timeseries_df[sub_list].mean(axis=1)

    category_df = pd.concat(category_timeseries, axis=1)

    # Compute correlation (PEARSON - OLD METHOD)
    correlation_matrix = category_df.corr()

    # Plot heatmap
    plt.style.use('default')
    fig, ax = plt.subplots(figsize=(14, 12))

    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap='coolwarm',
        fmt=".2f",
        linewidths=.5,
        ax=ax
    )

    ax.set_title(f'Correlation Matrix between Categories (based on {liwc_column})', fontsize=16, pad=20)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()

    plt.savefig(output_file, dpi=300)
    print(f"Heatmap saved as {output_file}")
    plt.show()
"""
######## END OLD IMPLEMENTATION ########


# ============================================================================
# NEW IMPLEMENTATION - SPEARMAN CORRELATION WITH AUTOCORRELATION CORRECTION
# ============================================================================

from scipy import stats
from statsmodels.tsa.stattools import adfuller, acf
from statsmodels.tsa.arima.model import ARIMA


def pre_whiten_signal(signal: np.ndarray, ar_order: int = 1) -> np.ndarray:
    """
    Apply pre-whitening to remove autocorrelation from a signal using ARIMA modeling.
    
    Pre-whitening fits an AR model to the signal and returns the residuals (white noise).
    This is the most rigorous method to remove temporal dependence.
    
    Parameters
    ----------
    signal : np.ndarray
        The time series signal (1D array).
    ar_order : int, optional
        Order of the AR model. Default is 1 (AR(1)).
    
    Returns
    -------
    np.ndarray
        The residuals (pre-whitened signal) with the same length as the input signal.
        NaN values are preserved.
    """
    # Preserve NaN positions
    nan_mask = np.isnan(signal)
    signal_clean = signal.copy()
    signal_clean = signal_clean[~nan_mask]
    
    if len(signal_clean) < ar_order + 2:
        # If signal is too short, return the original signal minus its mean
        return signal - np.nanmean(signal)
    
    try:
        # Fit ARIMA(ar_order, 0, 0) model - AR model with no differencing or MA
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Suppress statsmodels convergence warnings
            model = ARIMA(signal_clean, order=(ar_order, 0, 0))
            fitted_model = model.fit()
        
        # Handle both Series and ndarray returns from different statsmodels versions
        residuals_raw = fitted_model.resid
        residuals_clean = residuals_raw.values if hasattr(residuals_raw, 'values') else np.asarray(residuals_raw)
        
        # Reconstruct array with NaN values in original positions
        residuals = np.full_like(signal, np.nan)
        residuals[~nan_mask] = residuals_clean
        
        return residuals
    except Exception as e:
        # Silently fall back to mean-centering (no warning printed)
        result = signal - np.nanmean(signal)
        return result



def create_subreddit_heatmap_matrix(
    df_merged,
    continuous_subreddits_csv,
    features,
    pvalue=False,
    binarise=False,
    alpha=0.05,
    output_prefix="results/subreddit_heatmap",
    figsize=(20, 20)
):
    """
    Create correlation heatmaps for multiple LIWC features across subreddits.
    
    Uses ARIMA pre-whitening for autocorrelation correction:
    - Filter by continuous_subreddits
    - Group by SOURCE/TARGET subreddit
    - Resample to monthly ('ME')
    - Align to common date range (union of all dates)
    - Fit ARIMA(1,0,0) to each signal and extract residuals (white noise)
    - Calculate Spearman correlation on pre-whitened residuals
    - Visualize with category blocking (GridSpec)
    
    Parameters
    ----------
    df_merged : pd.DataFrame
        DataFrame with TIMESTAMP, SOURCE_SUBREDDIT, TARGET_SUBREDDIT, LIWC_* columns
    continuous_subreddits_csv : str
        Path to CSV with 'subreddit' column (e.g., 'data/continuous_subreddits.csv')
    features : list
        List of feature column names to analyze (e.g., ['LIWC_Affect', 'LIWC_Social'])
    pvalue : bool
        If False: display Spearman ρ coefficients (default)
        If True: display p-values
    binarise : bool
        If True: create binarized matrices (1 if p-value < alpha, 0 otherwise)
        Requires pvalue=True. If binarise=True and pvalue=False, raises ValueError.
    alpha : float
        Significance level (default 0.05)
    output_prefix : str
        Prefix for output files (default 'results/subreddit_heatmap')
    figsize : tuple
        Figure size (default (20, 20))
    
    Returns
    -------
    dict
        Keys: LIWC feature names (e.g., 'LIWC_Affect')
        Values: dict with:
            - 'correlation_matrix': pd.DataFrame (69x69 correlation values)
            - 'pvalue_matrix': pd.DataFrame (69x69 p-values)
            - 'category_map': pd.DataFrame (subreddit to category mapping)
            - 'output_files': dict with paths to saved PNG + CSVs
            - 'binarised_matrix': pd.DataFrame (only if binarise=True)
    """
    # Validate binarise flag
    if binarise and not pvalue:
        raise ValueError("binarise=True requires pvalue=True. Cannot binarize without p-values enabled.")
    
    import os
    from tqdm import tqdm
    
    # Load continuous subreddits
    continuous_subs = pd.read_csv(continuous_subreddits_csv)['subreddit'].tolist()
    
    # Ensure features is a list
    if isinstance(features, str):
        features = [features]
    
    # Build subreddit-to-category mapping
    subreddit_to_category = {}
    for sub in continuous_subs:
        cats = set()
        source_df = df_merged[df_merged['SOURCE_SUBREDDIT'] == sub]
        if not source_df.empty:
            cats.update(source_df['Category1_SOURCE'].dropna().unique())
        target_df = df_merged[df_merged['TARGET_SUBREDDIT'] == sub]
        if not target_df.empty:
            cats.update(target_df['Category1_TARGET'].dropna().unique())
        if cats:
            subreddit_to_category[sub] = list(cats)[0]
    
    # print(f"Mapped {len(subreddit_to_category)} subreddits to categories")
    
    # Create time series for each subreddit (keeping timestamps for alignment)
    subreddit_timeseries_dict = {}
    for sub_name in subreddit_to_category.keys():
        sub_df = df_merged[
            (df_merged['SOURCE_SUBREDDIT'] == sub_name) |
            (df_merged['TARGET_SUBREDDIT'] == sub_name)
        ].copy()
        if not sub_df.empty:
            sub_df['TIMESTAMP'] = pd.to_datetime(sub_df['TIMESTAMP'])
            sub_df.set_index('TIMESTAMP', inplace=True)
            subreddit_timeseries_dict[sub_name] = sub_df  # Keep full dataframe
    
    # print(f"Created time series for {len(subreddit_timeseries_dict)} subreddits")
    
    # Process each LIWC feature with progress bar
    results = {}
    
    for liwc_col in tqdm(features, desc="Computing features", unit="feature"):
        feature_timeseries_dict = {}
        all_dates = pd.DatetimeIndex([])
        
        for sub_name, sub_df in subreddit_timeseries_dict.items():
            ts = sub_df[liwc_col].resample('ME').mean()
            if len(ts) > 0:
                feature_timeseries_dict[sub_name] = ts
                all_dates = all_dates.union(ts.index)
        
        all_dates = all_dates.sort_values()
        
        # Align all time series to common date range
        subreddit_timeseries = {}
        for sub_name, ts in feature_timeseries_dict.items():
            ts_aligned = ts.reindex(all_dates, method='ffill')
            ts_aligned = ts_aligned.fillna(method='bfill').fillna(method='ffill')
            subreddit_timeseries[sub_name] = ts_aligned.values
        
        # Calculate correlation matrix
        # print(f"Calculating correlations using {strategy}...")
        subreddits = list(subreddit_timeseries.keys())
        n_subs = len(subreddits)
        correlation_matrix = np.zeros((n_subs, n_subs))
        pvalue_matrix = np.zeros((n_subs, n_subs))
        
        for i, sub_x in enumerate(subreddits):
            # if i % 10 == 0:
            #     print(f"  Processing subreddit {i+1}/{n_subs}: {sub_x}")
            
            signal_x = subreddit_timeseries[sub_x]
            
            for j, sub_y in enumerate(subreddits):
                if i == j:
                    correlation_matrix[i, j] = 1.0
                    pvalue_matrix[i, j] = 0.0
                elif i < j:
                    signal_y = subreddit_timeseries[sub_y]
                    
                    result = calculate_spearman_correlation_with_significance(
                        signal_x,
                        signal_y,
                        autocorr_correction="strategy3",
                        alpha=alpha,
                        verbose=False
                    )
                    
                    rho = result['correlation']
                    p_val = result['p_value']
                    
                    correlation_matrix[i, j] = rho
                    correlation_matrix[j, i] = rho
                    pvalue_matrix[i, j] = p_val
                    pvalue_matrix[j, i] = p_val
  
        # Create DataFrames
        corr_df = pd.DataFrame(correlation_matrix, index=subreddits, columns=subreddits)
        pval_df = pd.DataFrame(pvalue_matrix, index=subreddits, columns=subreddits)
        
        # Create category column for labeling
        categories = [subreddit_to_category[sub] for sub in subreddits]
        
        # Sort by category to create blocks
        sorted_indices = sorted(range(len(subreddits)), key=lambda i: categories[i])
        sorted_subreddits = [subreddits[i] for i in sorted_indices]
        sorted_categories = [categories[i] for i in sorted_indices]
        
        # Reorder correlation matrix by category
        corr_df_sorted = corr_df.loc[sorted_subreddits, sorted_subreddits]
        pval_df_sorted = pval_df.loc[sorted_subreddits, sorted_subreddits]
        
        # Choose what to display: ρ or p-values
        if pvalue:
            display_matrix = pval_df_sorted.copy()
            vmin, vmax = 0, 1
            cmap = plt.cm.YlOrRd_r  # Yellow for low p-value (significant)
            cbar_label = 'p-value'
        else:
            display_matrix = corr_df_sorted.copy()
            vmin, vmax = -1, 1
            cmap = plt.cm.RdBu_r  # Red-Blue for correlation
            cbar_label = 'Spearman ρ'
        
        # Create visualization with GridSpec for category labels
        from matplotlib.gridspec import GridSpec
        fig = plt.figure(figsize=(figsize[0] + 4, figsize[1]))
        gs = GridSpec(1, 2, width_ratios=[1, 0.12], wspace=0.02, figure=fig)
        ax = fig.add_subplot(gs[0, 0])
        ax_cat = fig.add_subplot(gs[0, 1])
        
        sns.heatmap(
            display_matrix,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            square=True,
            cbar_kws={'label': cbar_label},
            ax=ax,
            xticklabels=True,
            yticklabels=True,
            linewidths=0.5,
            linecolor='gray'
        )
        
        # Add category borders
        category_boundaries = []
        category_ranges = []
        current_cat = sorted_categories[0]
        cat_start = 0
        
        for idx in range(1, len(sorted_categories)):
            if sorted_categories[idx] != current_cat:
                category_boundaries.append(idx)
                category_ranges.append((current_cat, cat_start, idx))
                cat_start = idx
                current_cat = sorted_categories[idx]
        
        category_ranges.append((current_cat, cat_start, len(sorted_categories)))
        
        # Draw category boundaries
        for boundary in category_boundaries:
            ax.axhline(y=boundary, color='black', linewidth=1.5)
            ax.axvline(x=boundary, color='black', linewidth=1.5)
        
        # Configure category label axis - HIDDEN (remove labels)
        ax_cat.set_xlim(0, 1)
        ax_cat.set_ylim(len(sorted_subreddits), 0)
        ax_cat.axis('off')
        
        # NO category brackets or labels - removed as per request
        
        # Title and labels
        display_type = "p-values" if pvalue else "Spearman ρ"
        ax.set_title(
            f'Subreddit Heatmap: {liwc_col}\n'
            f'ARIMA Pre-whitening - {display_type}',
            fontsize=16,
            fontweight='bold',
            pad=20
        )
        
        plt.sca(ax)
        plt.xticks(rotation=90, fontsize=8)
        plt.yticks(rotation=0, fontsize=8)
        
        # Create feature-specific output directory
        feature_dir = f"{output_prefix}/{liwc_col}"
        os.makedirs(feature_dir, exist_ok=True)
        
        # Save figure in feature subdirectory
        output_file = f"{feature_dir}/{liwc_col}_{'pvalues' if pvalue else 'correlations'}.png"
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        # Create category mapping (for internal use, not saved)
        category_map_df = pd.DataFrame({
            'Subreddit': sorted_subreddits,
            'Category': sorted_categories
        })
        
        # Handle binarization if requested
        binarised_matrix = None
        csv_binarised = None
        if binarise:
            binarised_matrix = (pval_df_sorted < alpha).astype(int)
            
            # Save binarized matrix in separate directory
            binarised_dir = f"results/binarised/{liwc_col}"
            os.makedirs(binarised_dir, exist_ok=True)
            
            # Create visualization of binarized matrix - USE SAME GRIDSPEC AS P-VALUES
            from matplotlib.gridspec import GridSpec
            fig = plt.figure(figsize=(figsize[0] + 4, figsize[1]))
            gs = GridSpec(1, 2, width_ratios=[1, 0.12], wspace=0.02, figure=fig)
            ax = fig.add_subplot(gs[0, 0])
            ax_cat = fig.add_subplot(gs[0, 1])
            
            sns.heatmap(
                binarised_matrix,
                cmap='binary',
                vmin=0,
                vmax=1,
                square=True,
                cbar_kws={'label': 'Significant (p < α)'},
                ax=ax,
                xticklabels=True,
                yticklabels=True,
                linewidths=0.5,
                linecolor='gray'
            )
            
            # Configure category label axis - HIDDEN
            ax_cat.set_xlim(0, 1)
            ax_cat.set_ylim(len(sorted_subreddits), 0)
            ax_cat.axis('off')
            
            # Draw category boundaries on binarised plot too
            for boundary in category_boundaries:
                ax.axhline(y=boundary, color='black', linewidth=1.5)
                ax.axvline(x=boundary, color='black', linewidth=1.5)
            
            ax.set_title(
                f'Subreddit Binarised Matrix: {liwc_col}\n'
                f'ARIMA Pre-whitening - Significant pairs (p < {alpha})',
                fontsize=16,
                fontweight='bold',
                pad=20
            )
            
            plt.sca(ax)
            plt.xticks(rotation=90, fontsize=8)
            plt.yticks(rotation=0, fontsize=8)
            
            binarised_png = f"{binarised_dir}/{liwc_col}_binarised.png"
            plt.savefig(binarised_png, dpi=150, bbox_inches='tight')
            plt.close(fig)
        
        # Store results for this feature
        results[liwc_col] = {
            'correlation_matrix': corr_df_sorted,
            'pvalue_matrix': pval_df_sorted,
            'category_map': category_map_df,
            'output_files': {
                'png': output_file,
                'binarised_png': binarised_png if binarise else None
            },
            'binarised_matrix': binarised_matrix
        }
    
    # Display correlation matrices in a grid layout (nx2 where n = ceil(num_features/2))
    print(f"\n{'='*70}")
    print("Displaying correlation matrices in notebook...")
    print(f"{'='*70}\n")
    
    from PIL import Image
    import os
    
    # Calculate grid dimensions (nx2 layout)
    num_features = len(features)
    n_rows = (num_features + 1) // 2  # Ceiling division to handle odd numbers
    n_cols = 2
    
    # Create figure with subplots for standard correlation matrices
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 10*n_rows))
    
    # Convert axes to consistent 2D array format
    # plt.subplots() returns different types depending on grid size:
    # (1,1) -> Axes object, (1,n) or (n,1) -> 1D array, (n,m) -> 2D array
    if not isinstance(axes, np.ndarray):
        # Single Axes object case: (1, 1)
        axes = np.array([[axes]])
    elif axes.ndim == 1:
        # 1D array case: reshape to 2D
        axes = axes.reshape(n_rows, n_cols)
    
    # Load and display each correlation matrix image
    for idx, feature in enumerate(features):
        row = idx // n_cols
        col = idx % n_cols
        ax = axes[row, col]
        
        # Construct the image path
        img_path = f"{output_prefix}/{feature}/{feature}_{'pvalues' if pvalue else 'correlations'}.png"
        
        if os.path.exists(img_path):
            try:
                img = Image.open(img_path)
                ax.imshow(img)
                display_type = "p-values" if pvalue else "Spearman ρ"
                ax.set_title(f'{feature} - {display_type} Matrix', fontsize=12, fontweight='bold')
            except Exception as e:
                ax.text(0.5, 0.5, f'Error loading image:\n{str(e)}', 
                        ha='center', va='center', transform=ax.transAxes, fontsize=10)
        else:
            ax.text(0.5, 0.5, f'Image not found:\n{img_path}', 
                    ha='center', va='center', transform=ax.transAxes, fontsize=10)
        
        ax.axis('off')
    
    # Hide empty subplots (if odd number of features)
    for idx in range(num_features, n_rows * n_cols):
        row = idx // n_cols
        col = idx % n_cols
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Display binarized matrices if requested
    if binarise:
        print(f"\n{'='*70}")
        print("Displaying binarized significance maps in notebook...")
        print(f"{'='*70}\n")
        
        # Create figure for binarized matrices
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 10*n_rows))
        
        # Convert axes to consistent 2D array format
        if not isinstance(axes, np.ndarray):
            # Single Axes object case: (1, 1)
            axes = np.array([[axes]])
        elif axes.ndim == 1:
            # 1D array case: reshape to 2D
            axes = axes.reshape(n_rows, n_cols)
        
        # Load and display each binarized correlation matrix image
        for idx, feature in enumerate(features):
            row = idx // n_cols
            col = idx % n_cols
            ax = axes[row, col]
            
            # Construct the image path for binarized matrices
            img_path = f"results/binarised/{feature}/{feature}_binarised.png"
            
            if os.path.exists(img_path):
                try:
                    img = Image.open(img_path)
                    ax.imshow(img)
                    ax.set_title(f'{feature} - Significance Map (α={alpha})', fontsize=12, fontweight='bold')
                except Exception as e:
                    ax.text(0.5, 0.5, f'Error loading image:\n{str(e)}', 
                            ha='center', va='center', transform=ax.transAxes, fontsize=10)
            else:
                ax.text(0.5, 0.5, f'Image not found:\n{img_path}', 
                        ha='center', va='center', transform=ax.transAxes, fontsize=10)
            
            ax.axis('off')
        
        # Hide empty subplots (if odd number of features)
        for idx in range(num_features, n_rows * n_cols):
            row = idx // n_cols
            col = idx % n_cols
            axes[row, col].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    return results



def _plot_feature_statistics(stats_dict, cluster_features_dict):
    """
    Visualize feature statistics with emphasis on suggested weights.
    
    Parameters
    ----------
    stats_dict : dict
        Output from analyze_feature_statistics
    cluster_features_dict : dict
        Original cluster definitions
    """
    n_clusters = len(stats_dict)
    n_cols = 2
    n_rows = (n_clusters + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 5 * n_rows))
    axes = axes.flatten() if n_clusters > 1 else [axes]
    
    for idx, (cluster_name, stats_df) in enumerate(stats_dict.items()):
        ax = axes[idx]
        
        if len(stats_df) == 0:
            ax.text(0.5, 0.5, f"No data for {cluster_name}", 
                   ha='center', va='center', transform=ax.transAxes)
            continue
        
        # Create bar plot of suggested weights
        colors = plt.cm.RdYlGn(stats_df['Suggested_Weight'] / stats_df['Suggested_Weight'].max())
        
        bars = ax.barh(range(len(stats_df)), stats_df['Suggested_Weight'], color=colors, edgecolor='black', linewidth=0.5)
        
        ax.set_yticks(range(len(stats_df)))
        ax.set_yticklabels(stats_df['Feature'], fontsize=9)
        ax.set_xlabel('Suggested Weight', fontsize=10, fontweight='bold')
        ax.set_title(f'{cluster_name}\n({len(stats_df)} features)', fontsize=11, fontweight='bold')
        ax.set_xlim(0, 1.0)
        ax.grid(axis='x', alpha=0.3)
        
        # Add value labels on bars
        for i, (feature, weight) in enumerate(zip(stats_df['Feature'], stats_df['Suggested_Weight'])):
            percent_nonzero = stats_df.iloc[i]['% Non-Zero']
            ax.text(weight + 0.02, i, f'{weight:.2f} ({percent_nonzero:.0f}%)', 
                   va='center', fontsize=8)
    
    # Hide empty subplots
    for idx in range(len(stats_dict), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig('results/feature_statistics_weights.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: results/feature_statistics_weights.png")
    plt.show()


def compute_and_visualize_normalized_weights(
    df_merged,
    cluster_features_dict,
    continuous_subreddits_csv,
    bin_size='1ME'
):
    """
    Unified function that:
    1. Computes feature statistics (min, max, mean, std, % non-zero, CV)
    2. Calculates suggested weights based on prevalence and variability
    3. Normalizes weights to sum to 1.0 per cluster
    4. Visualizes normalized weights with barplots (one per cluster)
    
    Parameters
    ----------
    df_merged : pd.DataFrame
        DataFrame with all features and TIMESTAMP, SOURCE_SUBREDDIT columns
    cluster_features_dict : dict
        Mapping from cluster names to lists of feature names
    continuous_subreddits_csv : str
        Path to CSV with continuous subreddits
    bin_size : str
        Temporal binning (default '1ME' for 1 month)
    
    Returns
    -------
    dict
        Nested dictionary: {cluster_name: DataFrame with normalized weights}
        Each DataFrame has columns including 'Feature', 'Normalized_Weight', '% Non-Zero', 'CV'
    """
    # Step 1: Compute feature statistics
    feature_stats = analyze_feature_statistics(
        df_merged,
        cluster_features_dict,
        continuous_subreddits_csv,
        bin_size=bin_size,
        verbose=False  # Don't print the analysis, we'll visualize instead
    )
    
    # Step 2: Normalize weights
    feature_stats_normalized = normalize_weights_by_cluster(feature_stats)
    
    # Step 3: Create visualization with barplots
    _plot_normalized_weights_barplots(feature_stats_normalized)
    
    return feature_stats_normalized


def _plot_normalized_weights_barplots(feature_stats_normalized):
    """
    Create one barplot per cluster showing normalized weights.
    Text labels are positioned inside or outside bars to avoid overlap.
    
    Parameters
    ----------
    feature_stats_normalized : dict
        Output from normalize_weights_by_cluster()
    """
    n_clusters = len(feature_stats_normalized)
    n_cols = 2
    n_rows = (n_clusters + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 5 * n_rows))
    axes = axes.flatten() if n_clusters > 1 else [axes]
    
    for idx, (cluster_name, stats_df) in enumerate(feature_stats_normalized.items()):
        ax = axes[idx]
        
        if len(stats_df) == 0:
            ax.text(0.5, 0.5, f"No data for {cluster_name}", 
                   ha='center', va='center', transform=ax.transAxes)
            continue
        
        # Sort by normalized weight descending
        stats_df_sorted = stats_df.sort_values('Normalized_Weight', ascending=True)
        
        # Create color gradient based on weight magnitude
        norm_weights = stats_df_sorted['Normalized_Weight'].values
        colors = plt.cm.RdYlGn(norm_weights / norm_weights.max())
        
        # Create horizontal barplot
        max_weight = norm_weights.max()
        bars = ax.barh(range(len(stats_df_sorted)), norm_weights, 
                       color=colors, edgecolor='black', linewidth=0.7)
        
        ax.set_yticks(range(len(stats_df_sorted)))
        ax.set_yticklabels(stats_df_sorted['Feature'], fontsize=10)
        ax.set_xlabel('Normalized Weight (% contribution)', fontsize=11, fontweight='bold')
        # Simplified title - only cluster name
        ax.set_title(f'{cluster_name}', fontsize=12, fontweight='bold', pad=12)
        ax.set_xlim(0, max_weight * 1.25)  # Extra space for labels
        ax.grid(axis='x', alpha=0.3, linestyle='--')
        
        # Add value labels on bars with smart positioning
        for i, (feature, weight) in enumerate(zip(stats_df_sorted['Feature'], norm_weights)):
            percent_nonzero = stats_df_sorted.iloc[i]['% Non-Zero']
            percentage = weight * 100
            label_text = f'{percentage:.1f}% ({percent_nonzero:.0f}%)'
            
            # Position label: inside bar if room, otherwise outside
            if weight > 0.08:  # Enough room inside
                ax.text(weight / 2, i, label_text, 
                       va='center', ha='center', fontsize=8, fontweight='bold', color='black')
            else:  # Place outside
                ax.text(weight + 0.008, i, label_text, 
                       va='center', ha='left', fontsize=8, fontweight='bold', color='black')
    
    # Hide empty subplots
    for idx in range(len(feature_stats_normalized), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig('results/normalized_weights_by_cluster.png', dpi=300, bbox_inches='tight')
    print("\n✓ Saved visualization: results/normalized_weights_by_cluster.png\n")
    plt.show()

def create_cluster_timeseries(
    df_merged,
    cluster_features_dict,
    continuous_subreddits_csv,
    bin_size='1ME',
    output_parquet="data/cluster_timeseries.parquet",
    weighted_sum=False
):
    """
    Create PER-SUBREDDIT time series for feature clusters with temporal binning.
    
    This function:
    1. Loads continuous subreddits eligible for analysis
    2. For EACH CONTINUOUS SUBREDDIT:
       - Bins data into temporal windows (e.g., monthly)
       - For each cluster in each bin: extracts valid features, computes aggregated mean
         using weighted averaging (if weighted_sum=True) or simple mean (if weighted_sum=False)
       - Creates aligned time series across all clusters
    3. Saves hierarchical results to Parquet format
    
    Parameters
    ----------
    df_merged : pd.DataFrame
        DataFrame containing all post features with TIMESTAMP, SOURCE_SUBREDDIT columns 
        and columns matching cluster_features_dict keys. TIMESTAMP should be in datetime format.
    cluster_features_dict : dict
        Dictionary mapping cluster names to lists of feature names
    continuous_subreddits_csv : str
        Path to CSV file containing list of continuous subreddits (one per row, column name 'subreddit')
    bin_size : str
        Pandas frequency string for temporal binning (default: '1ME' for 1 month)
    output_parquet : str
        Path where to save the time series results (default: results/cluster_timeseries.parquet)
    weighted_sum : bool
        If True: uses weighted averaging based on feature prevalence and variability
        If False: uses simple arithmetic mean (default False)
    
    Returns
    -------
    pd.DataFrame
        DataFrame with columns: subreddit, cluster, timestamp, value
    """
    import os
    
    # Ensure TIMESTAMP is datetime
    df = df_merged.copy()
    df['TIMESTAMP'] = pd.to_datetime(df['TIMESTAMP'])
    df = df.sort_values('TIMESTAMP')
    
    # Load continuous subreddits
    try:
        continuous_df = pd.read_csv(continuous_subreddits_csv)
        if 'subreddit' not in continuous_df.columns:
            col_name = continuous_df.columns[0]
            continuous_df = continuous_df.rename(columns={col_name: 'subreddit'})
        continuous_subreddits = set(continuous_df['subreddit'].str.lower().unique())
    except Exception as e:
        print(f"  ✗ Error loading continuous subreddits: {e}")
        raise
    
    
    # Prepare weights if using weighted aggregation
    weights_dict = None
    if weighted_sum:
        # print("Using WEIGHTED aggregation (normalized weights based on feature statistics)")
        feature_stats = analyze_feature_statistics(
            df,
            cluster_features_dict,
            continuous_subreddits_csv,
            bin_size=bin_size,
            verbose=False
        )
        feature_stats_normalized = normalize_weights_by_cluster(feature_stats)
        
        weights_dict = {}
        for cluster_name, stats_df in feature_stats_normalized.items():
            feature_weights = dict(zip(stats_df['Feature'], stats_df['Normalized_Weight']))
            weights_dict[cluster_name] = feature_weights
    else:
        # print("Using UNWEIGHTED aggregation (simple arithmetic mean)")
        pass
    # Get all time bins (global, applies to all subreddits)
    time_bins = pd.date_range(
        start=df['TIMESTAMP'].min(),
        end=df['TIMESTAMP'].max(),
        freq=bin_size
    )
    
    # print(f"Time range: {df['TIMESTAMP'].min().date()} to {df['TIMESTAMP'].max().date()}")
    # print(f"Number of bins: {len(time_bins)}")
    
    # Collect all results as list of records for efficient Parquet storage
    all_timeseries = []
    
    # Process each continuous subreddit
    processed_subreddits = 0
    skipped_subreddits = 0
    
    for subreddit in sorted(continuous_subreddits):
        # Filter data for this subreddit
        subreddit_mask = df['SOURCE_SUBREDDIT'].str.lower() == subreddit.lower()
        df_sub = df.loc[subreddit_mask].copy()
        
        if len(df_sub) == 0:
            skipped_subreddits += 1
            continue
        
        processed_subreddits += 1
        
        # Process each cluster for this subreddit
        for cluster_name, feature_list in cluster_features_dict.items():
            # Extract features that exist in the dataframe
            valid_features = [f for f in feature_list if f in df_sub.columns]
            
            if not valid_features:
                continue
            
            cluster_values = []
            timestamps = []
            
            # Get weights for this cluster if using weighted aggregation
            cluster_weights = None
            if weighted_sum and weights_dict is not None and cluster_name in weights_dict:
                cluster_weights = weights_dict[cluster_name]
            
            # Resample data into bins and compute aggregation for each bin
            for bin_start, bin_end in zip(time_bins[:-1], time_bins[1:]):
                bin_mask = (df_sub['TIMESTAMP'] >= bin_start) & (df_sub['TIMESTAMP'] < bin_end)
                bin_data = df_sub.loc[bin_mask, valid_features].values
                
                if len(bin_data) == 0:
                    cluster_values.append(np.nan)
                else:
                    # Remove rows with any NaN values
                    bin_data_clean = bin_data[~np.any(np.isnan(bin_data), axis=1)]
                    
                    if len(bin_data_clean) == 0:
                        cluster_values.append(np.nan)
                    else:
                        # Compute aggregation across all features in cluster for this bin
                        if weighted_sum and cluster_weights is not None:
                            # Weighted mean: Σ(feature_mean × weight) / Σ(weights)
                            weighted_sum_val = 0.0
                            weight_sum_val = 0.0
                            
                            for i, feature in enumerate(valid_features):
                                feature_weight = cluster_weights.get(feature, 0.0)
                                feature_mean = np.nanmean(bin_data_clean[:, i])
                                weighted_sum_val += feature_mean * feature_weight
                                weight_sum_val += feature_weight
                            
                            if weight_sum_val > 0:
                                bin_mean = weighted_sum_val / weight_sum_val
                            else:
                                bin_mean = np.nanmean(bin_data_clean)
                        else:
                            # Simple arithmetic mean across all features
                            bin_mean = np.nanmean(bin_data_clean)
                        
                        cluster_values.append(bin_mean)
                
                timestamps.append(bin_start)
            
            # Store records for this subreddit-cluster combination
            for timestamp, value in zip(timestamps, cluster_values):
                all_timeseries.append({
                    'subreddit': subreddit,
                    'cluster': cluster_name,
                    'timestamp': timestamp,
                    'value': value
                })
    
    # Create DataFrame from all records
    result_df = pd.DataFrame(all_timeseries)
    
    if len(result_df) == 0:
        print("  ✗ No valid time series generated")
        return result_df
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_parquet) or '.', exist_ok=True)
    
    # Save to Parquet (preserves data types and structure)
    result_df.to_parquet(output_parquet, index=False)
    
    # Provide summary statistics
    unique_subreddits = result_df['subreddit'].nunique()
    unique_clusters = result_df['cluster'].nunique()
    non_null_values = result_df['value'].notna().sum()
    total_values = len(result_df)
    
    print(f"\n✓ Per-subreddit cluster time series saved to: {output_parquet}")
    # print(f"  Subreddits processed: {processed_subreddits}/{len(continuous_subreddits)}")
    # print(f"  Clusters: {unique_clusters}")
    # print(f"  Non-null values: {non_null_values} ({100*non_null_values/total_values:.1f}%)")
    # print(f"  Aggregation mode: {'WEIGHTED' if weighted_sum else 'SIMPLE MEAN'}")
    
    return result_df

def create_cluster_subreddit_correlation_heatmaps(
    cluster_timeseries_parquet,
    continuous_subreddits_csv,
    output_prefix="results/cluster_subreddit_correlation",
    alpha=0.05,
    pvalue=False,
    binarise=False,
    figsize=(20, 20)
):
    """
    Create correlation heatmaps between subreddits for each cluster using aggregated time series.
    
    Reads per-subreddit cluster time series from Parquet file and generates Spearman correlation 
    matrices (with ARIMA pre-whitening) showing how cluster signals correlate across different 
    subreddits.
    
    This function:
    1. Loads pre-computed per-subreddit cluster time series from Parquet
    2. For each cluster: calculates pairwise Spearman correlations between subreddits (ARIMA pre-whitening)
    3. Generates heatmaps (one per cluster) showing subreddit correlations
    4. Optionally displays p-values or correlation coefficients
    5. Optionally binarizes heatmaps based on significance (p < alpha)
    6. Displays heatmap images in notebook
    
    Parameters
    ----------
    cluster_timeseries_parquet : str
        Path to Parquet file with per-subreddit cluster time series
        (output from create_cluster_timeseries)
        Expected columns: subreddit, cluster, timestamp, value
    continuous_subreddits_csv : str
        Path to CSV with list of subreddits for category mapping
    output_prefix : str
        Directory for output files (default 'results/cluster_subreddit_correlation')
    alpha : float
        Significance level for binarization (default 0.05)
    pvalue : bool
        If False: display Spearman ρ coefficients (default)
        If True: display p-values
    binarise : bool
        If True, create binarized significance maps (default False)
    figsize : tuple
        Figure size for heatmaps (default (20, 20))
    
    Returns
    -------
    dict
        Keys: cluster names
        Values: dict with:
            - 'correlation_matrix': pd.DataFrame (subreddit × subreddit)
            - 'pvalue_matrix': pd.DataFrame
            - 'category_map': pd.DataFrame (subreddit to category mapping)
            - 'output_files': dict with PNG paths
            - 'binarised_matrix': pd.DataFrame (only if binarise=True)
    """
    import os
    from tqdm import tqdm

    
    # Load cluster time series from Parquet
    cluster_ts_df = pd.read_parquet(cluster_timeseries_parquet)
    print(f"\nLoaded cluster time series from: {cluster_timeseries_parquet}")
    print(f"Shape: {cluster_ts_df.shape}")
    
    # Load continuous subreddits for category mapping
    continuous_subs_df = pd.read_csv(continuous_subreddits_csv)
    continuous_subreddits = set(continuous_subs_df['subreddit'].str.lower().unique())
    
    # Get unique clusters
    clusters = cluster_ts_df['cluster'].unique()
    print(f"Processing {len(clusters)} clusters")
    
    results = {}
    
    # Process each cluster
    for cluster_name in tqdm(clusters, desc="Computing clusters", unit="cluster"):
        # Extract time series for this cluster across all subreddits
        cluster_data = cluster_ts_df[cluster_ts_df['cluster'] == cluster_name].copy()
        
        subreddits_in_cluster = cluster_data['subreddit'].unique()
        
        if len(subreddits_in_cluster) < 2:
            print(f"  ⚠ {cluster_name}: Insufficient subreddits ({len(subreddits_in_cluster)} < 2)")
            continue
        
        # Pivot to get subreddit × timestamp matrix for this cluster
        subreddit_timeseries = {}
        all_timestamps = set()
        
        for subreddit in subreddits_in_cluster:
            sub_data = cluster_data[cluster_data['subreddit'] == subreddit].copy()
            sub_data = sub_data.sort_values('timestamp')
            
            ts = sub_data.set_index('timestamp')['value']
            subreddit_timeseries[subreddit] = ts
            all_timestamps.update(ts.index)
        
        # Align all time series to common timestamps
        all_timestamps = sorted(all_timestamps)
        
        aligned_timeseries = {}
        for sub, ts in subreddit_timeseries.items():
            ts_aligned = ts.reindex(all_timestamps)
            # Forward and backward fill for missing values
            ts_aligned = ts_aligned.fillna(method='ffill').fillna(method='bfill')
            aligned_timeseries[sub] = ts_aligned.values
        
        # Remove subreddits with too many NaN values
        aligned_timeseries = {
            sub: ts for sub, ts in aligned_timeseries.items() 
            if np.isnan(ts).sum() / len(ts) < 0.5  # Keep if <50% NaN
        }
        
        if len(aligned_timeseries) < 2:
            print(f"  ⚠ {cluster_name}: Insufficient complete time series")
            continue
        
        # Calculate correlation matrix using ARIMA pre-whitening
        subreddits = list(aligned_timeseries.keys())
        n_subs = len(subreddits)
        
        correlation_matrix = np.zeros((n_subs, n_subs))
        pvalue_matrix = np.zeros((n_subs, n_subs))
        
        for i, sub_x in enumerate(subreddits):
            signal_x = aligned_timeseries[sub_x]
            
            for j, sub_y in enumerate(subreddits):
                if i == j:
                    correlation_matrix[i, j] = 1.0
                    pvalue_matrix[i, j] = 0.0
                elif i < j:
                    signal_y = aligned_timeseries[sub_y]
                    
                    result = calculate_spearman_correlation_with_significance(
                        signal_x,
                        signal_y,
                        autocorr_correction="strategy3",
                        alpha=alpha,
                        verbose=False
                    )
                    
                    rho = result['correlation']
                    p_val = result['p_value']
                    
                    correlation_matrix[i, j] = rho
                    correlation_matrix[j, i] = rho
                    pvalue_matrix[i, j] = p_val
                    pvalue_matrix[j, i] = p_val
        
        # Create DataFrames
        corr_df = pd.DataFrame(correlation_matrix, index=subreddits, columns=subreddits)
        pval_df = pd.DataFrame(pvalue_matrix, index=subreddits, columns=subreddits)
        
        # Load continuous subreddits for category mapping
        continuous_df = pd.read_csv(continuous_subreddits_csv)
        subreddit_to_category = {}
        for _, row in continuous_df.iterrows():
            subreddit_to_category[row['subreddit']] = row.get('category', row['subreddit'])
        
        # Create category column for labeling
        categories = [subreddit_to_category.get(sub, sub) for sub in subreddits]
        
        # Sort by category to create blocks
        sorted_indices = sorted(range(len(subreddits)), key=lambda i: categories[i])
        sorted_subreddits = [subreddits[i] for i in sorted_indices]
        sorted_categories = [categories[i] for i in sorted_indices]
        
        # Reorder correlation matrix by category
        corr_df_sorted = corr_df.loc[sorted_subreddits, sorted_subreddits]
        pval_df_sorted = pval_df.loc[sorted_subreddits, sorted_subreddits]
        
        # Choose what to display: ρ (correlations) or p-values
        if pvalue:
            display_matrix = pval_df_sorted.copy()
            vmin, vmax = 0, 1
            cmap = "jet"
            cbar_label = 'p-value'
        else:
            display_matrix = corr_df_sorted.copy()
            vmin, vmax = -1, 1
            cmap = "jet"
            cbar_label = 'Spearman ρ'
        
        # Create visualization with GridSpec for consistency
        from matplotlib.gridspec import GridSpec
        fig = plt.figure(figsize=figsize)
        gs = GridSpec(1, 2, width_ratios=[1, 0.12], wspace=0.02, figure=fig)
        ax = fig.add_subplot(gs[0, 0])
        ax_cat = fig.add_subplot(gs[0, 1])
        
        sns.heatmap(
            display_matrix,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            square=True,
            cbar_kws={'label': cbar_label},
            ax=ax,
            xticklabels=True,
            yticklabels=True,
            linewidths=0.5,
            linecolor='gray'
        )
        
        # Add category borders (thick black lines)
        category_boundaries = []
        category_ranges = []
        current_cat = sorted_categories[0]
        cat_start = 0
        
        for idx in range(1, len(sorted_categories)):
            if sorted_categories[idx] != current_cat:
                category_boundaries.append(idx)
                category_ranges.append((current_cat, cat_start, idx))
                cat_start = idx
                current_cat = sorted_categories[idx]
        
        category_ranges.append((current_cat, cat_start, len(sorted_categories)))
        
        # Draw category boundaries
        for boundary in category_boundaries:
            ax.axhline(y=boundary, color='black', linewidth=1.5)
            ax.axvline(x=boundary, color='black', linewidth=1.5)
        
        # Configure category label axis (hidden)
        ax_cat.set_xlim(0, 1)
        ax_cat.set_ylim(len(sorted_subreddits), 0)
        ax_cat.axis('off')
        
        # Title with display type
        display_type = "p-values" if pvalue else "Spearman ρ"
        ax.set_title(
            f'{cluster_name}\nSubreddit Correlations - {display_type} (ARIMA Pre-whitening)',
            fontsize=14,
            fontweight='bold',
            pad=20
        )
        
        plt.sca(ax)
        plt.xticks(rotation=90, fontsize=8)
        plt.yticks(rotation=0, fontsize=8)
        
        # Create output directory per cluster
        safe_cluster_name = cluster_name.replace('/', '_').replace(' ', '_')
        cluster_output_dir = os.path.join(output_prefix, safe_cluster_name)
        os.makedirs(cluster_output_dir, exist_ok=True)
        
        # Save figure with descriptive filename
        file_type = "pvalues" if pvalue else "correlations"
        output_file = os.path.join(cluster_output_dir, f"heatmap_{file_type}.png")
        plt.savefig(output_file, dpi=200, bbox_inches='tight')
        plt.close(fig)
        
        # Create binarized heatmap if requested
        binarised_matrix = None
        binarised_file = None
        if binarise:
            # Binarize: 1 if p-value < alpha (significant), 0 otherwise
            binarised_matrix = (pval_df_sorted < alpha).astype(int)
            
            # Create binarized visualization
            fig, ax = plt.subplots(figsize=figsize)
            
            sns.heatmap(
                binarised_matrix,
                cmap='Greys',  # Black and white: 0=white, 1=black
                vmin=0,
                vmax=1,
                square=True,
                cbar_kws={'label': f'Significant (p < {alpha})'},
                ax=ax,
                xticklabels=True,
                yticklabels=True,
                linewidths=0.5,
                linecolor='gray',
                annot=False,
                cbar=True
            )
            
            # Add category borders (thick black lines)
            for boundary in category_boundaries:
                ax.axhline(y=boundary, color='black', linewidth=1.5)
                ax.axvline(x=boundary, color='black', linewidth=1.5)
            
            # Title
            ax.set_title(
                f'{cluster_name}\nSubreddit Correlations - Binarised (ARIMA Pre-whitening)',
                fontsize=14,
                fontweight='bold',
                pad=20
            )
            
            plt.xticks(rotation=90, fontsize=8)
            plt.yticks(rotation=0, fontsize=8)
            plt.tight_layout()
            
            # Save binarized figure
            binarised_file = os.path.join(cluster_output_dir, "heatmap_binarised.png")
            plt.savefig(binarised_file, dpi=200, bbox_inches='tight')
            plt.close(fig)
        
        # Store results
        results[cluster_name] = {
            'correlation_matrix': corr_df,
            'pvalue_matrix': pval_df,
            'binarised_matrix': binarised_matrix,
            'output_dir': cluster_output_dir,
            'output_files': {
                'correlation_heatmap': output_file,
                'binarised_heatmap': binarised_file if binarise else None
            }
        }
    
    # Display heatmaps in notebook
    print(f"\n{'='*70}")
    print(f"Displaying cluster correlation heatmaps in notebook...")
    print(f"{'='*70}\n")
    
    from PIL import Image
    
    # Calculate grid dimensions (nx2 layout)
    num_clusters = len(results)
    n_rows = (num_clusters + 1) // 2  # Ceiling division
    n_cols = 2
    
    # Create figure for correlation heatmaps
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 10*n_rows))
    
    # Convert axes to consistent 2D array format
    if not isinstance(axes, np.ndarray):
        axes = np.array([[axes]])
    elif axes.ndim == 1:
        axes = axes.reshape(n_rows, n_cols)
    
    # Load and display each correlation heatmap
    for idx, cluster_name in enumerate(sorted(results.keys())):
        row = idx // n_cols
        col = idx % n_cols
        ax = axes[row, col]
        
        safe_cluster_name = cluster_name.replace('/', '_').replace(' ', '_')
        file_type = "pvalues" if pvalue else "correlations"
        img_path = os.path.join(output_prefix, safe_cluster_name, f"heatmap_{file_type}.png")
        
        if os.path.exists(img_path):
            try:
                img = Image.open(img_path)
                ax.imshow(img)
                ax.set_title(f'{cluster_name}', fontsize=12, fontweight='bold')
            except Exception as e:
                ax.text(0.5, 0.5, f'Error loading image:\n{str(e)}', 
                        ha='center', va='center', transform=ax.transAxes, fontsize=10)
        else:
            ax.text(0.5, 0.5, f'Image not found:\n{img_path}', 
                    ha='center', va='center', transform=ax.transAxes, fontsize=10)
        
        ax.axis('off')
    
    # Hide empty subplots
    for idx in range(num_clusters, n_rows * n_cols):
        row = idx // n_cols
        col = idx % n_cols
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Display binarized heatmaps if requested
    if binarise:
        print(f"\n{'='*70}")
        print(f"Displaying binarized significance maps in notebook...")
        print(f"{'='*70}\n")
        
        # Create figure for binarized heatmaps
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 10*n_rows))
        
        # Convert axes to consistent 2D array format
        if not isinstance(axes, np.ndarray):
            axes = np.array([[axes]])
        elif axes.ndim == 1:
            axes = axes.reshape(n_rows, n_cols)
        
        # Load and display each binarized heatmap
        for idx, cluster_name in enumerate(sorted(results.keys())):
            row = idx // n_cols
            col = idx % n_cols
            ax = axes[row, col]
            
            safe_cluster_name = cluster_name.replace('/', '_').replace(' ', '_')
            img_path = os.path.join(output_prefix, safe_cluster_name, "heatmap_binarised.png")
            
            if os.path.exists(img_path):
                try:
                    img = Image.open(img_path)
                    ax.imshow(img)
                    ax.set_title(f'{cluster_name} (p < {alpha})', fontsize=12, fontweight='bold')
                except Exception as e:
                    ax.text(0.5, 0.5, f'Error loading image:\n{str(e)}', 
                            ha='center', va='center', transform=ax.transAxes, fontsize=10)
            else:
                ax.text(0.5, 0.5, f'Image not found:\n{img_path}', 
                        ha='center', va='center', transform=ax.transAxes, fontsize=10)
            
            ax.axis('off')
        
        # Hide empty subplots
        for idx in range(num_clusters, n_rows * n_cols):
            row = idx // n_cols
            col = idx % n_cols
            axes[row, col].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    print(f"\n✓ Cluster-subreddit correlation analysis complete!")
    print(f"  Generated {len(results)} cluster heatmaps")
    print(f"  Output directory: {output_prefix}")
    
    return results


def plot_top_subreddits_by_hyperlinks(df_merged: pd.DataFrame,
                                      top_n: int = 20,
                                      figsize=(12, 8),
                                      title: str = "Top Subreddits by Hyperlink Count",
                                      xlabel: str = "Number of Hyperlinks",
                                      ylabel: str = "Subreddit"):
    """
    Calculate hyperlink counts per subreddit (source or target) and plot the top subreddits.

    Parameters
    ----------
    df_merged : pd.DataFrame
        DataFrame containing 'SOURCE_SUBREDDIT' and 'TARGET_SUBREDDIT' columns.
    top_n : int, optional
        Number of top subreddits to plot (default: 20).
    figsize : tuple, optional
        Figure size for the plot.
    title : str, optional
        Plot title.
    xlabel : str, optional
        Label for x-axis.
    ylabel : str, optional
        Label for y-axis.

    Returns
    -------
    None
        Displays the horizontal bar plot.
    """
    # Calculate hyperlink counts per subreddit (source or target)
    source_counts = df_merged['SOURCE_SUBREDDIT'].value_counts()
    target_counts = df_merged['TARGET_SUBREDDIT'].value_counts()
    total_counts = source_counts.add(target_counts, fill_value=0).astype(int)

    # Create a DataFrame for top subreddits
    subreddit_counts = total_counts.reset_index()
    subreddit_counts.columns = ['Subreddit', 'Hyperlink_Count']

    # Sort and get top subreddits
    top_subreddits = subreddit_counts.sort_values('Hyperlink_Count', ascending=False).head(top_n)

    # Plot top n subreddits by hyperlink count
    # Use subreddit-like colors (hence red-ish shades)
    plt.figure(figsize=figsize, dpi=300)
    
    # Plot bars with gradient from red to black
    num_segments = 50
    for i in range(len(top_subreddits)):
        subreddit = top_subreddits.iloc[i]['Subreddit']
        count = top_subreddits.iloc[i]['Hyperlink_Count']
        y = i
        segment_width = count / num_segments
        for j in range(num_segments):
            ratio = j / (num_segments - 1)
            color = (1 - ratio, 0, 0)  # Gradient from red (1,0,0) to black (0,0,0)
            plt.barh(y, segment_width, left=j * segment_width, height=0.8, color=color, edgecolor='none')
    
    plt.yticks(range(len(top_subreddits)), top_subreddits['Subreddit'], fontweight='bold')
    plt.xlabel(xlabel, fontsize=14)
    plt.ylabel(ylabel, fontsize=14)
    plt.title(title, fontsize=16)
    plt.gca().invert_yaxis()  # Highest at top
    plt.grid(False)  # Remove grid
    plt.tight_layout()
    plt.savefig('top_subreddits_hyperlinks.png', dpi=300, bbox_inches='tight')
    plt.show()
    
def analyze_all_subreddits_bin_continuity(df_merged: pd.DataFrame,
                                          bin_sizes: list,
                                          bin_labels: list,
                                          reference_subreddit: str = 'circlebroke2'):
    """
    Analyze the continuity of activity for all subreddits across different bin sizes,
    using the global time range.

    Parameters
    ----------
    df_merged : pd.DataFrame
        DataFrame containing hyperlink data with 'TIMESTAMP', 'SOURCE_SUBREDDIT', 'TARGET_SUBREDDIT'.
    bin_sizes : list
        List of bin size frequencies (e.g., ['6h', '12h', '1D']).
    bin_labels : list
        List of corresponding labels for bin sizes (e.g., ['6 hours', '12 hours', '1 day']).
    reference_subreddit : str, optional
        Not used, kept for compatibility (default 'circlebroke2').

    Returns
    -------
    None
        Plots the number of suited subreddits as a line plot with markers.
    """
    # Get the global time range
    global_min_ts = df_merged['TIMESTAMP'].min()
    global_max_ts = df_merged['TIMESTAMP'].max()

    # Get unique subreddits
    unique_subreddits = set(df_merged['SOURCE_SUBREDDIT']).union(set(df_merged['TARGET_SUBREDDIT']))
    total_subreddits = len(unique_subreddits)

    suited_counts = []
    for freq, label in zip(bin_sizes, bin_labels):
        # Create bins
        bins = pd.date_range(start=global_min_ts, end=global_max_ts, freq=freq)
        total_bins = len(bins) - 1  # Number of intervals
        
        # Assign bin to each hyperlink
        df_merged_copy = df_merged.copy()
        df_merged_copy['bin'] = pd.cut(df_merged_copy['TIMESTAMP'], bins=bins, include_lowest=True)
        
        # Create dataframe of subreddits and their bins (source and target)
        df_bins = pd.concat([
            df_merged_copy[['SOURCE_SUBREDDIT', 'bin']].rename(columns={'SOURCE_SUBREDDIT': 'sub'}),
            df_merged_copy[['TARGET_SUBREDDIT', 'bin']].rename(columns={'TARGET_SUBREDDIT': 'sub'})
        ]).drop_duplicates()
        
        # Count unique bins per subreddit
        sub_bin_counts = df_bins.groupby('sub')['bin'].nunique()
        
        # Count subreddits with all bins filled
        continuous_count = (sub_bin_counts == total_bins).sum()
        
        suited_counts.append(continuous_count)

    # Plot with improved visual appeal
    plt.figure(figsize=(10, 6), dpi=300)
    plt.plot(bin_labels, suited_counts, marker='o', linestyle='-', color='darkred', linewidth=3, markersize=8, markerfacecolor='red', markeredgecolor='black', markeredgewidth=1)
    plt.xlabel('Time Delta', fontsize=14, fontweight='bold')
    plt.ylabel('Number of Suited Subreddits', fontsize=14, fontweight='bold')
    plt.title('Number of Subreddits with Continuous Activity by Time Delta', fontsize=16, fontweight='bold')
    plt.xticks(rotation=45, fontsize=12)
    plt.yticks(fontsize=12)
    plt.grid(False)  # Remove grid for cleaner look
    plt.tight_layout()
    # ✓ Removed: plt.savefig('results/bin_continuity_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()



def normalize_weights_by_cluster(feature_stats):
    """
    Normalize feature weights within each cluster so that they sum to 1.
    
    Parameters
    ----------
    feature_stats : dict
        Output from analyze_feature_statistics()
    
    Returns
    -------
    dict
        Same structure as input with 'Normalized_Weight' column
    """
    normalized_stats = {}
    
    for cluster_name, stats_df in feature_stats.items():
        df_norm = stats_df.copy()
        weight_sum = df_norm['Suggested_Weight'].sum()
        
        if weight_sum == 0:
            normalized_stats[cluster_name] = df_norm
            continue
        
        df_norm['Normalized_Weight'] = df_norm['Suggested_Weight'] / weight_sum
        normalized_stats[cluster_name] = df_norm
    
    return normalized_stats


def analyze_feature_statistics(
    df_merged,
    cluster_features_dict,
    continuous_subreddits_csv,
    bin_size='1ME',
    verbose=True
):
    """
    Perform descriptive statistical analysis of individual features within clusters.
    
    For each feature in each cluster, compute:
    - Min, Max, Mean, Median, Std Dev
    - % of non-zero values
    - Coefficient of Variation (Std/Mean)
    - Range (Max - Min)
    - Suggested weight based on variability and non-zero-ness
    
    Parameters
    ----------
    df_merged : pd.DataFrame
        DataFrame containing all post features with TIMESTAMP and SOURCE_SUBREDDIT columns
    cluster_features_dict : dict
        Dictionary mapping cluster names to lists of feature names
    continuous_subreddits_csv : str
        Path to CSV file containing list of continuous subreddits
    bin_size : str
        Pandas frequency string for temporal binning (default: '1ME' for 1 month)
    verbose : bool
        Whether to print detailed output
    
    Returns
    -------
    dict
        {"cluster_name": pd.DataFrame with feature statistics, ...}
    """
    import os
    
    # Ensure TIMESTAMP is datetime
    df = df_merged.copy()
    df['TIMESTAMP'] = pd.to_datetime(df['TIMESTAMP'])
    df = df.sort_values('TIMESTAMP')
    
    # Load continuous subreddits
    try:
        continuous_df = pd.read_csv(continuous_subreddits_csv)
        if 'subreddit' not in continuous_df.columns:
            col_name = continuous_df.columns[0]
            continuous_df = continuous_df.rename(columns={col_name: 'subreddit'})
        continuous_subreddits = set(continuous_df['subreddit'].str.lower().unique())
    except Exception as e:
        print(f"Error loading continuous subreddits: {e}")
        raise
    
    if verbose:
        print(f"\n{'='*80}")
        print(f"FEATURE STATISTICS ANALYSIS")
        print(f"{'='*80}")
        print(f"Loaded {len(continuous_subreddits)} continuous subreddits")
        print(f"Processing {len(cluster_features_dict)} clusters...\n")
    
    # Get all time bins
    time_bins = pd.date_range(
        start=df['TIMESTAMP'].min(),
        end=df['TIMESTAMP'].max(),
        freq=bin_size
    )
    
    # Create time bin column
    df['time_bin'] = pd.cut(df['TIMESTAMP'], bins=time_bins, right=False)
    
    # Filter for continuous subreddits
    df_continuous = df[df['SOURCE_SUBREDDIT'].str.lower().isin(continuous_subreddits)].copy()
    
    if verbose:
        print(f"Total rows for continuous subreddits: {len(df_continuous):,}")
        print(f"Time range: {df['TIMESTAMP'].min().date()} to {df['TIMESTAMP'].max().date()}")
        print(f"Number of time bins: {len(time_bins)}\n")
    
    results = {}
    
    # Process each cluster
    for cluster_name, features_list in cluster_features_dict.items():
        if verbose:
            print(f"\n{'─'*80}")
            print(f"CLUSTER: {cluster_name}")
            print(f"{'─'*80}")
            print(f"Features in this cluster: {len(features_list)}")
        
        # Collect statistics for each feature
        feature_stats = []
        
        for feature_name in features_list:
            # Check if feature exists
            if feature_name not in df_continuous.columns:
                if verbose:
                    print(f"  ⚠ Feature '{feature_name}' not found in dataframe")
                continue
            
            # Extract feature values for this cluster
            feature_values = df_continuous[feature_name].dropna()
            
            if len(feature_values) == 0:
                if verbose:
                    print(f"  ⚠ Feature '{feature_name}': NO DATA")
                continue
            
            # Compute statistics
            min_val = feature_values.min()
            max_val = feature_values.max()
            mean_val = feature_values.mean()
            median_val = feature_values.median()
            std_val = feature_values.std()
            non_zero_count = (feature_values != 0).sum()
            percent_nonzero = (non_zero_count / len(feature_values)) * 100
            
            # Coefficient of Variation (std / mean, only if mean > 0)
            if mean_val > 0:
                cv = std_val / mean_val
            else:
                cv = np.nan
            
            # Range
            range_val = max_val - min_val
            
            # Quartiles
            q25 = feature_values.quantile(0.25)
            q75 = feature_values.quantile(0.75)
            iqr = q75 - q25
            
            # Suggested weight calculation based on non-zero-ness and CV
            if percent_nonzero < 1:
                suggested_weight = 0.0
            elif percent_nonzero < 10:
                suggested_weight = 0.2 * (percent_nonzero / 100)
            elif percent_nonzero < 30:
                suggested_weight = 0.4 + 0.4 * min(cv / 2, 1.0)
            else:
                suggested_weight = 0.6 + 0.4 * min(cv / 2, 1.0)
            
            suggested_weight = min(suggested_weight, 1.0)
            
            feature_stats.append({
                'Feature': feature_name,
                'Min': min_val,
                'Max': max_val,
                'Mean': mean_val,
                'Median': median_val,
                'Std': std_val,
                'Range': range_val,
                'Q25': q25,
                'Q75': q75,
                'IQR': iqr,
                'N_samples': len(feature_values),
                'N_nonzero': non_zero_count,
                '% Non-Zero': percent_nonzero,
                'CV (Std/Mean)': cv,
                'Suggested_Weight': suggested_weight
            })
        
        # Create DataFrame from statistics
        stats_df = pd.DataFrame(feature_stats)
        
        if len(stats_df) > 0:
            stats_df = stats_df.sort_values('Suggested_Weight', ascending=False).reset_index(drop=True)
            results[cluster_name] = stats_df
            
            if verbose:
                print(f"\n  Feature Statistics Summary:")
                print(f"  {'-'*76}")
                display_cols = ['Feature', 'Mean', 'Std', '% Non-Zero', 'Suggested_Weight']
                print(stats_df[display_cols].to_string(index=False))
                print(f"\n  Summary Statistics by Weight Category:")
                high_weight = (stats_df['Suggested_Weight'] >= 0.6).sum()
                med_weight = ((stats_df['Suggested_Weight'] >= 0.3) & (stats_df['Suggested_Weight'] < 0.6)).sum()
                low_weight = ((stats_df['Suggested_Weight'] > 0) & (stats_df['Suggested_Weight'] < 0.3)).sum()
                zero_weight = (stats_df['Suggested_Weight'] == 0).sum()
                print(f"    ● High weight (≥0.6): {high_weight} features")
                print(f"    ● Medium weight (0.3-0.6): {med_weight} features")
                print(f"    ● Low weight (0.0-0.3): {low_weight} features")
                print(f"    ● Zero weight (excluded): {zero_weight} features")
                print(f"  {'-'*76}")
        else:
            if verbose:
                print(f"  ⚠ No valid features found in this cluster")
    
    return results

def plot_interactive_cluster_time_series(cluster_timeseries_parquet: str,
                                         subreddits: list = None,
                                         clusters: list = None,
                                         plot_uncertainty: bool = False,
                                         show_in_notebook: bool = False):
    """
    Create an interactive Plotly plot for cluster time series with cluster selection dropdown.
    Includes Reddit-like colors with gradient along each line (one red to darker red, the other gray to black), improved legend, and professional styling.
    Shows only smoothed series with thicker lines and visible axes.
    
    Parameters
    ----------
    cluster_timeseries_parquet : str
        Path to Parquet file containing cluster time series data with columns: subreddit, cluster, timestamp, value.
    subreddits : list, optional
        List of specific subreddit names to plot. If None, uses all available.
    clusters : list, optional
        List of cluster names to include in dropdown. If None, uses all available.
    plot_uncertainty : bool, optional
        Whether to plot uncertainty bands (not used in this version).
    show_in_notebook : bool, optional
        If True, displays the interactive plot in the notebook. If False, saves to HTML only (default False).
    
    Returns
    -------
    None
        Displays the interactive plot if show_in_notebook=True, or saves to HTML file.
    """
    # Load cluster time series data
    df_cluster = pd.read_parquet(cluster_timeseries_parquet)
    df_cluster['timestamp'] = pd.to_datetime(df_cluster['timestamp'])
    
    # Filter subreddits if specified
    if subreddits is not None:
        df_cluster = df_cluster[df_cluster['subreddit'].isin(subreddits)].copy()
    
    # Get available clusters
    available_clusters = df_cluster['cluster'].unique().tolist()
    if clusters is not None:
        available_clusters = [c for c in available_clusters if c in clusters]
    
    # Prepare data for each cluster
    cluster_data = {}
    for cluster_name in available_clusters:
        traces = []
        cluster_df = df_cluster[df_cluster['cluster'] == cluster_name].copy()
        unique_subreddits = cluster_df['subreddit'].unique().tolist()
        
        for sub_idx, subreddit_name in enumerate(unique_subreddits):
            sub_df = cluster_df[cluster_df['subreddit'] == subreddit_name].copy()
            if not sub_df.empty:
                sub_df.set_index('timestamp', inplace=True)
                sub_df = sub_df.sort_index()
                smoothed = sub_df['value'].rolling(window=3, center=True).mean()
                
                # Create gradient along the line: one red to darker red, the other gray to black
                x_vals = smoothed.index
                y_vals = smoothed.values
                num_points = len(x_vals)
                
                # Create segments for gradient
                for i in range(num_points - 1):
                    ratio = i / max(1, num_points - 2)  # From 0 to 1
                    
                    if sub_idx == 0:
                        # First subreddit: red to darker red (not to black)
                        r = int(255 - ratio * 127)  # From 255 to 128
                        g = 0
                        b = 0
                    else:
                        # Second subreddit: gray to black
                        gray = int(128 * (1 - ratio))
                        r = gray
                        g = gray
                        b = gray
                    
                    color = f'#{r:02x}{g:02x}{b:02x}'
                    
                    traces.append(go.Scatter(
                        x=[x_vals[i], x_vals[i+1]],
                        y=[y_vals[i], y_vals[i+1]],
                        mode='lines',
                        line=dict(width=7, color=color),  # Thicker line
                        name=f'{subreddit_name}',
                        showlegend=(i == 0),  # Show legend only for first segment
                        visible=False,  # Initially hidden
                        hoverinfo='skip'  # Skip hover for segments
                    ))
                
                # Add a single hover point at the end for the whole line
                traces.append(go.Scatter(
                    x=[x_vals[-1]],
                    y=[y_vals[-1]],
                    mode='markers',
                    marker=dict(size=0, color='rgba(0,0,0,0)'),  # Invisible marker
                    name=f'{subreddit_name}',
                    showlegend=False,
                    visible=False,
                    hovertemplate=f'{subreddit_name} <br>Date: %{{x}}<br>Value: %{{y:.3f}}<extra></extra>'
                ))
        
        cluster_data[cluster_name] = traces

    # Create figure with dropdown
    fig = go.Figure()

    # Add all traces
    for cluster_traces in cluster_data.values():
        for trace in cluster_traces:
            fig.add_trace(trace)

    # Create dropdown buttons
    buttons = []
    for i, cluster_name in enumerate(available_clusters):
        visible = [False] * len(fig.data)
        start_idx = sum(len(cluster_data[c]) for c in available_clusters[:i])
        end_idx = start_idx + len(cluster_data[cluster_name])
        for j in range(start_idx, end_idx):
            visible[j] = True
        
        buttons.append(dict(
            label=cluster_name,
            method='update',
            args=[{'visible': visible},
                  {'title': {'text': f'Time Series: {cluster_name}',
                             'x': 0.5,
                             'xanchor': 'center',
                             'font': {'size': 24, 'color': '#2c3e50', 'family': 'Arial', 'weight': 'bold'}},
                   'yaxis': {'title': {'text': 'Average Value',
                                       'font': {'size': 18, 'color': '#2c3e50', 'family': 'Arial'}},
                             'tickfont': {'size': 14, 'color': '#2c3e50', 'family': 'Arial'},
                             'showticklabels': True,
                             'showgrid': True,
                             'gridwidth': 1,
                             'gridcolor': 'rgba(200, 200, 200, 0.3)',
                             'zeroline': True,
                             'zerolinewidth': 2,
                             'zerolinecolor': 'lightgray'},
                   'xaxis': {'title': {'text': 'Date',
                                       'font': {'size': 18, 'color': '#2c3e50', 'family': 'Arial'}},
                             'tickfont': {'size': 14, 'color': '#2c3e50', 'family': 'Arial'},
                             'showticklabels': True,
                             'showgrid': True,
                             'gridwidth': 1,
                             'gridcolor': 'rgba(200, 200, 200, 0.3)',
                             'zeroline': False}}]
        ))

    # Update layout with professional styling
    fig.update_layout(
        updatemenus=[dict(
            active=0,
            buttons=buttons,
            x=0.0,
            xanchor='left',
            y=1.08,
            yanchor='top',
            bgcolor='rgba(255, 255, 255, 0.9)',
            bordercolor='rgba(0, 0, 0, 0.5)',
            borderwidth=1,
            font=dict(size=12, family='Arial', color='#2c3e50')
        )],
        title={
            'text': f'Time Series: {available_clusters[0]}',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 24, 'color': '#2c3e50', 'family': 'Arial', 'weight': 'bold'},
            'y': 0.98,
            'yanchor': 'top'
        },
        xaxis_title={
            'text': 'Date',
            'font': {'size': 18, 'color': '#2c3e50', 'family': 'Arial'}
        },
        yaxis_title={
            'text': 'Average Value',
            'font': {'size': 18, 'color': '#2c3e50', 'family': 'Arial'}
        },
        xaxis=dict(
            showgrid=True,
            gridwidth=1,
            gridcolor='rgba(200, 200, 200, 0.3)',
            zeroline=False,
            showline=True,
            linewidth=2,
            linecolor='black',
            mirror=True,
            tickfont=dict(size=14, color='#2c3e50', family='Arial')
        ),
        yaxis=dict(
            showgrid=True,
            gridwidth=1,
            gridcolor='rgba(200, 200, 200, 0.3)',
            zeroline=True,
            zerolinewidth=2,
            zerolinecolor='lightgray',
            showline=True,
            linewidth=2,
            linecolor='black',
            mirror=True,
            tickfont=dict(size=14, color='#2c3e50', family='Arial')
        ),
        showlegend=True,
        legend=dict(
            x=1.02,
            y=1,
            bgcolor='rgba(255, 255, 255, 0.9)',
            bordercolor='rgba(0, 0, 0, 0.5)',
            borderwidth=1,
            font=dict(size=12, family='Arial', color='#2c3e50')
        ),
        plot_bgcolor='white',
        paper_bgcolor='white',
        width=1200,
        height=700,
        margin=dict(l=80, r=180, t=120, b=80),
        font=dict(family='Arial', size=14, color='#2c3e50')
    )

    # Set initial visibility for first cluster
    for i in range(len(cluster_data[available_clusters[0]])):
        fig.data[i].visible = True

    # Save to HTML file
    fig.write_html('data/interactive_cluster_time_series.html')
    
    # Show in notebook only if requested
    if show_in_notebook:
        fig.show()
    else:
        print("✓ Interactive plot saved to: data/interactive_cluster_time_series.html")


def create_functional_connections_csv_from_timeseries(
    cluster_timeseries_parquet,
    continuous_subreddits_csv,
    output_prefix="results/cluster_subreddit_correlation",
    alpha=0.05
):
    """
    Create functional connections CSV (source, target, correlation, pvalue) directly from time series data.
    
    Combines the correlation calculation logic from create_cluster_subreddit_correlation_heatmaps()
    with the efficient vectorized CSV export from matrices_to_functional_connections_csv().
    
    This function:
    1. Loads per-subreddit cluster time series from Parquet
    2. For each cluster: aligns time series and calculates pairwise Spearman correlations (ARIMA pre-whitening)
    3. Exports ONLY significant connections (p < alpha) as CSV with columns:
       SOURCE_SUBREDDIT, TARGET_SUBREDDIT, correlation, pvalue
    4. Skips matrix intermediate step - goes directly to edge list format
    
    Parameters
    ----------
    cluster_timeseries_parquet : str
        Path to Parquet file with per-subreddit cluster time series
        Expected columns: subreddit, cluster, timestamp, value
    continuous_subreddits_csv : str
        Path to CSV with list of subreddits (for filtering)
    output_prefix : str
        Directory for output files (default 'results/cluster_subreddit_correlation')
    alpha : float
        Significance level (default 0.05)
        
    Returns
    -------
    dict
        Keys: cluster names
        Values: dict with:
            - 'csv_path': path to saved CSV
            - 'num_connections': number of significant connections
            - 'num_subreddits': number of subreddits in cluster
            - 'df': DataFrame with connections
    """
    import os
    import pandas as pd
    import numpy as np
    from tqdm import tqdm
    
    # Load cluster time series from Parquet
    cluster_ts_df = pd.read_parquet(cluster_timeseries_parquet)
    
    # Load continuous subreddits for filtering
    continuous_subs_df = pd.read_csv(continuous_subreddits_csv)
    if 'subreddit' not in continuous_subs_df.columns:
        col_name = continuous_subs_df.columns[0]
        continuous_subs_df = continuous_subs_df.rename(columns={col_name: 'subreddit'})
    
    continuous_subreddits = set(continuous_subs_df['subreddit'].str.lower().unique())
    
    # Get unique clusters
    clusters = cluster_ts_df['cluster'].unique()
    
    results = {}
    
    # Process each cluster
    for cluster_name in tqdm(clusters, desc="Computing functional connections", unit="cluster"):
        # Extract time series for this cluster across all subreddits
        cluster_data = cluster_ts_df[cluster_ts_df['cluster'] == cluster_name].copy()
        
        subreddits_in_cluster = cluster_data['subreddit'].unique()
        
        if len(subreddits_in_cluster) < 2:
            continue
        
        # Pivot to get subreddit × timestamp matrix for this cluster
        subreddit_timeseries = {}
        all_timestamps = set()
        
        for subreddit in subreddits_in_cluster:
            sub_data = cluster_data[cluster_data['subreddit'] == subreddit].copy()
            sub_data = sub_data.sort_values('timestamp')
            
            ts = sub_data.set_index('timestamp')['value']
            subreddit_timeseries[subreddit] = ts
            all_timestamps.update(ts.index)
        
        # Align all time series to common timestamps
        all_timestamps = sorted(all_timestamps)
        
        aligned_timeseries = {}
        for sub, ts in subreddit_timeseries.items():
            ts_aligned = ts.reindex(all_timestamps)
            # Forward and backward fill for missing values
            ts_aligned = ts_aligned.fillna(method='ffill').fillna(method='bfill')
            aligned_timeseries[sub] = ts_aligned.values
        
        # Remove subreddits with too many NaN values
        aligned_timeseries = {
            sub: ts for sub, ts in aligned_timeseries.items() 
            if np.isnan(ts).sum() / len(ts) < 0.5  # Keep if <50% NaN
        }
        
        if len(aligned_timeseries) < 2:
            continue
        
        # Calculate correlation matrix using ARIMA pre-whitening
        subreddits = list(aligned_timeseries.keys())
        n_subs = len(subreddits)
        
        correlation_matrix = np.zeros((n_subs, n_subs))
        pvalue_matrix = np.zeros((n_subs, n_subs))
        
        for i, sub_x in enumerate(subreddits):
            signal_x = aligned_timeseries[sub_x]
            
            for j, sub_y in enumerate(subreddits):
                if i == j:
                    correlation_matrix[i, j] = 1.0
                    pvalue_matrix[i, j] = 0.0
                elif i < j:
                    signal_y = aligned_timeseries[sub_y]
                    
                    result = calculate_spearman_correlation_with_significance(
                        signal_x,
                        signal_y,
                        autocorr_correction="strategy3",
                        alpha=alpha,
                        verbose=False
                    )
                    
                    rho = result['correlation']
                    p_val = result['p_value']
                    
                    correlation_matrix[i, j] = rho
                    correlation_matrix[j, i] = rho
                    pvalue_matrix[i, j] = p_val
                    pvalue_matrix[j, i] = p_val
        
        # =====================================================================
        # VECTORIZED CONVERSION TO CSV (no matrix intermediate step)
        # =====================================================================
        
        # Create DataFrames for vectorized operations
        corr_df = pd.DataFrame(correlation_matrix, index=subreddits, columns=subreddits)
        pval_df = pd.DataFrame(pvalue_matrix, index=subreddits, columns=subreddits)
        
        # Extract subreddit names and matrix values as arrays
        subreddit_array = np.array(subreddits)
        n = len(subreddits)
        
        corr_values = corr_df.values
        pval_values = pval_df.values
        
        # Get indices for upper triangle (i < j) - no duplicates
        i_indices, j_indices = np.triu_indices(n, k=1)
        
        # Filter only significant connections (p < alpha)
        significant_mask = pval_values[i_indices, j_indices] < alpha
        i_sig = i_indices[significant_mask]
        j_sig = j_indices[significant_mask]
        
        # Create edge list DataFrame
        df_connections = pd.DataFrame({
            'SOURCE_SUBREDDIT': subreddit_array[i_sig],
            'TARGET_SUBREDDIT': subreddit_array[j_sig],
            'correlation': corr_values[i_sig, j_sig],
            'pvalue': pval_values[i_sig, j_sig]
        })
        
        # Save to CSV
        safe_cluster_name = cluster_name.replace('/', '_').replace(' ', '_')
        cluster_output_dir = os.path.join(output_prefix, safe_cluster_name)
        os.makedirs(cluster_output_dir, exist_ok=True)
        
        csv_path = os.path.join(cluster_output_dir, "functional_connections.csv")
        df_connections.to_csv(csv_path, index=False)
        
        # Store results
        results[cluster_name] = {
            'csv_path': csv_path,
            'num_connections': len(df_connections),
            'num_subreddits': len(subreddits),
            'df': df_connections
        }
        
        # print(f"✓ {cluster_name} → {csv_path}\n")
    
    return results


def calculate_spearman_correlation_with_significance(
    signal_x: np.ndarray, 
    signal_y: np.ndarray,
    autocorr_correction: str = "strategy3",
    alpha: float = 0.05,
    verbose: bool = False
) -> dict:
    """
    Calculate Spearman correlation coefficient between two time series with 
    proper handling of autocorrelation using ARIMA pre-whitening.
    
    Parameters
    ----------
    signal_x : np.ndarray
        First time series signal (1D array).
    signal_y : np.ndarray
        Second time series signal (1D array).
    autocorr_correction : str, optional
        Strategy to handle autocorrelation. Only "strategy3" (pre-whitening) is supported.
        Default is "strategy3".
    alpha : float, optional
        Significance level. Alpha used for significance testing. Default is 0.05.
    verbose : bool, optional
        If True, prints detailed information about the calculation.
        Default is False.
    
    Returns
    -------
    dict
        Dictionary containing:
        - 'correlation': Spearman correlation coefficient (ρ)
        - 'p_value': p-value for the correlation
        - 'is_significant': Boolean indicating if p-value < alpha
        - 'n': Original sample size
        - 'n_eff': Effective sample size (after pre-whitening)
        - 'strategy': The strategy used
        - 'alpha_used': The alpha level used in the test
    """
    # Remove pairs with NaN values
    valid_mask = ~(np.isnan(signal_x) | np.isnan(signal_y))
    x_clean = signal_x[valid_mask]
    y_clean = signal_y[valid_mask]
    n = len(x_clean)
    
    if n < 3:
        return {
            'correlation': np.nan,
            'p_value': np.nan,
            'is_significant': False,
            'n': n,
            'n_eff': n,
            'strategy': 'strategy3',
            'alpha_used': alpha,
            'error': 'Insufficient data (n < 3)'
        }
    
    # STRATEGY 3: Pre-whitening using ARIMA residuals
    x_residuals = pre_whiten_signal(x_clean)
    y_residuals = pre_whiten_signal(y_clean)
    
    # Remove NaN values introduced by pre-whitening
    valid_mask_residuals = ~(np.isnan(x_residuals) | np.isnan(y_residuals))
    x_resid_clean = x_residuals[valid_mask_residuals]
    y_resid_clean = y_residuals[valid_mask_residuals]
    n_eff = len(x_resid_clean)
    
    if n_eff < 3:
        return {
            'correlation': np.nan,
            'p_value': np.nan,
            'is_significant': False,
            'n': n,
            'n_eff': n_eff,
            'strategy': 'strategy3',
            'alpha_used': alpha,
            'error': 'Insufficient residuals after pre-whitening'
        }
    
    rho, p_value = stats.spearmanr(x_resid_clean, y_resid_clean)
    is_significant = p_value < alpha
    
    if verbose:
        print(f"ARIMA Pre-whitening Correlation Analysis:")
        print(f"  Original sample size (n): {n}")
        print(f"  Sample size after pre-whitening (n_eff): {n_eff}")
        print(f"  Spearman ρ (on residuals): {rho:.4f}")
        print(f"  p-value: {p_value:.6f}")
        print(f"  Alpha level: {alpha}")
        print(f"  Significant: {is_significant}")
    
    return {
        'correlation': rho,
        'p_value': p_value,
        'is_significant': is_significant,
        'n': n,
        'n_eff': n_eff,
        'strategy': 'strategy3',
        'alpha_used': alpha
    }



# --------------------------
# Brain coordinates raw data
# --------------------------
BRAIN_COORDINATES_RAW = dedent(""" 
                  LPC L6 -43±3.5 -67±4.1 24±4.8 
                  LPC L9 -51±5.1 -57±4.4 23±5.2 
                  LPC L7 -47±3.5 -63±3.7 34±3.9 
                  LPC L11 -53±1.8 -54±3.7 36±6.3 
                  LPC L12 -54±4.9 -48±5.4 30±4.6 
                  LPC L3 -36±5.9 -78±4.9 32±4.3 
                  LPC L13 -52±2.9 -49±4.7 45±4.3 
                  LPC L14 -57±1.9 -41±2.7 31±4.6 
                  LPC L8 -31±2.5 -53±5.2 49±5.9 
                  LPC L5 -31±3.1 -65±3.2 45±4.2 
                  LPC L4 -30±2.4 -75±4.6 37±4.3 
                  LPC L1 -37±3.2 -81±2.6 21±4.1 
                  LPC L15 -51±4.1 -38±3.3 42±4.2 
                  LPC L10 -38±5.0 -50±5.9 44±3.9 
                  LPC L2 -25±3.0 -72±5.5 34±3.7 
                  MPC L10 -5±1.5 -55±3.2 26±2.9 
                  MPC L8 -9±2.8 -47±2.7 34±3.9 
                  MPC L6 -5±1.1 -59±1.6 37±4.3 
                  MPC L7 -10±1.4 -69±4.2 31±4.1 
                  SPFC L13 -17±2.3 53±6.3 29±6.9 
                  SPFC L6 -37±3.3 20±5.0 42±3.9 
                  SPFC L12 -5±0.8 54±4.7 33±4.5 
                  SPFC L15 -6±1.1 56±6.1 18±3.2 
                  SPFC L4 -34±5.0 19±5.4 48±6.9 
                  SPFC L10 -6±1.5 40±3.8 46±5.5 
                  SPFC L5 -9±2.4 26±3.4 57±2.8 
                  SPFC L14 -8±2.6 47±4.1 18±7.5 
                  SPFC L1 -8±2.9 10±2.1 65±1.5 
                  VTC L6 -33±4.1 -23±1.6 -22±1.3 
                  VTC L5 -29±1.1 -39±1.5 -13±0.9 
                  VTC L1 -47±5.1 -66±4.1 -9±5.3 
                  VTC L4 -43±2.1 -48±4.6 -14±2.6 
                  VTC L3 -50±3.6 -55±5.4 -14±4.9 
                  VTC L2 -45±3.9 -59±4.3 -11±2.4 
                  LPC R7 52±4.7 -53±3.6 28±4.7 
                  LPC R5 48±5.3 -58±3.7 25±4.8 
                  LPC R8 43±4.1 -61±4.2 45±4.2 
                  LPC R9 50±5.4 -52±3.7 42±5.1 
                  LPC R10 54±5.3 -46±2.8 32±2.8 
                  LPC R3 45±4.0 -68±2.7 26±4.9 
                  LPC R12 55±4.7 -41±3.2 42±4.9 
                  SPFC R17 28±1.5 58±2.4 7±4.9 
                  SPFC R15 20±2.0 52±2.8 31±3.5 
                  SPFC R8 12±3.3 25±3.7 57±3.2 
                  SPFC R16 9±1.2 57±2.7 17±1.7 
                  SPFC R14 7±0.7 45±4.4 40±2.4 
                  SPFC R12 17±2.5 40±5.1 47±2.8 
                  SPFC R6 39±2.9 18±5.8 48±5.1 
                  SPFC R2 10±3.1 8±4.8 65±4.4 
                  VTC R2 42±1.2 -14±5.1 -31±2.5 
                  VTC R1 30±1.2 -25±3.7 -21±2.0 
                  IPFC R7 49±2.4 35±3.2 -1±2.2 
                  IPFC R4 52±3.2 25±3.2 13±3.0 
                  IPFC R8 41±2.3 54±2.3 -3±4.1 
                  IPFC R3 46±2.5 29±3.5 28±4.0 
                  IPFC R9 31±1.9 41±3.3 -14±1.5 """).strip()

CONCEPT_KEYWORDS = {
    "social": ["relationship", "sex", "psychedelics", "health", "fitness"],
    "communal": ["news", "politics", "history", "culture", "philosophy", "reading", "writing", "education", "animals", "plants"],
    "professional": ["business", "finance", "crypto", "technology", "sciences", "engineering"],
    "visual": ["tv", "movies", "gaming", "pictures", "videos", "gifs", "music", "art", "design", "crafts", "fashion", "funny", "memes"],
    "locational": ["sport", "sports", "travel", "food"]
}

CONCEPT_REGIONS = {
    "social": ["L6", "L7", "L9", "L11", "R5", "R7"],
    "communal": ["L6", "L7", "L9"],
    "professional": ["L6", "L7", "R5", "R7"],
    "visual": ["L2", "L4", "L5", "L8", "R6", "R11"],
    "locational": ["L11", "L12", "L14", "R8"]
}


def parse_brain_coordinates(raw_data_string=BRAIN_COORDINATES_RAW):
    """
    Parse brain coordinates from raw data string.
    Returns: dictionary mapping region label to (x, y, z) coordinates.
    """
    pattern = re.compile(
        r'^(?P<region>[A-Z]+)\s+(?P<label>[LR]?\w+)\s+'
        r'(?P<x>-?\d+(?:\.\d+)?)±(?P<xstd>\d+(?:\.\d+)?)\s+'
        r'(?P<y>-?\d+(?:\.\d+)?)±(?P<ystd>\d+(?:\.\d+)?)\s+'
        r'(?P<z>-?\d+(?:\.\d+)?)±(?P<zstd>\d+(?:\.\d+)?)$'
    )
    
    coord_rows = []
    for line in raw_data_string.splitlines():
        m = pattern.match(line.strip())
        if m:
            gd = m.groupdict()
            coord_rows.append({
                'region': gd['label'],
                'x': float(gd['x']),
                'y': float(gd['y']),
                'z': float(gd['z'])
            })
    
    coords_df = pd.DataFrame(coord_rows)
    region_to_coord = {row['region']: (row['x'], row['y'], row['z']) 
                       for idx, row in coords_df.iterrows()}
    return region_to_coord


def map_category_to_concept(source_cat, concepts=CONCEPT_KEYWORDS):
    """
    Map a subreddit category to a brain concept.
    """
    if pd.isna(source_cat):
        return "None"
    
    cat = source_cat.lower().strip()
    
    for concept, keywords in concepts.items():
        for key in keywords:
            if key in cat:
                return concept
    
    return "None"


def assign_subreddit_concepts(reddit_df):
    """
    Add 'concept' column to reddit dataframe based on Category1_SOURCE.
    """
    reddit_df = reddit_df.copy()
    reddit_df['concept'] = reddit_df['Category1_SOURCE'].apply(map_category_to_concept)
    return reddit_df


def get_subreddit_coordinates(
    reddit_df,
    continuous_subreddits_csv,
    region_to_coord=None,
    offset_radius=2.0,
    random_seed=None
):
    """
    Assign 3D brain coordinates to subreddits.
    
    Parameters:
    - reddit_df: DataFrame with 'SOURCE_SUBREDDIT' and 'concept' columns
    - continuous_subreddits_csv: Path to CSV with continuous subreddit names
    - region_to_coord: Dict mapping region labels to (x,y,z) coordinates
    - offset_radius: Radius of random jitter around region center
    - random_seed: Optional seed for reproducibility
    
    Returns:
    - DataFrame with columns: label, concept, regions, x, y, z
    """
    if random_seed is not None:
        np.random.seed(random_seed)
    
    if region_to_coord is None:
        region_to_coord = parse_brain_coordinates()
    
    # Load continuous subreddits
    continuous_subs = pd.read_csv(continuous_subreddits_csv)
    continuous_subreddit_names = set(continuous_subs['subreddit'].tolist())
    
    # Build dataframe with concept and regions
    final_rows = []
    for concept in reddit_df['concept'].unique():
        subreddits = reddit_df[reddit_df['concept'] == concept]
        regions = CONCEPT_REGIONS.get(concept, [])
        
        for _, sub_row in subreddits.iterrows():
            if sub_row['SOURCE_SUBREDDIT'] in continuous_subreddit_names:
                final_rows.append({
                    'label': sub_row['SOURCE_SUBREDDIT'],
                    'concept': concept,
                    'regions': regions
                })
    
    final_df = pd.DataFrame(final_rows)
    
    # Assign coordinates
    final_rows_with_coords = []
    for _, row in final_df.iterrows():
        x, y, z = _get_coordinates_for_subreddit(
            row['regions'], 
            region_to_coord, 
            offset_radius
        )
        final_rows_with_coords.append({
            'label': row['label'],
            'concept': row['concept'],
            'regions': row['regions'],
            'x': x,
            'y': y,
            'z': z
        })
    
    return pd.DataFrame(final_rows_with_coords)


def _get_coordinates_for_subreddit(regions, region_to_coord, offset_radius=2.0):
    """
    Pick a region randomly and return coordinates with random offset.
    """
    if not regions:
        return None, None, None
    
    region = np.random.choice(regions)
    base_coord = region_to_coord.get(region, (0, 0, 0))
    
    offset = np.random.normal(scale=offset_radius, size=3)
    x = base_coord[0] + offset[0]
    y = base_coord[1] + offset[1]
    z = base_coord[2] + offset[2]
    
    return x, y, z


def load_brain_mesh():
    """
    Load MNI152 brain template and return mesh geometry.
    
    Returns:
    - verts_mni: Vertices in MNI space (flipped L-R)
    - faces: Triangular faces
    """
    mni = datasets.fetch_icbm152_2009()
    t1_img = nib.load(mni['t1'])
    mask_img = nib.load(mni['mask'])
    data = t1_img.get_fdata()
    mask = mask_img.get_fdata().astype(bool)
    data_brain = np.where(mask, data, 0)
    data_ds = data_brain[::2, ::2, ::2]  # downsample
    
    level = 0.5 * (data_ds.max() - data_ds.min()) + data_ds.min()
    verts, faces, _, _ = measure.marching_cubes(data_ds, level=level)
    affine = t1_img.affine
    verts_mni = nib.affines.apply_affine(affine, verts * 2)
    verts_mni[:, 0] *= -1  # flip L-R
    
    return verts_mni, faces


def create_brain_mesh_trace(verts_mni, faces):
    """
    Create a Plotly Mesh3d trace for the brain.
    """
    return go.Mesh3d(
        x=verts_mni[:, 0],
        y=verts_mni[:, 1],
        z=verts_mni[:, 2],
        i=faces[:, 0],
        j=faces[:, 1],
        k=faces[:, 2],
        color='red',
        opacity=0.15,
        name='Brain',
        hoverinfo='skip'
    )

# ...existing code...

def _build_concept_color_palette(concept_list):
    """
    Build a color palette for concepts.
    """
    palette = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A",
               "#19D3F3", "#FF6692", "#B6E880", "#FF97FF", "#FECB52"]
    while len(palette) < len(concept_list):
        palette += palette
    return {c: palette[i] for i, c in enumerate(concept_list)}


def _build_point_positions_and_scatter_traces(
    final_df,
    concept_color,
    offset_jitter=0.3
):
    """
    Build point positions dict and scatter traces for each concept.
    
    Returns:
    - point_positions: dict mapping label -> (x, y, z)
    - scatter_traces: list of go.Scatter3d traces
    """
    point_positions = {}
    scatter_traces = []
    
    for concept in final_df['concept'].unique():
        sub = final_df[final_df['concept'] == concept]
        x = sub['x'].values + np.random.normal(scale=offset_jitter, size=len(sub))
        y = sub['y'].values + np.random.normal(scale=offset_jitter, size=len(sub))
        z = sub['z'].values + np.random.normal(scale=offset_jitter, size=len(sub))
        
        labels = sub['label'].tolist()
        for label, xi, yi, zi in zip(labels, x, y, z):
            point_positions[label] = (float(xi), float(yi), float(zi))
        
        hover_text = [f"{label} ({concept})" for label in labels]
        
        scatter_traces.append(go.Scatter3d(
            x=x, y=y, z=z,
            mode="markers",
            marker=dict(size=4, color=concept_color[concept]),
            hoverinfo="text",
            text=hover_text,
            name=concept,
            showlegend=True
        ))
    
    return point_positions, scatter_traces


def hebbian_plot(
    reddit_df,
    final_df,
    verts_mni,
    faces,
    line_color="#00CC96",
    line_opacity=0.05,
    width_min=1.0,
    width_max=4.0,
    offset_jitter=0.3,
    zoom_factor=1.5
):
    """
    Plot subreddits on 3D brain coordinates with Hebbian-style connections.
    Stronger connections appear visually stronger due to overlapping lines.
    
    Parameters:
    - reddit_df: DataFrame with SOURCE_SUBREDDIT and TARGET_SUBREDDIT columns
    - final_df: DataFrame with subreddit coordinates (label, concept, x, y, z)
    - verts_mni: Brain mesh vertices in MNI space
    - faces: Brain mesh faces
    - line_color: Color for connection lines
    - line_opacity: Opacity of connection lines
    - width_min, width_max: Min/max line width
    - offset_jitter: Jitter applied to point positions
    - zoom_factor: Camera zoom factor
    
    Returns:
    - fig: Plotly Figure object
    """
    from collections import Counter
    
    # Precompute connections
    pair_counts = Counter(zip(reddit_df['SOURCE_SUBREDDIT'], reddit_df['TARGET_SUBREDDIT']))
    
    # Build color palette
    concept_list = final_df['concept'].unique()
    concept_color = _build_concept_color_palette(concept_list)
    
    # Build point positions and scatter traces
    point_positions, scatter_traces = _build_point_positions_and_scatter_traces(
        final_df,
        concept_color,
        offset_jitter=offset_jitter
    )
    
    # Create brain mesh
    brain_mesh = go.Mesh3d(
        x=verts_mni[:, 0],
        y=verts_mni[:, 1],
        z=verts_mni[:, 2],
        i=faces[:, 0],
        j=faces[:, 1],
        k=faces[:, 2],
        color='red',
        opacity=0.15,
        hoverinfo='skip',
        name='Brain'
    )
    
    # Build figure
    fig = go.Figure(data=[brain_mesh] + scatter_traces)
    
    # Add connection lines (Hebbian-style, stacked)
    for (src, tgt), count in pair_counts.items():
        p1 = point_positions.get(src)
        p2 = point_positions.get(tgt)
        if p1 is None or p2 is None:
            continue
        
        width = np.clip(count, width_min, width_max)
        for _ in range(count):
            fig.add_trace(go.Scatter3d(
                x=[p1[0], p2[0]],
                y=[p1[1], p2[1]],
                z=[p1[2], p2[2]],
                mode='lines',
                line=dict(color=line_color, width=width),
                opacity=line_opacity,
                showlegend=False,
                hoverinfo='skip'
            ))
    
    # Camera and layout
    initial_eye = dict(
        x=0.5 * zoom_factor,
        y=0.5 * zoom_factor,
        z=0.5 * zoom_factor
    )
    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode='data',
            camera=dict(eye=initial_eye)
        ),
        paper_bgcolor='black',
        plot_bgcolor='black',
        font=dict(color='white'),
        margin=dict(l=0, r=0, t=0, b=0),
        showlegend=True,
        updatemenus=[dict(
            type="buttons",
            x=0.0,
            y=1,
            showactive=False,
            active=0,
            bgcolor='darkgray',
            bordercolor='black',
            font=dict(color='white'),
            buttons=[
                dict(
                    label="Hide Brain",
                    method="update",
                    args=[{"visible": [False] + [True] * (len(fig.data) - 1)}]
                ),
                dict(
                    label="Show Brain",
                    method="update",
                    args=[{"visible": [True] + [True] * (len(fig.data) - 1)}]
                )
            ]
        )]
    )
    
    return fig

# ...existing code...

CLUSTER_MAPPING = {
    "Affective_and_Emotional_Cluster": "Emotional",
    "Cognitive_Control_and_Reasoning_Cluster": "Cognitive",
    "Social_and_Self-Reference_Cluster": "Social",
    "Somatic_and_Perceptual_Cluster": "Perceptual",
    "Spatial_and_Motion_Orientation_Cluster": "Spatial",
    "Temporal_Perspective_and_Verbal_Aspect_Cluster": "Temporal"
}


def _load_cluster_files(clusters_base_path):
    """
    Load all cluster CSV files from the clusters directory.
    
    Returns:
    - cluster_files: dict mapping cluster_name -> DataFrame
    """
    from pathlib import Path
    
    clusters_base_path = Path(clusters_base_path)
    cluster_files = {}
    
    for cluster_folder in sorted(clusters_base_path.glob("*_Cluster")):
        csv_path = cluster_folder / "functional_connections.csv"
        if csv_path.exists():
            cluster_name = cluster_folder.name
            cluster_files[cluster_name] = pd.read_csv(csv_path)
    
    return cluster_files


def _build_scatter_and_positions(final_df, offset_jitter=0.3):
    """
    Build subreddit scatter traces and point positions from final_df.
    
    Returns:
    - point_positions: dict mapping label -> (x, y, z)
    - scatter_traces: list of go.Scatter3d traces
    """
    concept_list = final_df['concept'].unique()
    concept_color = _build_concept_color_palette(concept_list)
    
    point_positions = {}
    scatter_traces = []
    
    for concept in concept_list:
        sub = final_df[final_df['concept'] == concept]
        x = sub['x'].values + np.random.normal(scale=offset_jitter, size=len(sub))
        y = sub['y'].values + np.random.normal(scale=offset_jitter, size=len(sub))
        z = sub['z'].values + np.random.normal(scale=offset_jitter, size=len(sub))
        
        labels = sub['label'].tolist()
        
        for label, xi, yi, zi in zip(labels, x, y, z):
            point_positions[label] = (xi, yi, zi)
        
        scatter = go.Scatter3d(
            x=x,
            y=y,
            z=z,
            mode='markers',
            marker=dict(size=5, color=concept_color[concept], opacity=0.9),
            name=concept,
            hovertemplate="%{text}<extra></extra>",
            text=[f"{label} ({concept})" for label in labels]
        )
        
        scatter_traces.append(scatter)
    
    return point_positions, scatter_traces


def _build_connection_traces(
    cluster_files,
    point_positions,
    line_color='#00FFFB',
    structural_connectivity_matrix=None
):
    """
    Build connection traces for each cluster.
    
    Parameters:
    - cluster_files: dict of cluster DataFrames
    - point_positions: dict mapping label -> (x, y, z)
    - line_color: color for connection lines
    - structural_connectivity_matrix: optional matrix to filter out structural connections
    
    Returns:
    - connection_traces_dict: dict mapping cluster_name -> list of traces
    """
    connection_traces_dict = {}
    
    for cluster_name, con_df in cluster_files.items():
        traces_for_cluster = []
        
        for _, row in con_df.iterrows():
            s1 = row['SOURCE_SUBREDDIT']
            s2 = row['TARGET_SUBREDDIT']
            corr = row['correlation']
            width = max(1, min(5, abs(corr) * 10))
            
            try:
                p1 = point_positions[s1]
                p2 = point_positions[s2]
                
                # Check if this connection exists in structural connectivity
                is_structural = False
                if structural_connectivity_matrix is not None:
                    try:
                        if (s1 in structural_connectivity_matrix.index and 
                            s2 in structural_connectivity_matrix.columns):
                            if structural_connectivity_matrix.loc[s1, s2] > 0:
                                is_structural = True
                    except:
                        pass
                
                # Skip if filtering structural connections and this is structural
                if structural_connectivity_matrix is not None and is_structural:
                    continue
                
                trace = go.Scatter3d(
                    x=[p1[0], p2[0]],
                    y=[p1[1], p2[1]],
                    z=[p1[2], p2[2]],
                    mode='lines',
                    line=dict(color=line_color, width=width),
                    showlegend=False,
                    hoverinfo='skip',
                    visible=False
                )
                traces_for_cluster.append(trace)
            except KeyError:
                pass
        
        connection_traces_dict[cluster_name] = traces_for_cluster
    
    return connection_traces_dict


def _build_cluster_buttons(connection_traces_dict, scatter_traces_count):
    """
    Build dropdown buttons for cluster selection.
    
    Returns:
    - buttons: list of button dicts for updatemenus
    """
    buttons = []
    num_scatter = scatter_traces_count + 1  # +1 for brain_mesh
    start_idx = num_scatter
    
    for cluster_name in sorted(connection_traces_dict.keys()):
        num_traces = len(connection_traces_dict[cluster_name])
        visible = [True] * num_scatter + [False] * sum(len(t) for t in connection_traces_dict.values())
        
        for i in range(start_idx, start_idx + num_traces):
            visible[i] = True
        
        short_label = CLUSTER_MAPPING.get(cluster_name, cluster_name)
        
        buttons.append(
            dict(
                label=short_label,
                method="update",
                args=[{"visible": visible}]
            )
        )
        
        start_idx += num_traces
    
    return buttons


def plot_subreddits_with_clusters(
    final_df,
    verts_mni,
    faces,
    clusters_base_path,
    structural_connectivity_matrix=None,
    line_color='#00FFFB',
    offset_jitter=0.3,
    zoom_factor=1.5,
    title='Functional Connectivity',
    show_structural_diff=False
):
    """
    Plot subreddits in 3D brain coordinates with dropdown to select functional clusters.
    
    Parameters:
    - final_df: DataFrame with subreddit coordinates
    - verts_mni: Brain mesh vertices
    - faces: Brain mesh faces
    - clusters_base_path: Path to cluster correlation results
    - structural_connectivity_matrix: Optional matrix to highlight differences
    - line_color: Color for connection lines
    - offset_jitter: Jitter for point positions
    - zoom_factor: Camera zoom
    - title: Plot title
    - show_structural_diff: If True, only show FC connections NOT in SC
    
    Returns:
    - fig: Plotly Figure object
    """
    from pathlib import Path
    
    # Load cluster files
    cluster_files = _load_cluster_files(clusters_base_path)
    
    # Brain mesh
    brain_mesh = go.Mesh3d(
        x=verts_mni[:, 0],
        y=verts_mni[:, 1],
        z=verts_mni[:, 2],
        i=faces[:, 0],
        j=faces[:, 1],
        k=faces[:, 2],
        color='red',
        opacity=0.15,
        name='Brain',
        hoverinfo='skip'
    )
    
    fig = go.Figure(data=[brain_mesh])
    
    # Build scatter traces and positions
    point_positions, scatter_traces = _build_scatter_and_positions(final_df, offset_jitter)
    for trace in scatter_traces:
        fig.add_trace(trace)
    
    # Build connection traces
    connection_traces_dict = _build_connection_traces(
        cluster_files,
        point_positions,
        line_color=line_color,
        structural_connectivity_matrix=structural_connectivity_matrix if show_structural_diff else None
    )
    
    for traces in connection_traces_dict.values():
        for trace in traces:
            fig.add_trace(trace)
    
    # Build buttons
    buttons = _build_cluster_buttons(connection_traces_dict, len(scatter_traces))
    
    # Layout
    initial_eye = dict(x=0.5, y=0.5, z=0.5)
    scaled_eye = {k: v * zoom_factor for k, v in initial_eye.items()}
    
    subtitle = ""
    if show_structural_diff:
        subtitle = "<br><sub>Green: FC connections NOT in Structural Connectivity</sub>"
    
    fig.update_layout(
        updatemenus=[
            dict(
                type="buttons",
                x=0.0,
                y=1.0,
                xanchor="left",
                yanchor="top",
                showactive=False,
                active=0,
                bgcolor='darkgray',
                bordercolor='white',
                borderwidth=2,
                font=dict(color='white', size=11, family='Arial'),
                buttons=buttons
            ),
            dict(
                type="buttons",
                x=1.0,
                y=1.0,
                xanchor="right",
                yanchor="top",
                showactive=False,
                bgcolor='darkgray',
                bordercolor='white',
                borderwidth=2,
                font=dict(color='white', size=11, family='Arial'),
                buttons=[
                    dict(
                        label="Hide Brain",
                        method="update",
                        args=[{"visible": [False] + [True] * (len(fig.data) - 1)}]
                    ),
                    dict(
                        label="Show Brain",
                        method="update",
                        args=[{"visible": [True] + [True] * (len(fig.data) - 1)}]
                    )
                ]
            )
        ],
        scene=dict(
            aspectmode='data',
            xaxis=dict(visible=False, showgrid=False, showbackground=False),
            yaxis=dict(visible=False, showgrid=False, showbackground=False),
            zaxis=dict(visible=False, showgrid=False, showbackground=False),
            camera=dict(eye=scaled_eye, projection=dict(type='perspective'))
        ),
        paper_bgcolor='black',
        plot_bgcolor='black',
        font=dict(color='white', family='Arial'),
        hovermode='closest',
        margin=dict(l=0, r=0, t=80, b=0),
        title={
            'text': f'{title}{subtitle}',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'color': 'white', 'size': 18, 'family': 'Arial'}
        },
        showlegend=True,
        legend=dict(
            x=1.0,
            y=0.5,
            xanchor="right",
            yanchor="middle",
            bgcolor='rgba(0,0,0,0.5)',
            bordercolor='white',
            borderwidth=1,
            font=dict(color='white', size=11)
        )
    )
    
    return fig

# ...existing code...

def plot_subreddits_with_clusters(
    final_df,
    verts_mni,
    faces,
    clusters_base_path,
    structural_connectivity_matrix=None,
    offset_jitter=0.3,
    zoom_factor=1.5,
    show_structural_diff=True
):
    """
    Plot subreddits in 3D brain coordinates with dropdown to select functional clusters.
    
    Parameters:
    - final_df: DataFrame with subreddit coordinates (label, concept, x, y, z)
    - verts_mni: Brain mesh vertices in MNI space
    - faces: Brain mesh faces
    - clusters_base_path: Path to cluster correlation results directory
    - structural_connectivity_matrix: Optional matrix to highlight FC-SC differences
    - offset_jitter: Jitter applied to point positions
    - zoom_factor: Camera zoom factor
    - show_structural_diff: If True, shows only FC connections NOT in SC (green)
                           If False, shows all FC connections (cyan)
    
    Returns:
    - fig: Plotly Figure object
    """
    from pathlib import Path
    
    clusters_base_path = Path(clusters_base_path)
    
    # Cluster mapping for display labels
    cluster_mapping = {
        "Affective_and_Emotional_Cluster": "Emotional",
        "Cognitive_Control_and_Reasoning_Cluster": "Cognitive",
        "Social_and_Self-Reference_Cluster": "Social",
        "Somatic_and_Perceptual_Cluster": "Perceptual",
        "Spatial_and_Motion_Orientation_Cluster": "Spatial",
        "Temporal_Perspective_and_Verbal_Aspect_Cluster": "Temporal"
    }
    
    # Load cluster files
    cluster_files = _load_cluster_files(clusters_base_path)
    
    # Brain mesh
    brain_mesh = go.Mesh3d(
        x=verts_mni[:, 0],
        y=verts_mni[:, 1],
        z=verts_mni[:, 2],
        i=faces[:, 0],
        j=faces[:, 1],
        k=faces[:, 2],
        color='red',
        opacity=0.15,
        name='Brain',
        hoverinfo='skip'
    )
    
    fig = go.Figure(data=[brain_mesh])
    
    # Color map for concepts
    concept_list = final_df['concept'].unique()
    concept_color = _build_concept_color_palette(concept_list)
    
    scatter_traces = []
    point_positions = {}
    
    # Add subreddit points
    for concept in concept_list:
        sub = final_df[final_df['concept'] == concept]
        x = sub['x'].values + np.random.normal(scale=offset_jitter, size=len(sub))
        y = sub['y'].values + np.random.normal(scale=offset_jitter, size=len(sub))
        z = sub['z'].values + np.random.normal(scale=offset_jitter, size=len(sub))
        
        labels = sub['label'].tolist()
        
        for label, xi, yi, zi in zip(labels, x, y, z):
            point_positions[label] = (xi, yi, zi)
        
        scatter = go.Scatter3d(
            x=x,
            y=y,
            z=z,
            mode='markers',
            marker=dict(size=5, color=concept_color[concept], opacity=0.9),
            name=concept,
            hovertemplate="%{text}<extra></extra>",
            text=[f"{label} ({concept})" for label in labels]
        )
        
        scatter_traces.append(scatter)
        fig.add_trace(scatter)
    
    # Add connection traces for each cluster
    connection_traces_dict = {}
    
    for cluster_name, con_df in cluster_files.items():
        traces_for_cluster = []
        
        for _, row in con_df.iterrows():
            s1 = row['SOURCE_SUBREDDIT']
            s2 = row['TARGET_SUBREDDIT']
            corr = row['correlation']
            width = max(1, min(5, abs(corr) * 10))
            
            try:
                p1 = point_positions[s1]
                p2 = point_positions[s2]
                
                # Check if this connection exists in structural connectivity
                is_structural = False
                if structural_connectivity_matrix is not None:
                    try:
                        if (s1 in structural_connectivity_matrix.index and 
                            s2 in structural_connectivity_matrix.columns):
                            if structural_connectivity_matrix.loc[s1, s2] > 0:
                                is_structural = True
                    except:
                        pass
                
                # Determine if we should add this trace
                should_add = True
                if show_structural_diff and is_structural:
                    should_add = False  # Skip structural connections
                
                # Determine color
                line_color = '#00FF00' if show_structural_diff else '#00FFFB'
                
                if should_add:
                    trace = go.Scatter3d(
                        x=[p1[0], p2[0]],
                        y=[p1[1], p2[1]],
                        z=[p1[2], p2[2]],
                        mode='lines',
                        line=dict(color=line_color, width=width),
                        showlegend=False,
                        hoverinfo='skip',
                        visible=False
                    )
                    traces_for_cluster.append(trace)
            except KeyError:
                pass
        
        connection_traces_dict[cluster_name] = traces_for_cluster
        for trace in traces_for_cluster:
            fig.add_trace(trace)
    
    # Build dropdown buttons
    buttons = []
    num_scatter = len(scatter_traces) + 1  # +1 for brain_mesh
    start_idx = num_scatter
    
    for cluster_name in sorted(cluster_files.keys()):
        num_traces = len(connection_traces_dict[cluster_name])
        visible = [True] * num_scatter + [False] * sum(len(t) for t in connection_traces_dict.values())
        
        for i in range(start_idx, start_idx + num_traces):
            visible[i] = True
        
        short_label = cluster_mapping.get(cluster_name, cluster_name)
        
        buttons.append(
            dict(
                label=short_label,
                method="update",
                args=[{"visible": visible}]
            )
        )
        
        start_idx += num_traces
    
    # Layout
    initial_eye = dict(x=0.5, y=0.5, z=0.5)
    scaled_eye = {k: v * zoom_factor for k, v in initial_eye.items()}
    
    # Title and subtitle
    if show_structural_diff:
        title_text = 'Functional - Structural Connectivity Difference<br><sub>Green: FC connections NOT in Structural Connectivity</sub>'
    else:
        title_text = 'Functional Connectivity'
    
    fig.update_layout(
        updatemenus=[
            dict(
                type="buttons",
                x=0.01,
                y=0.99,
                xanchor="left",
                yanchor="top",
                showactive=False,
                active=0,
                bgcolor='darkgray',
                bordercolor='white',
                borderwidth=2,
                font=dict(color='white', size=11, family='Arial'),
                buttons=buttons
            ),
            dict(
                type="buttons",
                x=0.99,
                y=0.99,
                xanchor="right",
                yanchor="top",
                showactive=False,
                bgcolor='darkgray',
                bordercolor='white',
                borderwidth=2,
                font=dict(color='white', size=11, family='Arial'),
                buttons=[
                    dict(
                        label="Hide Brain",
                        method="update",
                        args=[{"visible": [False] + [True] * (len(fig.data) - 1)}]
                    ),
                    dict(
                        label="Show Brain",
                        method="update",
                        args=[{"visible": [True] + [True] * (len(fig.data) - 1)}]
                    )
                ]
            )
        ],
        scene=dict(
            aspectmode='data',
            xaxis=dict(visible=False, showgrid=False, showbackground=False),
            yaxis=dict(visible=False, showgrid=False, showbackground=False),
            zaxis=dict(visible=False, showgrid=False, showbackground=False),
            camera=dict(eye=scaled_eye, projection=dict(type='perspective'))
        ),
        paper_bgcolor='black',
        plot_bgcolor='black',
        font=dict(color='white', family='Arial'),
        hovermode='closest',
        margin=dict(l=0, r=0, t=80, b=0),
        title={
            'text': title_text,
            'x': 0.5,
            'xanchor': 'center',
            'font': {'color': 'white', 'size': 18, 'family': 'Arial'}
        },
        showlegend=True,
        legend=dict(
            x=1.0,
            y=0.5,
            xanchor="right",
            yanchor="middle",
            bgcolor='rgba(0,0,0,0.5)',
            bordercolor='white',
            borderwidth=1,
            font=dict(color='white', size=11)
        )
    )
    
    return fig



    