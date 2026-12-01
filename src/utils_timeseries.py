import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from scipy import stats
from statsmodels.tsa.arima.model import ARIMA
from tqdm import tqdm
import warnings
import os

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
    plt.savefig('results/bin_continuity_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()


def create_cluster_timeseries(
    df_merged,
    cluster_features_dict,
    continuous_subreddits_csv,
    bin_size='1ME',
    output_parquet="results/cluster_timeseries.parquet",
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
                                         plot_uncertainty: bool = False):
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
    
    Returns
    -------
    None
        Displays the interactive plot.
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

    fig.write_html('results/interactive_cluster_time_series.html')
    fig.show()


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
    


    