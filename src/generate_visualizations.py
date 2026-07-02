import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure images/ output directory exists
os.makedirs('images', exist_ok=True)

# Set styling
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 16
})

# Color palette: elegant dark theme/modern blue gradient
palette_colors = ["#1f77b4", "#8c564b", "#2ca02c", "#d62728", "#9467bd"]

# ----------------------------------------------------
# Plot 1: Feature Importance
# ----------------------------------------------------
fi_path = 'artifacts/baseline_feature_importance.csv'
if os.path.exists(fi_path):
    print("Generating Feature Importance Plot...")
    fi = pd.read_csv(fi_path)
    
    # Sort and take top 15 features
    top_fi = fi.sort_values(by='lightgbm_importance', ascending=False).head(15)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=top_fi,
        x='lightgbm_importance',
        y='feature',
        hue='feature',
        legend=False,
        palette='viridis'
    )
    plt.title('Top 15 Features by LightGBM Feature Importance (Gain)')
    plt.xlabel('Importance (Gain)')
    plt.ylabel('Feature Name')
    plt.tight_layout()
    plt.savefig('images/feature_importance.png', dpi=300)
    plt.close()
    print("Saved images/feature_importance.png")

# ----------------------------------------------------
# Plot 2: Target Rate by Position
# ----------------------------------------------------
ta_path = 'artifacts/target_analysis.csv'
if os.path.exists(ta_path):
    print("Generating Target Rate by Position Plot...")
    ta = pd.read_csv(ta_path)
    
    # Filter for position group
    pos_df = ta[ta['Group'] == 'position'].copy()
    # Filter out empty or 'Missing' categories if desired
    pos_df = pos_df[pos_df['Category'].isin(['Attack', 'Midfield', 'Defender', 'Goalkeeper'])]
    
    # Sort by positive rate
    pos_df = pos_df.sort_values(by='Positive_Rate', ascending=False)
    
    plt.figure(figsize=(8, 5))
    ax = sns.barplot(
        data=pos_df,
        x='Category',
        y='Positive_Rate',
        hue='Category',
        legend=False,
        palette='coolwarm'
    )
    
    # Add percentage labels on top of bars
    for p in ax.patches:
        height = p.get_height()
        ax.annotate(f'{height:.2%}',
                    (p.get_x() + p.get_width() / 2., height),
                    ha='center', va='bottom',
                    xytext=(0, 5),
                    textcoords='offset points',
                    fontsize=10, weight='bold')
                    
    plt.title('Target Scoring Rate (scored_flag) by Position')
    plt.ylabel('Positive Rate (%)')
    plt.xlabel('Position')
    plt.ylim(0, max(pos_df['Positive_Rate']) * 1.15)
    plt.tight_layout()
    plt.savefig('images/target_rate_by_position.png', dpi=300)
    plt.close()
    print("Saved images/target_rate_by_position.png")

# ----------------------------------------------------
# Plot 3: Missingness Analysis
# ----------------------------------------------------
miss_path = 'artifacts/missingness_report.csv'
if os.path.exists(miss_path):
    print("Generating Missingness Analysis Plot...")
    miss = pd.read_csv(miss_path)
    
    # Filter features that actually have missingness but less than 100%
    miss_filtered = miss[(miss['Missing_Percentage'] > 0.0) & (miss['Missing_Percentage'] < 1.0)].copy()
    
    if not miss_filtered.empty:
        # Sort by missing percentage and take top 10
        top_miss = miss_filtered.sort_values(by='Missing_Percentage', ascending=False).head(10)
        
        plt.figure(figsize=(10, 6))
        # Create double axis plot: bars for missing percentage, line/dots for target rates
        ax1 = sns.barplot(
            data=top_miss,
            x='Missing_Percentage',
            y='Feature',
            hue='Feature',
            legend=False,
            palette='Blues_r'
        )
        ax1.set_xlabel('Missingness Percentage (Bars)')
        ax1.set_ylabel('Features')
        ax1.set_title('Top 10 Features with Missing Values & Target Scoring Rate when Missing')
        
        # Second axis for Target Rate when Missing
        ax2 = ax1.twiny()
        ax2.plot(
            top_miss['Target_Rate_Missing'],
            top_miss['Feature'],
            color='darkorange',
            marker='o',
            linewidth=2,
            label='Scoring Rate (when missing)'
        )
        ax2.axvline(x=0.0854, color='red', linestyle='--', label='Global Baseline (8.54%)')
        ax2.set_xlabel('Target Rate when Missing (Line/Points)')
        ax2.legend(loc='lower right')
        
        plt.tight_layout()
        plt.savefig('images/missingness_analysis.png', dpi=300)
        plt.close()
        print("Saved images/missingness_analysis.png")

print("All plots generated successfully!")
