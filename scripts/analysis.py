# scripts/analysis.py - FINAL FIXED VERSION

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import warnings
warnings.filterwarnings('ignore')

# Set style untuk visualisasi profesional
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def load_data():
    """Load data dari CSV"""
    df = pd.read_csv('data/social_media_calendar.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    print(f"✅ Data loaded: {len(df)} rows")
    print(f"📅 Date range: {df['Date'].min().date()} to {df['Date'].max().date()}")
    print(f"📊 Columns: {df.columns.tolist()}")
    return df

def create_professional_visualizations(df):
    """Buat berbagai visualisasi untuk client"""
    
    # Create output directory
    os.makedirs('images', exist_ok=True)
    
    # 1. Engagement Rate by Platform (Bar Chart)
    fig, ax = plt.subplots(figsize=(12, 6))
    platform_er = df.groupby('Platform')['Engagement_Rate'].mean().sort_values()
    colors = plt.cm.viridis(np.linspace(0, 1, len(platform_er)))
    bars = ax.barh(platform_er.index, platform_er.values, color=colors)
    ax.set_xlabel('Engagement Rate (%)', fontsize=12, fontweight='bold')
    ax.set_title('Average Engagement Rate by Platform', fontsize=14, fontweight='bold', pad=20)
    
    for bar, value in zip(bars, platform_er.values):
        ax.text(value + 0.1, bar.get_y() + bar.get_height()/2, 
                f'{value:.2f}%', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('images/engagement_by_platform.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Saved: images/engagement_by_platform.png")
    
    # 2. Performance Heatmap (Platform vs Content Type)
    pivot_table = df.pivot_table(
        values='Engagement_Rate', 
        index='Platform', 
        columns='Content_Type', 
        aggfunc='mean'
    )
    
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(pivot_table, annot=True, fmt='.2f', cmap='RdYlGn', 
                center=3, square=True, linewidths=1, cbar_kws={'label': 'Engagement Rate (%)'})
    ax.set_title('Engagement Rate Heatmap: Platform vs Content Type', 
                 fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('images/performance_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Saved: images/performance_heatmap.png")
    
    # 3. Time Series - Daily Performance
    # Check if 'Conversion' column exists, if not create dummy
    if 'Conversion' not in df.columns:
        df['Conversion'] = 0
    
    daily_perf = df.groupby('Date').agg({
        'Engagement_Rate': 'mean',
        'Reach': 'sum',
        'Conversion': 'sum'
    }).reset_index()
    
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    fig.add_trace(
        go.Scatter(x=daily_perf['Date'], y=daily_perf['Engagement_Rate'],
                   mode='lines', name='Engagement Rate (%)',
                   line=dict(color='#FF6B6B', width=2)),
        secondary_y=False
    )
    
    fig.add_trace(
        go.Bar(x=daily_perf['Date'], y=daily_perf['Reach'],
               name='Total Reach', marker_color='#4ECDC4', opacity=0.6),
        secondary_y=True
    )
    
    fig.update_layout(title='Daily Performance Trend (Q1 2026)',
                      xaxis_title='Date',
                      height=500,
                      hovermode='x unified')
    fig.update_yaxes(title_text="Engagement Rate (%)", secondary_y=False)
    fig.update_yaxes(title_text="Total Reach", secondary_y=True)
    
    fig.write_html('images/daily_performance.html')
    print("✅ Saved: images/daily_performance.html")
    
    # 4. Campaign Funnel
    campaign_funnel = df.groupby('Campaign').agg({
        'Reach': 'sum',
        'Engagement_Rate': 'mean',
        'Conversion': 'sum'
    }).reset_index()
    
    campaign_funnel = campaign_funnel.sort_values('Conversion', ascending=False).head(5)
    
    if len(campaign_funnel) > 0:
        fig = go.Figure()
        fig.add_trace(go.Funnel(
            name='Campaign Performance',
            y=campaign_funnel['Campaign'],
            x=campaign_funnel['Conversion'],
            textposition="inside",
            textinfo="value+percent initial",
            marker={"color": ["#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7"]}
        ))
        fig.update_layout(title='Top 5 Campaigns by Conversions',
                          funnelmode='stack',
                          height=500)
        fig.write_html('images/campaign_funnel.html')
        print("✅ Saved: images/campaign_funnel.html")
    
    # 5. Best Posting Time Analysis
    time_perf = df.groupby('Scheduled_Time')['Engagement_Rate'].mean().sort_values(ascending=False).head(8)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    time_perf.plot(kind='bar', ax=ax, color='#95E77E')
    ax.set_xlabel('Posting Time', fontsize=12, fontweight='bold')
    ax.set_ylabel('Avg Engagement Rate (%)', fontsize=12, fontweight='bold')
    ax.set_title('Best Posting Times for Maximum Engagement', fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=45)
    
    for i, (time, value) in enumerate(time_perf.items()):
        ax.text(i, value + 0.1, f'{value:.2f}%', ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('images/best_posting_times.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Saved: images/best_posting_times.png")
    
    print("\n🎉 All visualizations created successfully!")

def generate_insights(df):
    """Generate actionable insights dari data"""
    
    df['day_of_week'] = df['Date'].dt.day_name()
    
    if 'Conversion' not in df.columns:
        df['Conversion'] = 0
    
    insights = {
        'best_platform': df.groupby('Platform')['Engagement_Rate'].mean().idxmax(),
        'best_platform_er': round(df.groupby('Platform')['Engagement_Rate'].mean().max(), 2),
        'best_content': df.groupby('Content_Type')['Engagement_Rate'].mean().idxmax(),
        'best_content_er': round(df.groupby('Content_Type')['Engagement_Rate'].mean().max(), 2),
        'best_time': df.groupby('Scheduled_Time')['Engagement_Rate'].mean().idxmax(),
        'best_campaign': df.groupby('Campaign')['Conversion'].sum().idxmax() if 'Conversion' in df.columns else 'N/A',
        'total_reach': df['Reach'].sum(),
        'total_conversions': df['Conversion'].sum() if 'Conversion' in df.columns else 0,
        'avg_engagement': round(df['Engagement_Rate'].mean(), 2),
        'top_performing_day': df.groupby('day_of_week')['Engagement_Rate'].mean().idxmax()
    }
    
    return insights

def create_excel_report(df, insights):
    """Export ke Excel dengan multiple sheets dan formatting"""
    
    from openpyxl import load_workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    
    os.makedirs('reports', exist_ok=True)
    output_path = 'reports/Social_Media_Q1_2026_Report.xlsx'
    
    if 'Conversion' not in df.columns:
        df['Conversion'] = 0
    
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        # Sheet 1: Executive Summary
        summary_data = {
            'Metric': ['Total Posts', 'Total Reach', 'Total Conversions', 
                      'Average Engagement Rate', 'Best Platform', 'Best Content Type',
                      'Best Posting Time', 'Best Campaign', 'Top Performing Day'],
            'Value': [
                len(df),
                f"{insights['total_reach']:,}",
                f"{insights['total_conversions']:,}",
                f"{insights['avg_engagement']}%",
                insights['best_platform'],
                insights['best_content'],
                insights['best_time'],
                insights['best_campaign'],
                insights['top_performing_day']
            ]
        }
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_excel(writer, sheet_name='Executive Summary', index=False)
        
        # Sheet 2: Raw Data
        df_export = df.drop(columns=['day_of_week'], errors='ignore')
        df_export.to_excel(writer, sheet_name='Full Calendar Data', index=False)
        
        # Sheet 3: Platform Analysis
        platform_analysis = df.groupby('Platform').agg({
            'Engagement_Rate': 'mean',
            'Reach': 'sum',
            'Likes': 'sum',
            'Comments': 'sum',
            'Shares': 'sum',
            'Conversion': 'sum'
        }).round(2)
        platform_analysis.to_excel(writer, sheet_name='Platform Analysis')
        
        # Sheet 4: Content Type Analysis
        content_analysis = df.groupby('Content_Type').agg({
            'Engagement_Rate': 'mean',
            'Reach': 'sum',
            'Conversion': 'sum'
        }).round(2).sort_values('Engagement_Rate', ascending=False)
        content_analysis.to_excel(writer, sheet_name='Content Analysis')
        
        # Sheet 5: Campaign Performance
        campaign_perf = df.groupby('Campaign').agg({
            'Reach': 'sum',
            'Engagement_Rate': 'mean',
            'Conversion': 'sum',
            'Post_ID': 'count'
        }).round(2)
        campaign_perf.columns = ['Total Reach', 'Avg Engagement Rate', 'Conversions', 'Post Count']
        campaign_perf.to_excel(writer, sheet_name='Campaign Performance')
        
        # Sheet 6: Daily Performance
        daily_summary = df.groupby(df['Date'].dt.date).agg({
            'Engagement_Rate': 'mean',
            'Reach': 'sum',
            'Conversion': 'sum'
        }).round(2)
        daily_summary.to_excel(writer, sheet_name='Daily Performance')
        
        # Sheet 7: Hourly Analysis
        hourly_perf = df.groupby('Scheduled_Time').agg({
            'Engagement_Rate': 'mean',
            'Conversion': 'sum'
        }).round(2).sort_values('Engagement_Rate', ascending=False)
        hourly_perf.to_excel(writer, sheet_name='Hourly Performance')
    
    # Apply formatting
    wb = load_workbook(output_path)
    
    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    
    for sheetname in wb.sheetnames:
        ws = wb[sheetname]
        if ws.max_row > 0:
            for cell in ws[1]:
                cell.font = header_font
                cell.fill = header_fill
                cell.alignment = Alignment(horizontal='center')
            
            for column in ws.columns:
                max_length = 0
                column_letter = column[0].column_letter
                for cell in column:
                    try:
                        if len(str(cell.value)) > max_length:
                            max_length = len(str(cell.value))
                    except:
                        pass
                adjusted_width = min(max_length + 2, 50)
                ws.column_dimensions[column_letter].width = adjusted_width
    
    wb.save(output_path)
    print(f"✅ Excel report saved: {output_path}")

def print_insights_summary(insights, df):
    """Print insights summary ke console"""
    print("\n" + "="*60)
    print("📈 KEY INSIGHTS SUMMARY")
    print("="*60)
    print(f"📊 Total Posts: {len(df)}")
    print(f"👁️ Total Reach: {insights['total_reach']:,}")
    print(f"🔄 Total Conversions: {insights['total_conversions']:,}")
    print(f"💖 Average Engagement Rate: {insights['avg_engagement']}%")
    print(f"\n🏆 BEST PERFORMING:")
    print(f"   • Platform: {insights['best_platform']} ({insights['best_platform_er']}% ER)")
    print(f"   • Content Type: {insights['best_content']} ({insights['best_content_er']}% ER)")
    print(f"   • Posting Time: {insights['best_time']}")
    print(f"   • Campaign: {insights['best_campaign']}")
    print(f"   • Day: {insights['top_performing_day']}")
    print("="*60)

if __name__ == "__main__":
    print("🚀 Starting Social Media Analytics Pipeline...")
    print("-" * 50)
    
    # Load data
    df = load_data()
    
    # Create visualizations
    create_professional_visualizations(df)
    
    # Generate insights
    insights = generate_insights(df)
    
    # Print insights
    print_insights_summary(insights, df)
    
    # Create Excel report
    create_excel_report(df, insights)
    
    print("\n" + "="*50)
    print("✅ ANALYSIS COMPLETE!")
    print("📁 Check these folders for outputs:")
    print("   • images/ - PNG and HTML visualizations")
    print("   • reports/ - Professional Excel report")
    print("="*50)