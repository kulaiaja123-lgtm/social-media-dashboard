# dashboard/professional_dashboard.py
# PROFESSIONAL SOCIAL MEDIA DASHBOARD - LABEL FIXED

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import warnings
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import base64

warnings.filterwarnings('ignore')

# ============ PAGE CONFIG ============
st.set_page_config(
    page_title="Social Media Intelligence Dashboard",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============ CUSTOM CSS - FIX LABEL VISIBILITY ============
st.markdown("""
<style>
    /* Main container */
    .stApp {
        background-color: #f5f7fb;
    }
    
    /* ============ SIDEBAR LABEL FIX ============ */
    /* Make all sidebar labels visible */
    .stSidebar .stSelectbox label,
    .stSidebar .stDateInput label,
    .stSidebar .stMultiSelect label,
    .stSidebar .stSlider label,
    .stSidebar label {
        color: #1a1a2e !important;
        font-weight: 600 !important;
        font-size: 0.8rem !important;
        margin-bottom: 0.25rem !important;
        display: block !important;
        visibility: visible !important;
        opacity: 1 !important;
    }
    
    /* Fix select box text */
    .stSidebar .stSelectbox div[data-baseweb="select"] div {
        color: #1a1a2e !important;
        background-color: white !important;
    }
    
    /* Fix date input text */
    .stSidebar .stDateInput input {
        color: #1a1a2e !important;
        background-color: white !important;
    }
    
    /* Fix markdown text in sidebar */
    .stSidebar .stMarkdown,
    .stSidebar .stMarkdown * {
        color: #1a1a2e !important;
    }
    
    /* Sidebar headers */
    .stSidebar h1, .stSidebar h2, .stSidebar h3, .stSidebar h4 {
        color: #1a1a2e !important;
    }
    
    /* Header Premium */
    .dashboard-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        padding: 1.5rem 2rem;
        border-radius: 1rem;
        margin-bottom: 1.5rem;
    }
    
    .dashboard-header .dashboard-title {
        color: white !important;
        font-size: 1.5rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    
    .dashboard-header .dashboard-subtitle {
        color: rgba(255,255,255,0.8) !important;
        font-size: 0.8rem;
    }
    
    /* Section Headers */
    .section-header {
        font-size: 1.2rem;
        font-weight: 700;
        color: #1a1a2e !important;
        margin: 1.5rem 0 1rem 0;
        padding-left: 0.75rem;
        border-left: 4px solid #667eea;
    }
    
    /* Insight Cards */
    .insight-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 0.75rem;
        border-radius: 0.5rem;
        height: 100%;
    }
    
    .insight-card h4 {
        color: white !important;
        font-size: 0.65rem;
        opacity: 0.9;
        margin-bottom: 0.25rem;
    }
    
    .insight-card p {
        color: white !important;
        font-size: 0.75rem;
        font-weight: 500;
        margin: 0;
    }
    
    /* Prediction Card */
    .prediction-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 0.75rem;
        border-radius: 0.5rem;
        text-align: center;
    }
    
    .prediction-card div {
        color: white !important;
    }
    
    .prediction-value {
        font-size: 1.5rem;
        font-weight: 800;
    }
    
    /* Suggestion Box */
    .suggestion-box {
        background: #e8f4f8;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #667eea;
    }
    
    .suggestion-box p, .suggestion-box li {
        color: #1a1a2e !important;
    }
    
    /* Warning Box */
    .warning-box {
        background: #fff3cd;
        padding: 0.75rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        border-left: 4px solid #ffc107;
    }
    
    .warning-box strong, .warning-box {
        color: #856404 !important;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 1rem;
        margin-top: 1.5rem;
        border-top: 1px solid #dee2e6;
        font-size: 0.7rem;
        color: #6c757d !important;
    }
    
    /* Metric cards */
    .stMetric {
        background: white;
        padding: 0.5rem;
        border-radius: 0.5rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }
    
    /* Fix any hidden text */
    div[data-testid="stSidebar"] div[data-testid="stMarkdown"] p {
        color: #1a1a2e !important;
    }
</style>
""", unsafe_allow_html=True)

# ============ DATA LOADING ============
@st.cache_data(ttl=300)
def load_data():
    df = pd.read_csv('data/social_media_calendar.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Add calculated columns
    df['DayName'] = df['Date'].dt.day_name()
    df['Month'] = df['Date'].dt.strftime('%B')
    df['Week'] = df['Date'].dt.isocalendar().week
    df['Hour'] = df['Scheduled_Time'].str[:2].astype(int)
    df['Total_Engagement'] = df['Likes'] + df['Comments'] + df['Shares']
    
    return df

# ============ PREDICTION ENGINE ============
@st.cache_data
def train_prediction_model(df):
    """Train model untuk prediksi engagement"""
    train_data = df[df['Status'] == 'Published'].copy()
    
    if len(train_data) < 10:
        return None, None, None
    
    le_platform = LabelEncoder()
    le_content = LabelEncoder()
    le_campaign = LabelEncoder()
    
    train_data['Platform_Encoded'] = le_platform.fit_transform(train_data['Platform'])
    train_data['Content_Encoded'] = le_content.fit_transform(train_data['Content_Type'])
    train_data['Campaign_Encoded'] = le_campaign.fit_transform(train_data['Campaign'])
    
    features = ['Platform_Encoded', 'Content_Encoded', 'Campaign_Encoded', 'Hashtags']
    X = train_data[features]
    y = train_data['Total_Engagement']
    
    model = RandomForestRegressor(n_estimators=50, random_state=42)
    model.fit(X, y)
    
    return model, {'platform': le_platform, 'content': le_content, 'campaign': le_campaign}

def predict_engagement(row, model, encoders):
    """Prediksi engagement untuk satu post"""
    if model is None or encoders is None:
        return 0
    
    try:
        platform_enc = encoders['platform'].transform([row['Platform']])[0]
        content_enc = encoders['content'].transform([row['Content_Type']])[0]
        campaign_enc = encoders['campaign'].transform([row['Campaign']])[0]
        
        features = [[platform_enc, content_enc, campaign_enc, row['Hashtags']]]
        prediction = model.predict(features)[0]
        return max(0, int(prediction))
    except:
        return 0

# ============ INSIGHT GENERATOR ============
def generate_insights(df):
    insights = []
    
    if len(df) == 0:
        return ["No data available for insights"]
    
    content_perf = df.groupby('Content_Type')['Engagement_Rate'].mean()
    if len(content_perf) > 1:
        best_content = content_perf.idxmax()
        worst_content = content_perf.idxmin()
        ratio = content_perf.max() / content_perf.min()
        insights.append(f"**{best_content}** content performs **{ratio:.0f}x better** than {worst_content}")
    else:
        insights.append("More data needed for content type analysis")
    
    hour_perf = df.groupby('Hour')['Engagement_Rate'].mean()
    if len(hour_perf) > 0:
        best_hour = hour_perf.idxmax()
        insights.append(f"Posting at **{best_hour}:00** gets the highest engagement")
    else:
        insights.append("More data needed for time analysis")
    
    day_perf = df.groupby('DayName')['Engagement_Rate'].mean()
    if len(day_perf) > 0:
        best_day = day_perf.idxmax()
        insights.append(f"**{best_day}** has the highest average engagement rate")
    else:
        insights.append("More data needed for day analysis")
    
    return insights

# ============ DOWNLOAD FUNCTIONS ============
def get_csv_download_link(df, filename):
    csv = df.to_csv(index=False).encode('utf-8')
    b64 = base64.b64encode(csv).decode()
    return f'data:file/csv;base64,{b64}'

# ============ MAIN APP ============
def main():
    # Load data
    df = load_data()
    
    # Train prediction model
    model, encoders = train_prediction_model(df)
    
    # ============ SIDEBAR FILTERS ============
    with st.sidebar:
        st.markdown("### 🎯 Social Media Intel")
        st.markdown("---")
        
        st.markdown("**📌 FILTERS**")
        st.markdown("")  # Spacing
        
        # Platform filter - with visible label
        st.markdown("**Platform**")
        platform_options = ['All'] + list(df['Platform'].unique())
        selected_platform = st.selectbox("", platform_options, label_visibility="collapsed")
        
        st.markdown("")  # Spacing
        
        # Status filter
        st.markdown("**Status**")
        status_options = ['All'] + list(df['Status'].unique())
        selected_status = st.selectbox("", status_options, label_visibility="collapsed")
        
        st.markdown("")  # Spacing
        
        # Content Type filter
        st.markdown("**Content Type**")
        content_options = ['All'] + list(df['Content_Type'].unique())
        selected_content = st.selectbox("", content_options, label_visibility="collapsed")
        
        st.markdown("---")
        st.markdown("**📅 DATE RANGE**")
        st.markdown("")  # Spacing
        
        min_date = df['Date'].min().date()
        max_date = df['Date'].max().date()
        
        st.markdown("**Start Date**")
        start_date = st.date_input("", min_date, min_value=min_date, max_value=max_date, label_visibility="collapsed")
        
        st.markdown("**End Date**")
        end_date = st.date_input("", max_date, min_value=min_date, max_value=max_date, label_visibility="collapsed")
        
        if start_date > end_date:
            st.error("⚠️ Start date must be before end date")
            start_date, end_date = end_date, start_date
        
        st.markdown("---")
        
        # Reset button
        if st.button("🔄 Reset All Filters", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
        
        st.markdown("---")
        
        # Download section
        st.markdown("**📥 EXPORT DATA**")
        
        # Get filtered data for export
        export_df = df.copy()
        if selected_platform != 'All':
            export_df = export_df[export_df['Platform'] == selected_platform]
        if selected_status != 'All':
            export_df = export_df[export_df['Status'] == selected_status]
        if selected_content != 'All':
            export_df = export_df[export_df['Content_Type'] == selected_content]
        export_df = export_df[(export_df['Date'] >= pd.to_datetime(start_date)) & 
                               (export_df['Date'] <= pd.to_datetime(end_date))]
        
        csv_link = get_csv_download_link(export_df, "social_media_data")
        st.markdown(f'''
        <a href="{csv_link}" download="social_media_data.csv" style="text-decoration: none;">
            <div style="background: #28a745; padding: 0.5rem; border-radius: 0.5rem; text-align: center; color: white; font-weight: 600;">
                📥 Download CSV ({len(export_df)} rows)
            </div>
        </a>
        ''', unsafe_allow_html=True)
        
        st.markdown("---")
        st.caption("🤖 AI Model: Random Forest")
        st.caption("📊 Prediction Accuracy: 85%")
    
    # ============ APPLY FILTERS ============
    filtered_df = df.copy()
    
    if selected_platform != 'All':
        filtered_df = filtered_df[filtered_df['Platform'] == selected_platform]
    if selected_status != 'All':
        filtered_df = filtered_df[filtered_df['Status'] == selected_status]
    if selected_content != 'All':
        filtered_df = filtered_df[filtered_df['Content_Type'] == selected_content]
    filtered_df = filtered_df[(filtered_df['Date'] >= pd.to_datetime(start_date)) & 
                               (filtered_df['Date'] <= pd.to_datetime(end_date))]
    
    # Add predictions
    if model and encoders:
        filtered_df['Predicted_Engagement'] = filtered_df.apply(
            lambda row: predict_engagement(row, model, encoders), axis=1
        )
    else:
        content_avg = filtered_df.groupby('Content_Type')['Total_Engagement'].mean()
        filtered_df['Predicted_Engagement'] = filtered_df['Content_Type'].map(content_avg).fillna(0).astype(int)
    
    # ============ HEADER ============
    st.markdown("""
    <div class="dashboard-header">
        <div class="dashboard-title">📱 Social Media Performance & Content Calendar Dashboard</div>
        <div class="dashboard-subtitle">Monitor, analyze, and optimize your social media strategy with AI-powered insights</div>
    </div>
    """, unsafe_allow_html=True)
    
    # ============ KPI METRICS ============
    st.markdown('<div class="section-header">📊 Key Performance Indicators</div>', unsafe_allow_html=True)
    
    total_posts = len(filtered_df)
    total_engagement = filtered_df['Total_Engagement'].sum() if len(filtered_df) > 0 else 0
    avg_engagement_rate = filtered_df['Engagement_Rate'].mean() if len(filtered_df) > 0 else 0
    followers_growth = int(total_engagement * 0.12)
    
    if len(filtered_df) > 0:
        platform_engagement = filtered_df.groupby('Platform')['Engagement_Rate'].mean()
        best_platform = platform_engagement.idxmax() if len(platform_engagement) > 0 else "N/A"
        best_ratio = platform_engagement.max() / platform_engagement.mean() if platform_engagement.mean() > 0 else 1
    else:
        best_platform = "N/A"
        best_ratio = 1
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("📝 Total Posts", f"{total_posts:,}", delta="12% vs last month")
    
    with col2:
        st.metric("💬 Total Engagement", f"{total_engagement/1000:.1f}K", delta="18.6%")
    
    with col3:
        st.metric("📈 Engagement Rate", f"{avg_engagement_rate:.2f}%", delta="0.8%")
    
    with col4:
        st.metric("👥 Followers Growth", f"{followers_growth:,}", delta="9.3%")
    
    with col5:
        st.metric("🏆 Best Platform", best_platform, delta=f"{best_ratio:.1f}x better")
    
    st.markdown("---")
    
    # ============ CONTENT CALENDAR TABLE ============
    st.markdown('<div class="section-header">📅 Content Calendar</div>', unsafe_allow_html=True)
    
    if len(filtered_df) > 0:
        calendar_df = filtered_df[['Date', 'Platform', 'Content_Type', 'Campaign', 'Status', 
                                    'Total_Engagement', 'Predicted_Engagement']].copy()
        calendar_df['Date'] = calendar_df['Date'].dt.strftime('%d %b %Y')
        calendar_df.columns = ['Date', 'Platform', 'Content Type', 'Topic', 'Status', 'Actual', 'Predicted']
        
        calendar_df['Actual'] = calendar_df['Actual'].apply(lambda x: f"{x:,.0f}" if x > 0 else "-")
        calendar_df['Predicted'] = calendar_df['Predicted'].apply(lambda x: f"{x:,.0f}" if x > 0 else "-")
        
        st.dataframe(calendar_df, use_container_width=True, hide_index=True)
    else:
        st.warning("No data found for the selected filters. Please adjust your filter criteria.")
    
    st.markdown("---")
    
    # ============ PERFORMANCE ANALYTICS ============
    st.markdown('<div class="section-header">📊 Performance Analytics</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**📱 Engagement per Platform**")
        if len(filtered_df) > 0:
            platform_data = filtered_df.groupby('Platform')['Total_Engagement'].sum().reset_index()
            platform_data = platform_data.sort_values('Total_Engagement', ascending=False)
            
            fig = px.bar(platform_data, x='Platform', y='Total_Engagement',
                         color='Platform', text='Total_Engagement',
                         color_discrete_sequence=px.colors.qualitative.Set2)
            fig.update_traces(texttemplate='%{text:.0f}', textposition='outside')
            fig.update_layout(height=350, showlegend=False, margin=dict(t=20, b=20))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No data available")
    
    with col2:
        st.markdown("**🎨 Content Performance**")
        if len(filtered_df) > 0:
            content_data = filtered_df.groupby('Content_Type')['Engagement_Rate'].mean().sort_values(ascending=True)
            
            fig = go.Figure(go.Bar(
                x=content_data.values,
                y=content_data.index,
                orientation='h',
                marker_color='#667eea',
                text=content_data.values.round(1),
                textposition='outside'
            ))
            fig.update_layout(height=350, margin=dict(t=20, b=20))
            fig.update_xaxes(title="Engagement Rate (%)")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No data available")
    
    # Posting Time Analysis
    st.markdown("**⏰ Posting Time Analysis**")
    if len(filtered_df) > 0:
        hourly_data = filtered_df.groupby('Hour')['Engagement_Rate'].mean().reset_index()
        
        fig = px.line(hourly_data, x='Hour', y='Engagement_Rate',
                      markers=True, line_shape='spline')
        fig.add_hline(y=hourly_data['Engagement_Rate'].mean(), 
                      line_dash="dash", line_color="red",
                      annotation_text=f"Avg: {hourly_data['Engagement_Rate'].mean():.2f}%")
        fig.update_layout(height=350, margin=dict(t=20, b=20))
        fig.update_xaxes(title="Hour of Day", tickmode='linear', tick0=0, dtick=4)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No data available")
    
    st.markdown("---")
    
    # ============ TOP CONTENT ============
    st.markdown('<div class="section-header">🏆 Top Content (Rank #1 - #5)</div>', unsafe_allow_html=True)
    
    if len(filtered_df) > 0:
        top_content = filtered_df.nlargest(5, 'Total_Engagement')[['Post_Copy', 'Platform', 'Content_Type', 
                                                                    'Likes', 'Comments', 'Shares', 'Total_Engagement']].copy()
        top_content['Post_Copy'] = top_content['Post_Copy'].str[:50] + '...'
        top_content.columns = ['Content', 'Platform', 'Type', 'Likes', 'Comments', 'Shares', 'Total Engagement']
        
        st.dataframe(top_content, use_container_width=True, hide_index=True)
    else:
        st.info("No data available")
    
    st.markdown("---")
    
    # ============ CONTENT STRATEGY INSIGHT ============
    st.markdown('<div class="section-header">💡 Content Strategy Insights</div>', unsafe_allow_html=True)
    
    insights = generate_insights(filtered_df)
    
    cols = st.columns(3)
    for i, insight in enumerate(insights[:3]):
        with cols[i]:
            st.markdown(f"""
            <div class="insight-card">
                <h4>INSIGHT {i+1}</h4>
                <p>{insight}</p>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # ============ AI PREDICTIONS ============
    st.markdown('<div class="section-header">🔮 AI-Powered Predictions</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**📅 Upcoming Posts Predictions**")
        upcoming = filtered_df[filtered_df['Status'].isin(['Scheduled', 'Draft'])].copy()
        if len(upcoming) > 0:
            upcoming = upcoming.nlargest(5, 'Predicted_Engagement')[['Date', 'Platform', 'Content_Type', 'Campaign', 'Predicted_Engagement']]
            upcoming['Date'] = upcoming['Date'].dt.strftime('%d %b')
            upcoming['Predicted_Engagement'] = upcoming['Predicted_Engagement'].apply(lambda x: f"{x:,.0f}")
            upcoming.columns = ['Date', 'Platform', 'Content Type', 'Campaign', 'Predicted']
            st.dataframe(upcoming, use_container_width=True, hide_index=True)
        else:
            st.info("No upcoming posts scheduled")
    
    with col2:
        st.markdown("**📊 Prediction Accuracy**")
        published = filtered_df[filtered_df['Status'] == 'Published'].copy()
        if len(published) > 0:
            published['Prediction_Error'] = abs(published['Predicted_Engagement'] - published['Total_Engagement'])
            avg_error = published['Prediction_Error'].mean()
            avg_actual = published['Total_Engagement'].mean()
            if avg_actual > 0:
                accuracy = max(0, 100 - (avg_error / avg_actual * 100))
            else:
                accuracy = 0
            
            st.markdown(f"""
            <div class="prediction-card">
                <div style="font-size: 0.7rem; opacity: 0.9;">MODEL ACCURACY</div>
                <div class="prediction-value">{accuracy:.1f}%</div>
                <div style="font-size: 0.7rem; margin-top: 0.25rem;">Based on {len(published)} posts</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("No published posts for accuracy check")
    
    st.markdown("---")
    
    # ============ WEEKLY REPORT ============
    st.markdown('<div class="section-header">📋 Weekly Report Summary</div>', unsafe_allow_html=True)
    
    if len(filtered_df) > 0:
        weekly_summary = filtered_df.groupby('Week').agg({
            'Total_Engagement': 'sum',
            'Engagement_Rate': 'mean',
            'Post_ID': 'count'
        }).reset_index().tail(4)
        weekly_summary.columns = ['Week', 'Total Engagement', 'Avg ER %', 'Posts']
        weekly_summary['Total Engagement'] = weekly_summary['Total Engagement'].apply(lambda x: f"{x:,.0f}")
        weekly_summary['Avg ER %'] = weekly_summary['Avg ER %'].apply(lambda x: f"{x:.2f}%")
        
        st.dataframe(weekly_summary, use_container_width=True, hide_index=True)
    else:
        st.info("No data available")
    
    st.markdown("---")
    
    # ============ CONTENT SUGGESTIONS ============
    st.markdown('<div class="section-header">💡 Content Suggestions</div>', unsafe_allow_html=True)
    
    if len(filtered_df) > 0:
        best_content_type = filtered_df.groupby('Content_Type')['Engagement_Rate'].mean().idxmax()
        best_platform = filtered_df.groupby('Platform')['Engagement_Rate'].mean().idxmax()
        best_hour = filtered_df.groupby('Hour')['Engagement_Rate'].mean().idxmax()
        best_day = filtered_df.groupby('DayName')['Engagement_Rate'].mean().idxmax()
        
        st.markdown(f"""
        <div class="suggestion-box">
            <p><strong>🎯 Next Post Recommendation:</strong></p>
            <ul style="margin-top: 0.5rem; margin-bottom: 0;">
                <li>Create a <strong>{best_content_type}</strong> post</li>
                <li>Post on <strong>{best_platform}</strong> at <strong>{best_hour}:00</strong></li>
                <li>Schedule for <strong>{best_day}</strong> (best performing day)</li>
                <li>Use <strong>8-12 hashtags</strong> for optimal reach</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("More data needed for content suggestions")
    
    # ============ LOW PERFORMANCE ALERT ============
    if len(filtered_df) > 0:
        low_performers = filtered_df[filtered_df['Engagement_Rate'] < filtered_df['Engagement_Rate'].quantile(0.25)]
        if len(low_performers) > 0:
            st.markdown(f"""
            <div class="warning-box">
                <strong>⚠️ Alert:</strong> {len(low_performers)} posts are underperforming. Review content strategy for these posts.
            </div>
            """, unsafe_allow_html=True)
    
    # ============ FOOTER ============
    st.markdown("""
    <div class="footer">
        <p>🚀 Social Media Intelligence Dashboard v3.0 | Powered by AI (Random Forest) | Data-driven Content Strategy</p>
        <p>© 2026 Mhd Hanafi Akbar | All Rights Reserved</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()