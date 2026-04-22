# scripts/generate_data.py

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

# Set seed untuk reproduksibilitas
np.random.seed(42)
random.seed(42)

def generate_social_media_data():
    """
    Generate complete social media calendar dataset
    """
    
    # Konfigurasi tanggal (Q1 2026)
    start_date = datetime(2026, 1, 1)
    end_date = datetime(2026, 3, 31)
    date_range = pd.date_range(start=start_date, end=end_date, freq='D')
    
    # Jumlah posts (3-5 posts per hari)
    n_posts = len(date_range) * random.randint(3, 5)
    
    # Generate dates
    dates = []
    for _ in range(n_posts):
        random_days = random.randint(0, (end_date - start_date).days)
        dates.append(start_date + timedelta(days=random_days))
    dates.sort()
    
    # Platform dengan distribusi realistis
    platforms = ['Instagram', 'TikTok', 'LinkedIn', 'Twitter/X']
    platform_weights = [0.45, 0.30, 0.15, 0.10]
    
    # Content types per platform
    content_by_platform = {
        'Instagram': ['Reels', 'Carousel', 'Story', 'Single Image'],
        'TikTok': ['Video', 'Story', 'Duet'],
        'LinkedIn': ['Text Post', 'Carousel', 'Article', 'Single Image'],
        'Twitter/X': ['Text Post', 'Poll', 'Image', 'Video']
    }
    
    # Campaign types
    campaigns = ['Promo', 'Awareness', 'Engagement', 'Conversion', 
                 'Product Launch', 'Event', 'Thought Leadership']
    campaign_weights = [0.20, 0.25, 0.30, 0.15, 0.05, 0.03, 0.02]
    
    # Generate post copy templates
    post_templates = {
        'Promo': "🚀 Special offer! Get {}% off using code: {}. Limited time only! #sale",
        'Awareness': "Did you know? {} 🌍 Learn more about {} #education #awareness",
        'Engagement': "What's your opinion on {}? Vote below! 👇 #poll #community",
        'Conversion': "Last chance to join {}! Sign up now: {} #conversion #offer",
        'Product Launch': "🎉 Introducing {} - the future of {}! Get yours today! #launch",
        'Event': "Join us for {} on {}! Register here: {} #event #webinar",
        'Thought Leadership': "Here's why {} matters in 2026. What are your thoughts? #leadership"
    }
    
    # Waktu posting optimal (jam)
    optimal_times = ['08:00', '09:00', '12:00', '13:00', '17:00', '18:00', '19:00', '20:00']
    time_weights = [0.10, 0.15, 0.15, 0.10, 0.20, 0.15, 0.10, 0.05]
    
    # Generate data
    data = []
    
    for i, post_date in enumerate(dates):
        platform = np.random.choice(platforms, p=platform_weights)
        content_type = np.random.choice(content_by_platform[platform])
        campaign = np.random.choice(campaigns, p=campaign_weights)
        
        # Generate post copy
        template = post_templates.get(campaign, post_templates['Engagement'])
        if campaign == 'Promo':
            post_copy = template.format(random.randint(10, 50), 
                                       ''.join(random.choices('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', k=6)))
        elif campaign == 'Awareness':
            topics = ['climate change', 'digital transformation', 'mental health', 'sustainable living']
            post_copy = template.format(random.choice(topics), random.choice(topics))
        elif campaign == 'Engagement':
            topics = ['AI', 'remote work', 'social media trends', 'productivity']
            post_copy = template.format(random.choice(topics))
        elif campaign == 'Conversion':
            products = ['Premium Plan', 'Masterclass', 'Workshop', 'Consultation']
            post_copy = template.format(random.choice(products), 'linkin.bio/offer')
        elif campaign == 'Product Launch':
            products = ['SmartHome Pro', 'EcoBottle 2.0', 'AI Assistant', 'Fitness Tracker X']
            industry = ['home automation', 'sustainability', 'personal AI', 'health tech']
            post_copy = template.format(random.choice(products), random.choice(industry))
        elif campaign == 'Event':
            events = ['Digital Summit 2026', 'Webinar Series', 'Networking Night', 'Tech Conference']
            dates_event = ['Jan 25', 'Feb 10', 'Mar 5', 'Mar 20']
            post_copy = template.format(random.choice(events), random.choice(dates_event), 'eventbrite.com/register')
        else:
            topics = ['innovation', 'customer centricity', 'data-driven decisions', 'agile methodology']
            post_copy = template.format(random.choice(topics))
        
        # Generate metrics based on platform dan content type
        platform_multiplier = {
            'Instagram': {'reach': 5000, 'engagement': 0.045},
            'TikTok': {'reach': 8000, 'engagement': 0.058},
            'LinkedIn': {'reach': 2000, 'engagement': 0.038},
            'Twitter/X': {'reach': 1500, 'engagement': 0.025}
        }
        
        content_multiplier = {
            'Reels': 1.8, 'Video': 1.7, 'Carousel': 1.4, 'Story': 0.9,
            'Single Image': 1.0, 'Text Post': 0.7, 'Article': 1.2,
            'Poll': 1.1, 'Duet': 1.5
        }
        
        base_reach = platform_multiplier[platform]['reach']
        base_er = platform_multiplier[platform]['engagement']
        multiplier = content_multiplier.get(content_type, 1.0)
        
        # Add randomness
        reach = int(base_reach * multiplier * random.uniform(0.6, 1.8))
        impressions = int(reach * random.uniform(1.2, 2.8))
        
        # Engagement metrics
        likes = int(reach * base_er * random.uniform(0.4, 1.8))
        comments = int(likes * random.uniform(0.03, 0.12))
        shares = int(likes * random.uniform(0.08, 0.25))
        
        # CTR dan conversions
        ctr = random.uniform(0.5, 4.5) if platform != 'TikTok' else random.uniform(0.3, 2.5)
        conversions = int(impressions * (ctr / 100) * random.uniform(0.01, 0.08))
        
        # Engagement rate
        total_engagement = likes + comments + shares
        engagement_rate = (total_engagement / reach) * 100 if reach > 0 else 0
        
        # Status
        status_options = ['Published', 'Scheduled', 'Draft', 'Archived']
        status_weights = [0.70, 0.15, 0.10, 0.05]
        status = np.random.choice(status_options, p=status_weights)
        posted = 'Yes' if status == 'Published' else 'No'
        
        # Visual status
        visual_status = 'Done' if posted == 'Yes' else np.random.choice(['In Progress', 'Pending'], p=[0.4, 0.6])
        
        # Scheduled time
        scheduled_time = np.random.choice(optimal_times, p=time_weights)
        
        # Hashtags
        hashtags = random.randint(0, 20) if platform in ['Instagram', 'TikTok'] else random.randint(0, 5)
        
        # Notes
        notes_options = ['', 'Need approval', 'High priority', 'A/B test', 'Boosted post', 'Collaboration']
        notes = np.random.choice(notes_options, p=[0.7, 0.1, 0.05, 0.05, 0.05, 0.05])
        
        # Tambahkan post_id untuk referensi
        post_id = f"POST_{i+1:04d}"
        
        data.append({
            'Post_ID': post_id,
            'Date': post_date.strftime('%Y-%m-%d'),
            'Platform': platform,
            'Content_Type': content_type,
            'Campaign': campaign,
            'Post_Copy': post_copy[:200],
            'Hashtags': hashtags,
            'Visual_Status': visual_status,
            'Scheduled_Time': scheduled_time,
            'Posted': posted,
            'Engagement_Rate': round(engagement_rate, 2),
            'Likes': likes,
            'Comments': comments,
            'Shares': shares,
            'Reach': reach,
            'Impressions': impressions,
            'CTR_Click_Through_Rate': round(ctr, 2),
            'Conversions': conversions,
            'Status': status,
            'Notes': notes
        })
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Save to CSV
    os.makedirs('../data', exist_ok=True)
    df.to_csv('../data/social_media_calendar.csv', index=False)
    
    print(f"✅ Data generated successfully!")
    print(f"📊 Total posts: {len(df)}")
    print(f"📅 Date range: {df['Date'].min()} to {df['Date'].max()}")
    print(f"💾 Saved to: data/social_media_calendar.csv")
    
    return df

if __name__ == "__main__":
    df = generate_social_media_data()
    print("\n📋 Sample data (first 5 rows):")
    print(df.head())
    print("\n📊 Data info:")
    print(df.info())
    print("\n📊 Column names:")
    print(df.columns.tolist())