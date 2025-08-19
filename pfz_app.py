from flask import Flask, render_template, Response, request, jsonify
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
import io
import base64
from datetime import datetime
matplotlib.use("agg")

app = Flask(__name__)

# Coastal regions mapping with approximate coordinate ranges
COASTAL_REGIONS = {
    'Maharashtra': {'lat_range': (15.6, 20.0), 'lon_range': (72.6, 73.0)},
    'Karnataka': {'lat_range': (12.5, 15.0), 'lon_range': (74.0, 74.9)},
    'Kerala': {'lat_range': (8.2, 12.8), 'lon_range': (75.0, 77.6)},
    'Tamil Nadu': {'lat_range': (8.1, 13.5), 'lon_range': (78.0, 80.3)},
    'Andhra Pradesh': {'lat_range': (13.0, 19.9), 'lon_range': (79.8, 84.8)},
    'Odisha': {'lat_range': (17.8, 22.6), 'lon_range': (84.3, 87.5)},
    'West Bengal': {'lat_range': (21.5, 22.6), 'lon_range': (87.5, 89.2)}
}

def classify_fishing_zone(sst, chlorophyll):
    """Classify fishing zone based on SST and Chlorophyll levels"""
    
    # SST Scoring (optimal range: 26-29°C for tropical waters)
    if sst >= 26 and sst <= 29:
        sst_score = 5  # Premium temperature range
    elif sst >= 25 and sst < 26:
        sst_score = 4  # High - slightly cool
    elif sst > 29 and sst <= 30:
        sst_score = 4  # High - slightly warm
    elif sst >= 24 and sst < 25:
        sst_score = 3  # Medium - cool
    elif sst > 30 and sst <= 31:
        sst_score = 3  # Medium - warm
    elif sst >= 23 and sst < 24:
        sst_score = 2  # Low - too cool
    elif sst > 31 and sst <= 32:
        sst_score = 2  # Low - too warm
    else:
        sst_score = 1  # Poor - extreme temperatures

    # Chlorophyll Scoring (higher = better productivity)
    if chlorophyll >= 2.0:
        chl_score = 5  # Premium - high productivity
    elif chlorophyll >= 1.5:
        chl_score = 4  # High - good productivity
    elif chlorophyll >= 1.0:
        chl_score = 3  # Medium - moderate productivity
    elif chlorophyll >= 0.5:
        chl_score = 2  # Low - limited productivity
    else:
        chl_score = 1  # Poor - very low productivity

    # Combined scoring with weights (SST: 40%, Chlorophyll: 60%)
    combined_score = (sst_score * 0.4) + (chl_score * 0.6)

    # Classify based on combined score
    if combined_score >= 4.5:
        return 'Premium'
    elif combined_score >= 3.5:
        return 'High'
    elif combined_score >= 2.5:
        return 'Medium'
    elif combined_score >= 1.5:
        return 'Low'
    else:
        return 'Poor'

def add_jitter_to_coordinates(df, jitter_amount=0.001):
    """Add small random jitter to coordinates to separate overlapping points"""
    df_copy = df.copy()
    
    # Group by coordinates to find duplicates
    coord_groups = df_copy.groupby(['Latitude', 'Longitude'])
    
    for (lat, lon), group in coord_groups:
        if len(group) > 1:  # If there are duplicates at this coordinate
            # Add small random jitter to separate the points
            indices = group.index
            for i, idx in enumerate(indices):
                if i > 0:  # Keep the first point at original location
                    # Add random jitter in a small circle around the original point
                    angle = np.random.uniform(0, 2 * np.pi)
                    radius = jitter_amount * np.random.uniform(0.1, 1.0)
                    df_copy.loc[idx, 'Latitude'] = lat + radius * np.cos(angle)
                    df_copy.loc[idx, 'Longitude'] = lon + radius * np.sin(angle)
    
    return df_copy

def load_pfz_data():
    """Load and process PFZ data"""
    try:
        # Load the combined SST and Chlorophyll data
        df = pd.read_csv("combined_sst_chl_data.csv")
        
        # Apply fishing zone classification
        df['Fishing_Zone'] = df.apply(
            lambda row: classify_fishing_zone(row['SST'], row['Chlorophyll']),
            axis=1
        )
        
        # Add zone colors for visualization
        zone_colors = {
            'Premium': '#006400',  # Dark green
            'High': '#228B22',     # Forest green
            'Medium': '#FFD700',   # Gold
            'Low': '#FF8C00',      # Dark orange
            'Poor': '#DC143C'      # Crimson
        }
        
        df['Color'] = df['Fishing_Zone'].map(zone_colors)
        
        # Add seasonal mapping
        season_mapping = {
            'Jan2024': 'Winter', 'Feb2024': 'Winter', 'Mar2024': 'Winter',
            'Apr2024': 'Winter', 'May2024': 'Summer', 'Jun2024': 'Summer',
            'Jul2024': 'Summer', 'Aug2024': 'Summer', 'Sep2024': 'Rainy',
            'Oct2024': 'Rainy', 'Nov2024': 'Rainy', 'Dec2024': 'Winter'
        }
        df['Season'] = df['Month'].map(season_mapping)
        
        # Add coastal region classification
        df['Coastal_Region'] = df.apply(assign_coastal_region, axis=1)
        
        # Add jitter to separate overlapping points for better visualization
        df = add_jitter_to_coordinates(df)
        
        return df
    except FileNotFoundError:
        return pd.DataFrame()  # Return empty DataFrame if file not found

def assign_coastal_region(row):
    """Assign coastal region based on latitude and longitude"""
    lat, lon = row['Latitude'], row['Longitude']
    
    for region, coords in COASTAL_REGIONS.items():
        lat_min, lat_max = coords['lat_range']
        lon_min, lon_max = coords['lon_range']
        if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
            return region
    
    return 'Other'  # For areas not in defined coastal regions

def calculate_monthly_best_zones(data):
    """Calculate best fishing zones by month"""
    monthly_best_zones = {}
    
    for month in data['Month'].unique():
        month_data = data[data['Month'] == month]
        month_zones = month_data['Fishing_Zone'].value_counts()
        if len(month_zones) > 0:
            monthly_best_zones[month] = month_zones.index[0]
    
    return monthly_best_zones

def calculate_zone_statistics(data):
    """Calculate comprehensive zone statistics"""
    stats = {
        'total_points': len(data),
        'zone_distribution': data['Fishing_Zone'].value_counts().to_dict(),
        'zone_percentages': (data['Fishing_Zone'].value_counts() / len(data) * 100).round(2).to_dict(),
        'avg_sst_by_zone': data.groupby('Fishing_Zone')['SST'].mean().round(2).to_dict(),
        'avg_chl_by_zone': data.groupby('Fishing_Zone')['Chlorophyll'].mean().round(3).to_dict(),
        'premium_locations': len(data[data['Fishing_Zone'] == 'Premium']),
        'high_quality_locations': len(data[data['Fishing_Zone'].isin(['Premium', 'High'])])
    }
    return stats

def calculate_regional_analysis(data):
    """Calculate analysis by coastal regions"""
    regional_stats = {}
    
    for region in data['Coastal_Region'].unique():
        if region != 'Other':
            region_data = data[data['Coastal_Region'] == region]
            if not region_data.empty:
                regional_stats[region] = {
                    'total_points': len(region_data),
                    'best_zone': region_data['Fishing_Zone'].value_counts().index[0] if not region_data.empty else 'N/A',
                    'premium_percentage': (len(region_data[region_data['Fishing_Zone'] == 'Premium']) / len(region_data) * 100).round(1),
                    'avg_sst': region_data['SST'].mean().round(2),
                    'avg_chlorophyll': region_data['Chlorophyll'].mean().round(3)
                }
    
    return regional_stats

def calculate_temporal_trends(data):
    """Calculate temporal trends in fishing zones"""
    monthly_trends = {}
    
    for month in sorted(data['Month'].unique()):
        month_data = data[data['Month'] == month]
        premium_count = len(month_data[month_data['Fishing_Zone'] == 'Premium'])
        high_count = len(month_data[month_data['Fishing_Zone'] == 'High'])
        total_count = len(month_data)
        
        quality_score = (premium_count * 5 + high_count * 4) / total_count if total_count > 0 else 0
        
        monthly_trends[month] = {
            'quality_score': round(quality_score, 2),
            'premium_percentage': round(premium_count / total_count * 100, 1) if total_count > 0 else 0,
            'high_quality_percentage': round((premium_count + high_count) / total_count * 100, 1) if total_count > 0 else 0
        }
    
    return monthly_trends

def get_top_fishing_locations(data, zone_type='Premium', limit=10):
    """Get top fishing locations for a specific zone type"""
    zone_data = data[data['Fishing_Zone'] == zone_type]
    
    if zone_data.empty:
        return []
    
    locations = []
    for _, row in zone_data.head(limit).iterrows():
        locations.append({
            'latitude': round(row['Latitude'], 4),
            'longitude': round(row['Longitude'], 4),
            'sst': round(row['SST'], 2),
            'chlorophyll': round(row['Chlorophyll'], 3),
            'month': row['Month'],
            'region': row['Coastal_Region']
        })
    
    return locations

# Load data once when app starts
pfz_data = load_pfz_data()

@app.route('/')
def index():
    """Main dashboard page"""
    if pfz_data.empty:
        return render_template('pfz_error.html', 
                             error="No PFZ data found. Please ensure combined_sst_chl_data.csv exists.")
    
    # Create main map visualization with all data points visible
    fig = px.scatter_map(
        pfz_data,
        lat="Latitude",
        lon="Longitude",
        color="Fishing_Zone",
        color_discrete_map={
            'Premium': '#006400',
            'High': '#228B22',
            'Medium': '#FFD700',
            'Low': '#FF8C00',
            'Poor': '#DC143C'
        },
        hover_data={
            "SST": ":.2f",
            "Chlorophyll": ":.3f",
            "Month": True,
            "Coastal_Region": True,
            "Fishing_Zone": True
        },
        title="Potential Fishing Zones Map - All Data Points",
        zoom=6,
        height=700,
        width=1200
    )
    
    # Calculate bounds to ensure all points are visible
    lat_min, lat_max = pfz_data['Latitude'].min(), pfz_data['Latitude'].max()
    lon_min, lon_max = pfz_data['Longitude'].min(), pfz_data['Longitude'].max()
    
    # Add padding to bounds
    lat_padding = (lat_max - lat_min) * 0.1
    lon_padding = (lon_max - lon_min) * 0.1
    
    # Calculate center point
    center_lat = (lat_min + lat_max) / 2
    center_lon = (lon_min + lon_max) / 2
    
    # Configure map layout to show all points
    fig.update_layout(
        margin={"r":0,"t":40,"l":0,"b":0},
        mapbox=dict(
            style="open-street-map",
            center=dict(lat=center_lat, lon=center_lon),
            zoom=5
        ),
        # Enable zoom controls and interactions
        dragmode='zoom',
        showlegend=True
    )
    
    # Configure mapbox for better interactivity - ensure all points are visible
    fig.update_traces(
        marker=dict(
            size=6,  # Smaller size to prevent overlap
            opacity=0.7  # Slightly transparent to see overlapping points
        ),
        hovertemplate="<b>Zone:</b> %{customdata[4]}<br>" +
                      "<b>SST:</b> %{customdata[0]:.2f}°C<br>" +
                      "<b>Chlorophyll:</b> %{customdata[1]:.3f} mg/m³<br>" +
                      "<b>Month:</b> %{customdata[2]}<br>" +
                      "<b>Region:</b> %{customdata[3]}<br>" +
                      "<b>Lat:</b> %{lat:.4f}<br>" +
                      "<b>Lon:</b> %{lon:.4f}<br>" +
                      "<extra></extra>"
    )
    
    map_html = pio.to_html(fig, full_html=False, include_plotlyjs='cdn')
    
    # Calculate statistics
    zone_stats = pfz_data['Fishing_Zone'].value_counts()
    zone_percentages = (zone_stats / len(pfz_data) * 100).round(1)
    
    total_points = len(pfz_data)
    sst_range = f"{pfz_data['SST'].min():.1f}°C - {pfz_data['SST'].max():.1f}°C"
    chl_range = f"{pfz_data['Chlorophyll'].min():.3f} - {pfz_data['Chlorophyll'].max():.3f} mg/m³"
    
    # Calculate monthly PFZ distributions
    monthly_distributions = {}
    for month in sorted(pfz_data['Month'].unique()):
        month_data = pfz_data[pfz_data['Month'] == month]
        month_zones = month_data['Fishing_Zone'].value_counts()
        monthly_distributions[month] = month_zones.to_dict()
    
    return render_template('pfz_index.html', 
                         map=map_html,
                         zone_stats=zone_stats.to_dict(),
                         zone_percentages=zone_percentages.to_dict(),
                         total_points=total_points,
                         sst_range=sst_range,
                         chl_range=chl_range,
                         months=sorted(pfz_data['Month'].unique()),
                         seasons=sorted(pfz_data['Season'].unique()),
                         coastal_regions=list(COASTAL_REGIONS.keys()),
                         monthly_distributions=monthly_distributions)

@app.route('/filter_map_by_month')
def filter_map_by_month():
    """Filter map data by month only"""
    month = request.args.get('month', 'all')
    
    print(f"DEBUG: Filtering for month: {month}")
    
    if month == 'all':
        filtered_data = pfz_data.copy()
        title = "All Months - All Data Points"
    else:
        filtered_data = pfz_data[pfz_data['Month'] == month].copy()
        title = f"{month} - {len(filtered_data)} Data Points"
    
    print(f"DEBUG: Filtered data points: {len(filtered_data)}")
    
    if filtered_data.empty:
        print(f"DEBUG: No data found for {month}")
        return jsonify({"error": f"No data found for {month}"})
    
    # Create map with filtered data
    print(f"DEBUG: Creating map with title: {title}")
    try:
        fig = px.scatter_map(
            filtered_data,
            lat="Latitude",
            lon="Longitude",
            color="Fishing_Zone",
            color_discrete_map={
                'Premium': '#006400',
                'High': '#228B22',
                'Medium': '#FFD700',
                'Low': '#FF8C00',
                'Poor': '#DC143C'
            },
            hover_data={
                "SST": ":.2f",
                "Chlorophyll": ":.3f",
                "Month": True,
                "Coastal_Region": True,
                "Fishing_Zone": True
            },
            title=title,
            zoom=6,
            height=700,
            width=1200
        )
        print(f"DEBUG: Map created successfully")
    except Exception as e:
        print(f"DEBUG: Error creating map: {e}")
        return jsonify({"error": f"Error creating map: {str(e)}"})
    
    # Adjust center and zoom based on filtered data
    if not filtered_data.empty:
        center_lat = filtered_data['Latitude'].mean()
        center_lon = filtered_data['Longitude'].mean()
        
        # Calculate appropriate zoom level based on data spread
        lat_range = filtered_data['Latitude'].max() - filtered_data['Latitude'].min()
        lon_range = filtered_data['Longitude'].max() - filtered_data['Longitude'].min()
        
        # Determine zoom level based on data spread
        max_range = max(lat_range, lon_range)
        if max_range > 10:
            zoom_level = 4
        elif max_range > 5:
            zoom_level = 5
        elif max_range > 2:
            zoom_level = 6
        else:
            zoom_level = 7
    else:
        center_lat, center_lon = 15.0, 77.0
        zoom_level = 5
    
    fig.update_layout(
        margin={"r":0,"t":40,"l":0,"b":0},
        mapbox=dict(
            style="open-street-map",
            center=dict(lat=center_lat, lon=center_lon),
            zoom=zoom_level
        ),
        showlegend=True,
        dragmode='pan'
    )
    
    # Configure markers for better visibility
    fig.update_traces(
        marker=dict(
            size=6,
            opacity=0.8
        ),
        hovertemplate="<b>Zone:</b> %{customdata[4]}<br>" +
                      "<b>SST:</b> %{customdata[0]:.2f}°C<br>" +
                      "<b>Chlorophyll:</b> %{customdata[1]:.3f} mg/m³<br>" +
                      "<b>Month:</b> %{customdata[2]}<br>" +
                      "<b>Region:</b> %{customdata[3]}<br>" +
                      "<b>Lat:</b> %{lat:.4f}<br>" +
                      "<b>Lon:</b> %{lon:.4f}<br>" +
                      "<extra></extra>"
    )
    
    try:
        map_html = pio.to_html(fig, full_html=False, include_plotlyjs='cdn')
        print(f"DEBUG: Map HTML generated, length: {len(map_html)}")
    except Exception as e:
        print(f"DEBUG: Error generating map HTML: {e}")
        return jsonify({"error": f"Error generating map HTML: {str(e)}"})
    
    # Calculate statistics for the filtered month
    zone_stats = filtered_data['Fishing_Zone'].value_counts()
    zone_percentages = (zone_stats / len(filtered_data) * 100).round(1)
    
    response_data = {
        "map_html": map_html,
        "zone_stats": zone_stats.to_dict(),
        "zone_percentages": zone_percentages.to_dict(),
        "total_points": len(filtered_data),
        "month": month
    }
    
    print(f"DEBUG: Returning response with map_html length: {len(map_html)}")
    return jsonify(response_data)

@app.route('/filter_data')
def filter_data():
    """Filter data based on parameters"""
    month = request.args.get('month', 'all')
    season = request.args.get('season', 'all')
    zone = request.args.get('zone', 'all')
    region = request.args.get('region', 'all')
    
    filtered_data = pfz_data.copy()
    
    if month != 'all':
        filtered_data = filtered_data[filtered_data['Month'] == month]
    
    if season != 'all':
        filtered_data = filtered_data[filtered_data['Season'] == season]
        
    if zone != 'all':
        filtered_data = filtered_data[filtered_data['Fishing_Zone'] == zone]
    
    if region != 'all':
        filtered_data = filtered_data[filtered_data['Coastal_Region'] == region]
    
    if filtered_data.empty:
        return jsonify({"error": "No data found for the selected filters"})
    
    # Create filtered map with zoom controls
    fig = px.scatter_map(
        filtered_data,
        lat="Latitude",
        lon="Longitude",
        color="Fishing_Zone",
        color_discrete_map={
            'Premium': '#006400',
            'High': '#228B22',
            'Medium': '#FFD700',
            'Low': '#FF8C00',
            'Poor': '#DC143C'
        },
        hover_data={
            "SST": ":.2f",
            "Chlorophyll": ":.3f",
            "Month": True,
            "Season": True,
            "Coastal_Region": True,
            "Fishing_Zone": True
        },
        title=f"Filtered Potential Fishing Zones",
        height=700,
        width=1200
    )
    
    # Adjust zoom and center based on filtered data
    center_lat = filtered_data['Latitude'].mean()
    center_lon = filtered_data['Longitude'].mean()
    
    # Calculate appropriate zoom level based on data spread
    lat_range = filtered_data['Latitude'].max() - filtered_data['Latitude'].min()
    lon_range = filtered_data['Longitude'].max() - filtered_data['Longitude'].min()
    
    # Determine zoom level based on data spread
    max_range = max(lat_range, lon_range)
    if max_range > 10:
        zoom_level = 4
    elif max_range > 5:
        zoom_level = 5
    elif max_range > 2:
        zoom_level = 6
    else:
        zoom_level = 7
    
    fig.update_layout(
        margin={"r":0,"t":40,"l":0,"b":0},
        mapbox=dict(
            style="open-street-map",
            center=dict(lat=center_lat, lon=center_lon),
            zoom=zoom_level
        ),
        showlegend=True,
        dragmode='pan'
    )
    
    # Configure markers for better visibility of all points
    fig.update_traces(
        marker=dict(
            size=6,  # Smaller size to prevent overlap
            opacity=0.8  # Slightly transparent to see overlapping points
        ),
        hovertemplate="<b>Zone:</b> %{customdata[5]}<br>" +
                      "<b>SST:</b> %{customdata[0]:.2f}°C<br>" +
                      "<b>Chlorophyll:</b> %{customdata[1]:.3f} mg/m³<br>" +
                      "<b>Month:</b> %{customdata[2]}<br>" +
                      "<b>Season:</b> %{customdata[3]}<br>" +
                      "<b>Region:</b> %{customdata[4]}<br>" +
                      "<b>Lat:</b> %{lat:.4f}<br>" +
                      "<b>Lon:</b> %{lon:.4f}<br>" +
                      "<extra></extra>"
    )
    
    map_html = pio.to_html(fig, full_html=False, include_plotlyjs='cdn')
    
    # Calculate filtered statistics
    zone_stats = filtered_data['Fishing_Zone'].value_counts()
    zone_percentages = (zone_stats / len(filtered_data) * 100).round(1)
    
    return jsonify({
        "map_html": map_html,
        "zone_stats": zone_stats.to_dict(),
        "zone_percentages": zone_percentages.to_dict(),
        "total_points": len(filtered_data)
    })

@app.route('/analytics')
def analytics():
    """Analytics and charts page"""
    if pfz_data.empty:
        return render_template('pfz_error.html', 
                             error="No PFZ data found for analytics.")
    
    # Calculate best fishing zones by month for analytics page
    monthly_best_zones = calculate_monthly_best_zones(pfz_data)
    
    return render_template('pfz_analytics.html', 
                         months=sorted(pfz_data['Month'].unique()),
                         monthly_best_zones=monthly_best_zones)

@app.route('/get_chart/<chart_type>')
def get_chart(chart_type):
    """Generate different types of charts"""
    if pfz_data.empty:
        return Response("No data available", status=404)
    
    # Get month parameter for monthly charts
    month = request.args.get('month', 'all')
    
    plt.style.use('default')
    
    # Filter data if month is specified
    if month != 'all' and month in pfz_data['Month'].unique():
        chart_data = pfz_data[pfz_data['Month'] == month]
        title_suffix = f" - {month}"
    else:
        chart_data = pfz_data
        title_suffix = " - All Months"
    
    zone_colors = {
        'Premium': '#006400',  # Dark green
        'High': '#228B22',     # Forest green
        'Medium': '#FFD700',   # Gold
        'Low': '#FF8C00',      # Dark orange
        'Poor': '#DC143C'      # Crimson
    }
    
    if chart_type == 'zone_distribution':
        # Zone distribution pie chart
        fig, ax = plt.subplots(figsize=(10, 8))
        zone_counts = chart_data['Fishing_Zone'].value_counts()
        colors = [zone_colors[zone] for zone in zone_counts.index]
        # colors = ['#006400', '#228B22', '#FFD700', '#FF8C00', '#DC143C']
        
        wedges, texts, autotexts = ax.pie(zone_counts.values, 
                                         labels=zone_counts.index, 
                                         colors=colors,
                                         autopct='%1.1f%%',
                                         startangle=90)
        
        ax.set_title(f'Distribution of Fishing Zones{title_suffix}', fontsize=16, fontweight='bold')
        
        # Make percentage text more readable
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
        
    elif chart_type == 'sst_chlorophyll_scatter':
        # SST vs Chlorophyll scatter plot
        fig, ax = plt.subplots(figsize=(12, 8))
        
        zone_colors = {
            'Premium': '#006400',
            'High': '#228B22', 
            'Medium': '#FFD700',
            'Low': '#FF8C00',
            'Poor': '#DC143C'
        }
        
        for zone in chart_data['Fishing_Zone'].unique():
            zone_data = chart_data[chart_data['Fishing_Zone'] == zone]
            ax.scatter(zone_data['SST'], zone_data['Chlorophyll'],
                      c=zone_colors[zone], label=zone, alpha=0.7, s=20)
        
        ax.set_xlabel('Sea Surface Temperature (°C)', fontsize=12)
        ax.set_ylabel('Chlorophyll-a (mg/m³)', fontsize=12)
        ax.set_title(f'Fishing Zones: SST vs Chlorophyll{title_suffix}', fontsize=16, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
    elif chart_type == 'monthly_distribution':
        # Monthly distribution heatmap
        fig, ax = plt.subplots(figsize=(14, 8))
        
        monthly_zones = pfz_data.groupby(['Month', 'Fishing_Zone']).size().unstack(fill_value=0)
        monthly_zones_pct = monthly_zones.div(monthly_zones.sum(axis=1), axis=0) * 100
        
        sns.heatmap(monthly_zones_pct.T, annot=True, fmt='.1f', 
                   cmap='RdYlGn', cbar_kws={'label': 'Percentage (%)'}, ax=ax)
        ax.set_title('Monthly Distribution of Fishing Zones (%)', fontsize=16, fontweight='bold')
        ax.set_xlabel('Month', fontsize=12)
        ax.set_ylabel('Fishing Zone', fontsize=12)
        
    elif chart_type == 'parameter_histograms':
        # SST and Chlorophyll histograms
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # SST histogram
        ax1.hist(chart_data['SST'], bins=30, color='skyblue', alpha=0.7, edgecolor='black')
        ax1.set_xlabel('Sea Surface Temperature (°C)', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.set_title(f'Distribution of SST Values{title_suffix}', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Chlorophyll histogram
        ax2.hist(chart_data['Chlorophyll'], bins=30, color='lightgreen', alpha=0.7, edgecolor='black')
        ax2.set_xlabel('Chlorophyll-a (mg/m³)', fontsize=12)
        ax2.set_ylabel('Frequency', fontsize=12)
        ax2.set_title(f'Distribution of Chlorophyll Values{title_suffix}', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
    else:
        return Response("Chart type not found", status=404)
    
    # Save plot to bytes
    output = io.BytesIO()
    FigureCanvas(fig).print_png(output)
    plt.close(fig)
    
    return Response(output.getvalue(), mimetype='image/png')

if __name__ == '__main__':
    print("Starting Potential Fishing Zones Application...")
    print(f"Loaded {len(pfz_data)} data points")
    if not pfz_data.empty:
        print(f"Data covers months: {', '.join(sorted(pfz_data['Month'].unique()))}")
        print(f"Zone distribution: {pfz_data['Fishing_Zone'].value_counts().to_dict()}")
        print(f"Coastal regions: {', '.join(COASTAL_REGIONS.keys())}")
    app.run(debug=True, port=5001) 