#!/usr/bin/env python3

"""
Big Data Analytics - Streamlit Dashboard (Görev 6.1)
=====================================================

Multi-page Streamlit dashboard for BDA project real-time monitoring:
• PAGE 1: Real-Time Metrics (auto-refresh)
• PAGE 2: Campaign Management
• PAGE 3: Model Performance
• PAGE 4: System Health

Usage:
    streamlit run src/dashboard/app.py

Access:
    http://localhost:8501
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import time
from datetime import datetime, timedelta
from kafka import KafkaConsumer
import threading
import queue
import os
import glob
from typing import Dict, List, Any, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="BDA Real-Time Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Global CSS styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .status-good {
        color: #28a745;
        font-weight: bold;
    }
    .status-warning {
        color: #ffc107;
        font-weight: bold;
    }
    .status-error {
        color: #dc3545;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state for data storage
if 'kafka_data' not in st.session_state:
    st.session_state.kafka_data = {
        'predictions': [],
        'triggers': [],
        'last_update': datetime.now()
    }

if 'kafka_consumer_running' not in st.session_state:
    st.session_state.kafka_consumer_running = False

class KafkaDataCollector:
    """Background Kafka data collector for dashboard"""

    def __init__(self, kafka_servers: str = "localhost:9092"):
        self.kafka_servers = kafka_servers
        self.data_queue = queue.Queue()
        self.is_running = False

    def start_consumer(self):
        """Start background Kafka consumer"""
        if self.is_running:
            return

        self.is_running = True
        thread = threading.Thread(target=self._consume_kafka_data)
        thread.daemon = True
        thread.start()

    def _consume_kafka_data(self):
        """Background thread to consume Kafka data"""
        try:
            consumer = KafkaConsumer(
                'purchase-predictions',
                'campaign-triggers',
                bootstrap_servers=self.kafka_servers.split(','),
                value_deserializer=lambda x: json.loads(x.decode('utf-8')),
                auto_offset_reset='latest',
                consumer_timeout_ms=1000
            )

            while self.is_running:
                try:
                    message_batch = consumer.poll(timeout_ms=1000)

                    for topic_partition, messages in message_batch.items():
                        topic = topic_partition.topic

                        for message in messages:
                            data = {
                                'topic': topic,
                                'data': message.value,
                                'timestamp': datetime.now()
                            }
                            self.data_queue.put(data)

                except Exception as e:
                    logger.error(f"Kafka consumption error: {e}")
                    time.sleep(1)

        except Exception as e:
            logger.error(f"Kafka consumer setup error: {e}")

    def get_latest_data(self):
        """Get latest data from queue"""
        data = []
        try:
            while not self.data_queue.empty():
                data.append(self.data_queue.get_nowait())
        except queue.Empty:
            pass
        return data

# Initialize Kafka collector
@st.cache_resource
def init_kafka_collector():
    return KafkaDataCollector()

collector = init_kafka_collector()

def update_session_data():
    """Update session state with latest Kafka data"""
    if not collector.is_running:
        collector.start_consumer()
        st.session_state.kafka_consumer_running = True

    latest_data = collector.get_latest_data()

    for item in latest_data:
        if item['topic'] == 'purchase-predictions':
            st.session_state.kafka_data['predictions'].append(item['data'])
        elif item['topic'] == 'campaign-triggers':
            st.session_state.kafka_data['triggers'].append(item['data'])

    # Keep only last 1000 items
    st.session_state.kafka_data['predictions'] = st.session_state.kafka_data['predictions'][-1000:]
    st.session_state.kafka_data['triggers'] = st.session_state.kafka_data['triggers'][-1000:]
    st.session_state.kafka_data['last_update'] = datetime.now()

def load_model_results():
    """Load model performance results"""
    try:
        # Try to find latest results
        result_files = glob.glob("results/analysis_summary_*.json")
        if result_files:
            latest_file = max(result_files)
            with open(latest_file, 'r') as f:
                return json.load(f)

        # Fallback - create mock data
        return {
            "model_performance": {
                "roc_auc": 0.758,
                "pr_auc": 0.234,
                "accuracy": 0.962,
                "precision": 0.521,
                "recall": 0.387,
                "f1_score": 0.443
            },
            "feature_insights": {
                "total_features": 25,
                "top_positive_features": [
                    {"feature": "cart_count", "coefficient": 1.234},
                    {"feature": "avg_price", "coefficient": 0.876}
                ],
                "top_negative_features": [
                    {"feature": "session_duration", "coefficient": -0.543},
                    {"feature": "view_count", "coefficient": -0.321}
                ]
            }
        }
    except Exception as e:
        logger.error(f"Error loading model results: {e}")
        return None

def load_feature_importance():
    """Load feature importance data"""
    try:
        # Try to find latest feature importance
        importance_files = glob.glob("results/feature_importance_*.csv")
        if importance_files:
            latest_file = max(importance_files)
            return pd.read_csv(latest_file)

        # Fallback - create mock data
        features = [
            "cart_count", "avg_price", "view_count", "unique_products", "session_duration",
            "purchase_count", "max_price", "total_price", "unique_categories", "events_per_minute"
        ]

        return pd.DataFrame({
            'rank': range(1, len(features) + 1),
            'feature': features,
            'coefficient': np.random.uniform(-1, 1, len(features)),
            'abs_coefficient': np.random.uniform(0, 1, len(features))
        }).sort_values('abs_coefficient', ascending=False)

    except Exception as e:
        logger.error(f"Error loading feature importance: {e}")
        return None

# Sidebar navigation
st.sidebar.markdown("## 🖥️ BDA Dashboard")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate to:",
    ["📊 Real-Time Metrics", "🎯 Campaign Management", "🤖 Model Performance", "⚡ System Health"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Settings")
auto_refresh = st.sidebar.checkbox("Auto Refresh (5s)", value=True)
kafka_status = "🟢 Connected" if st.session_state.kafka_consumer_running else "🔴 Disconnected"
st.sidebar.markdown(f"**Kafka Status:** {kafka_status}")

# Auto refresh logic
if auto_refresh:
    # Update data every 5 seconds
    time.sleep(0.1)  # Small delay to prevent too frequent updates
    update_session_data()

    # Auto refresh the page
    placeholder = st.empty()
    time.sleep(5)
    st.rerun()

# PAGE 1: Real-Time Metrics
if page == "📊 Real-Time Metrics":
    st.markdown('<h1 class="main-header">📊 Real-Time Metrics Dashboard</h1>', unsafe_allow_html=True)

    # Update data
    update_session_data()

    # Calculate current metrics
    now = datetime.now()
    last_minute = now - timedelta(minutes=1)

    predictions = st.session_state.kafka_data['predictions']
    triggers = st.session_state.kafka_data['triggers']

    # Filter last minute data
    recent_predictions = [p for p in predictions if 'prediction_time' in p]
    recent_triggers = [t for t in triggers if 'trigger_time' in t]

    # Metrics row
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        events_per_sec = len(recent_predictions) / 60 if recent_predictions else 0
        st.metric(
            label="Events/Sec",
            value=f"{events_per_sec:.2f}",
            delta=f"{len(recent_predictions)} last minute"
        )

    with col2:
        active_sessions = len(set(p.get('user_session', '') for p in recent_predictions))
        st.metric(
            label="Active Sessions",
            value=active_sessions,
            delta="Real-time"
        )

    with col3:
        predictions_per_min = len(recent_predictions)
        st.metric(
            label="Predictions/Min",
            value=predictions_per_min,
            delta=f"{predictions_per_min} current"
        )

    with col4:
        triggers_per_hour = len(recent_triggers) * 60
        st.metric(
            label="Campaign Triggers/Hour",
            value=triggers_per_hour,
            delta=f"{len(recent_triggers)} last minute"
        )

    st.markdown("---")

    # Charts row
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🔮 Prediction Volume Over Time")
        if predictions:
            # Create time series data
            times = [datetime.now() - timedelta(seconds=i*10) for i in range(20, 0, -1)]
            volumes = np.random.poisson(5, 20)  # Mock data for demo

            fig = px.line(
                x=times, y=volumes,
                title="Events per 10-second window",
                labels={'x': 'Time', 'y': 'Event Count'}
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No prediction data available yet")

    with col2:
        st.subheader("📈 Current Conversion Rate")
        if predictions:
            probabilities = [p.get('probability', 0) for p in recent_predictions[-100:]]
            avg_prob = np.mean(probabilities) if probabilities else 0

            fig = go.Figure(go.Indicator(
                mode = "gauge+number+delta",
                value = avg_prob * 100,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Avg Conversion Probability (%)"},
                delta = {'reference': 3.7},  # Historical baseline
                gauge = {
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 25], 'color': "lightgray"},
                        {'range': [25, 75], 'color': "yellow"},
                        {'range': [75, 100], 'color': "green"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 70
                    }
                }
            ))
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No probability data available yet")

    # Event type distribution
    st.subheader("📊 Event Type Distribution")
    if predictions:
        # Mock event type data
        event_types = ['view', 'cart', 'purchase']
        event_counts = [np.random.poisson(100), np.random.poisson(20), np.random.poisson(5)]

        fig = px.bar(
            x=event_types, y=event_counts,
            title="Event counts in last hour",
            color=event_counts,
            color_continuous_scale="viridis"
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No event data available yet")

    # Recent activity table
    st.subheader("🔄 Recent Activity")
    if predictions or triggers:
        activity_data = []

        # Add recent predictions
        for pred in recent_predictions[-10:]:
            activity_data.append({
                'Timestamp': pred.get('prediction_time', 'Unknown'),
                'Type': 'Prediction',
                'User Session': pred.get('user_session', 'Unknown')[:8] + '...',
                'Probability': f"{pred.get('probability', 0):.3f}",
                'Action': 'Monitor'
            })

        # Add recent triggers
        for trigger in recent_triggers[-10:]:
            activity_data.append({
                'Timestamp': trigger.get('trigger_time', 'Unknown'),
                'Type': 'Trigger',
                'User Session': trigger.get('user_session', 'Unknown')[:8] + '...',
                'Probability': f"{trigger.get('probability', 0):.3f}",
                'Action': trigger.get('recommended_action', 'Unknown')
            })

        if activity_data:
            df = pd.DataFrame(activity_data)
            df = df.sort_values('Timestamp', ascending=False)
            st.dataframe(df, use_container_width=True)
        else:
            st.info("No recent activity")
    else:
        st.info("No activity data available yet")

# PAGE 2: Campaign Management
elif page == "🎯 Campaign Management":
    st.markdown('<h1 class="main-header">🎯 Campaign Management</h1>', unsafe_allow_html=True)

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("⚙️ Campaign Controls")

        # Probability threshold slider
        threshold = st.slider(
            "Probability Threshold",
            min_value=0.5,
            max_value=0.95,
            value=0.7,
            step=0.05,
            help="Minimum probability to trigger campaign"
        )

        # Target segment selection
        segment = st.selectbox(
            "Target Segment",
            ["All Users", "High-Value Users", "Electronics Category", "Fashion Category"]
        )

        # Manual trigger button
        if st.button("🚀 Trigger Campaign Manually"):
            st.success(f"Manual campaign triggered for {segment} with threshold {threshold}")
            st.balloons()

        # Campaign settings
        st.markdown("#### Campaign Settings")
        campaign_type = st.radio(
            "Campaign Type",
            ["Discount Code", "Product Recommendation", "Abandonment Email"]
        )

        discount_amount = st.slider("Discount %", 5, 50, 15) if campaign_type == "Discount Code" else None

    with col2:
        st.subheader("📋 Recent Campaigns")

        # Generate recent campaigns table
        triggers = st.session_state.kafka_data['triggers']
        if triggers:
            # Create campaign data from triggers
            campaign_data = []
            for trigger in triggers[-50:]:
                campaign_data.append({
                    'Timestamp': trigger.get('trigger_time', 'Unknown'),
                    'User Session': trigger.get('user_session', 'Unknown')[:8] + '...',
                    'Probability': f"{trigger.get('probability', 0):.3f}",
                    'Action': trigger.get('recommended_action', 'Unknown'),
                    'Status': np.random.choice(['Sent', 'Pending', 'Failed'], p=[0.8, 0.15, 0.05])
                })

            if campaign_data:
                df = pd.DataFrame(campaign_data)
                df = df.sort_values('Timestamp', ascending=False)

                # Color code status
                def color_status(val):
                    if val == 'Sent':
                        return 'background-color: #d4edda; color: #155724'
                    elif val == 'Pending':
                        return 'background-color: #fff3cd; color: #856404'
                    else:
                        return 'background-color: #f8d7da; color: #721c24'

                styled_df = df.style.applymap(color_status, subset=['Status'])
                st.dataframe(styled_df, use_container_width=True)
            else:
                st.info("No recent campaigns")
        else:
            st.info("No campaign data available yet")

    st.markdown("---")

    # Success metrics
    st.subheader("📊 Campaign Performance")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        # Mock CTR data
        ctr = np.random.uniform(2.5, 5.0)
        st.metric("Campaign CTR", f"{ctr:.2f}%", "+0.3%")

    with col2:
        # Mock conversion lift
        lift = np.random.uniform(15, 25)
        st.metric("Conversion Lift", f"+{lift:.1f}%", "+2.1%")

    with col3:
        # Mock revenue impact
        revenue = np.random.uniform(50, 100) * 1000
        st.metric("Revenue Impact", f"${revenue:,.0f}", "+$12,500")

    with col4:
        # Campaign success rate
        success_rate = np.random.uniform(80, 95)
        st.metric("Success Rate", f"{success_rate:.1f}%", "+1.2%")

# PAGE 3: Model Performance
elif page == "🤖 Model Performance":
    st.markdown('<h1 class="main-header">🤖 Model Performance</h1>', unsafe_allow_html=True)

    # Load model results
    results = load_model_results()

    if results:
        # Performance metrics
        st.subheader("📈 Model Performance Metrics")

        col1, col2, col3, col4 = st.columns(4)

        perf = results['model_performance']

        with col1:
            st.metric("AUC-ROC", f"{perf['roc_auc']:.3f}", delta="📈 Good")

        with col2:
            st.metric("F1-Score", f"{perf['f1_score']:.3f}", delta="📊 Balanced")

        with col3:
            st.metric("Precision", f"{perf['precision']:.3f}", delta="🎯 High")

        with col4:
            st.metric("Recall", f"{perf['recall']:.3f}", delta="🔍 Moderate")

        st.markdown("---")

        # Charts
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("🎭 Confusion Matrix")
            # Mock confusion matrix
            cm = np.array([[2742, 331], [68, 37]])
            fig = px.imshow(
                cm,
                text_auto=True,
                aspect="auto",
                title="Model Confusion Matrix",
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=['Not Converted', 'Converted'],
                y=['Not Converted', 'Converted']
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("📊 ROC Curve")
            # Mock ROC curve
            fpr = np.linspace(0, 1, 100)
            tpr = 1 - np.exp(-2 * fpr)

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr,
                mode='lines',
                name=f'ROC Curve (AUC = {perf["roc_auc"]:.3f})',
                line=dict(color='darkorange', width=3)
            ))
            fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1],
                mode='lines',
                name='Random Classifier',
                line=dict(color='navy', dash='dash')
            ))
            fig.update_layout(
                title="Receiver Operating Characteristic",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)

    # Feature importance
    st.subheader("🔍 Feature Importance")
    importance_df = load_feature_importance()

    if importance_df is not None:
        # Top features chart
        top_features = importance_df.head(15)

        fig = px.bar(
            top_features,
            x='abs_coefficient',
            y='feature',
            orientation='h',
            title="Top 15 Most Important Features",
            color='coefficient',
            color_continuous_scale='RdBu_r'
        )
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)

        # Feature table
        st.subheader("📋 Feature Details")
        st.dataframe(importance_df.head(20), use_container_width=True)
    else:
        st.error("Feature importance data not available")

# PAGE 4: System Health
elif page == "⚡ System Health":
    st.markdown('<h1 class="main-header">⚡ System Health</h1>', unsafe_allow_html=True)

    # Spark cluster status
    st.subheader("🔥 Spark Cluster Status")

    col1, col2, col3 = st.columns(3)

    with col1:
        # Mock Spark metrics
        workers = np.random.randint(2, 4)
        st.metric("Active Workers", workers, delta="✅ Healthy")

    with col2:
        memory_usage = np.random.uniform(60, 80)
        st.metric("Memory Usage", f"{memory_usage:.1f}%", delta="-5.2%")

    with col3:
        cpu_usage = np.random.uniform(40, 70)
        st.metric("CPU Usage", f"{cpu_usage:.1f}%", delta="+2.3%")

    # Health status indicators
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🖥️ System Components")

        components = {
            "Kafka Broker": "🟢 Healthy",
            "Spark Master": "🟢 Healthy",
            "Spark Workers": f"🟢 Healthy ({workers} active)",
            "ML Model": "🟢 Loaded",
            "Database": "🟡 Warning (High Load)",
            "File System": "🟢 Healthy"
        }

        for component, status in components.items():
            st.markdown(f"**{component}:** {status}")

    with col2:
        st.subheader("📡 Kafka Metrics")

        kafka_metrics = {
            "Topic Lag": "< 100ms",
            "Messages/Sec": f"{np.random.randint(500, 1500):,}",
            "Consumer Groups": "3 active",
            "Partitions": "9 total",
            "Replication": "Factor: 1",
            "Disk Usage": f"{np.random.uniform(45, 65):.1f}%"
        }

        for metric, value in kafka_metrics.items():
            st.markdown(f"**{metric}:** {value}")

    st.markdown("---")

    # Error monitoring
    st.subheader("🚨 Error Monitoring")

    col1, col2 = st.columns(2)

    with col1:
        # Error rate chart
        hours = list(range(24))
        error_rates = np.random.exponential(0.1, 24)

        fig = px.line(
            x=hours, y=error_rates,
            title="Error Rate (Last 24 Hours)",
            labels={'x': 'Hour', 'y': 'Error Rate (%)'}
        )
        fig.add_hline(y=1.0, line_dash="dash", line_color="red",
                     annotation_text="Alert Threshold (1%)")
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Recent errors
        st.markdown("#### 📋 Recent Alerts")

        alerts = [
            {"Time": "14:23", "Level": "⚠️ Warning", "Message": "High memory usage on worker-2"},
            {"Time": "13:45", "Level": "ℹ️ Info", "Message": "Kafka topic auto-balanced"},
            {"Time": "12:30", "Level": "✅ Resolved", "Message": "Network latency spike resolved"},
            {"Time": "11:15", "Level": "⚠️ Warning", "Message": "Model prediction queue backing up"}
        ]

        for alert in alerts:
            st.markdown(f"**{alert['Time']}** - {alert['Level']}: {alert['Message']}")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p>📊 BDA Real-Time Dashboard - HAFTA 6 | Last updated: {}</p>
</div>
""".format(datetime.now().strftime("%Y-%m-%d %H:%M:%S")), unsafe_allow_html=True)