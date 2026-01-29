#!/usr/bin/env python3

"""
Real Mart Data Dashboard - Main Dashboard
========================================

Gerçek mart verisi ile çalışan ana dashboard:
- ML model performance & ground truth validation
- Campaign conversion tracking
- Real-time streaming analytics
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
import time
from datetime import datetime, timedelta
from kafka import KafkaConsumer
import threading
from queue import Queue
import subprocess
import psutil

# Page config
st.set_page_config(
    page_title="🌊 Enhanced BDA Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'predictions_data' not in st.session_state:
    st.session_state.predictions_data = []
if 'campaigns_data' not in st.session_state:
    st.session_state.campaigns_data = []
if 'purchases_data' not in st.session_state:
    st.session_state.purchases_data = []
if 'kafka_consumer' not in st.session_state:
    st.session_state.kafka_consumer = None

class RealMartKafkaConsumer:
    def __init__(self):
        self.predictions_queue = Queue()
        self.campaigns_queue = Queue()
        self.purchases_queue = Queue()
        self.running = False
        self.consumer_thread = None

    def start_consumer(self):
        """Start Kafka consumer in background thread"""
        if self.running:
            return

        self.running = True
        self.consumer_thread = threading.Thread(target=self._consume_messages, daemon=True)
        self.consumer_thread.start()

    def _consume_messages(self):
        """Consume messages from Kafka topics"""
        try:
            consumer = KafkaConsumer(
                'purchase-predictions',
                'campaign-triggers',
                'purchase-conversions',
                bootstrap_servers=['localhost:9092'],
                value_deserializer=lambda m: json.loads(m.decode('utf-8')),
                consumer_timeout_ms=1000
            )

            while self.running:
                for message in consumer:
                    if not self.running:
                        break

                    if message.topic == 'purchase-predictions':
                        self.predictions_queue.put(message.value)
                    elif message.topic == 'campaign-triggers':
                        self.campaigns_queue.put(message.value)
                    elif message.topic == 'purchase-conversions':
                        self.purchases_queue.put(message.value)

        except Exception as e:
            st.error(f"Kafka consumer error: {e}")

    def get_new_predictions(self):
        """Get new predictions from queue"""
        predictions = []
        while not self.predictions_queue.empty():
            try:
                predictions.append(self.predictions_queue.get_nowait())
            except:
                break
        return predictions

    def get_new_campaigns(self):
        """Get new campaigns from queue"""
        campaigns = []
        while not self.campaigns_queue.empty():
            try:
                campaigns.append(self.campaigns_queue.get_nowait())
            except:
                break
        return campaigns

    def get_new_purchases(self):
        """Get new purchases from queue"""
        purchases = []
        while not self.purchases_queue.empty():
            try:
                purchases.append(self.purchases_queue.get_nowait())
            except:
                break
        return purchases

def init_kafka_consumer():
    """Initialize Kafka consumer"""
    if st.session_state.kafka_consumer is None:
        st.session_state.kafka_consumer = RealMartKafkaConsumer()
        st.session_state.kafka_consumer.start_consumer()

def update_data():
    """Update data from Kafka"""
    if st.session_state.kafka_consumer:
        # Get new predictions
        new_predictions = st.session_state.kafka_consumer.get_new_predictions()
        for pred in new_predictions:
            pred['timestamp'] = datetime.now()
            st.session_state.predictions_data.append(pred)

        # Get new campaigns
        new_campaigns = st.session_state.kafka_consumer.get_new_campaigns()
        for camp in new_campaigns:
            camp['timestamp'] = datetime.now()
            st.session_state.campaigns_data.append(camp)

        # Get new purchases
        new_purchases = st.session_state.kafka_consumer.get_new_purchases()
        for purchase in new_purchases:
            purchase['timestamp'] = datetime.now()
            st.session_state.purchases_data.append(purchase)

        # No data limits - keep all records for continuous operation
        # Data will accumulate over time showing full session history

def calculate_conversion_rate():
    """Calculate campaign conversion rate"""
    if not st.session_state.campaigns_data or not st.session_state.purchases_data:
        return 0.0, 0, 0, 0.0

    campaigns_count = len(st.session_state.campaigns_data)
    purchases_count = len(st.session_state.purchases_data)
    conversion_rate = (purchases_count / campaigns_count * 100) if campaigns_count > 0 else 0.0

    # Calculate revenue
    total_revenue = sum(p.get('amount', 0) for p in st.session_state.purchases_data)

    return conversion_rate, campaigns_count, purchases_count, total_revenue

def main():
    """Main dashboard function"""

    # Title and sidebar
    st.title("🛒 Real Data Dashboard")
    st.markdown("### 🧠 ML Model Performance with Ground Truth Validation")
    st.markdown("---")

    # Sidebar controls
    with st.sidebar:
        st.header("🎛️ Real Data Controls")

        # Data source info
        st.subheader("📊 Data Source")
        st.info("✅ Real Dataset (3,188 sessions)")
        st.success("🧠 Trained LogisticRegression Model")
        st.warning("🎯 Ground Truth Validation Active")

        # Speed control
        st.subheader("⚡ Data Flow Speed")
        speed = st.selectbox(
            "Events per second:",
            [0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0],
            index=2,
            help="Adjust data generation speed"
        )

        # Control buttons
        col1, col2 = st.columns(2)

        with col1:
            if st.button("🚀 Start Producer", key="start_producer", use_container_width=True):
                with st.spinner("Starting producer..."):
                    try:
                        # Kill any existing producer first using psutil
                        for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
                            try:
                                if "data_producer.py" in " ".join(proc.cmdline()):
                                    proc.terminate()
                            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                                pass
                        
                        time.sleep(1)

                        # Start new producer
                        # Use subprocess.Popen without shell=True for better portability
                        # In Windows we might need python specifically if it's not in path as just 'python' 
                        # but usually it is.
                        cmd = ["python", "data_producer.py", "--duration", "999", "--speed", str(speed)]
                        
                        # Start detached process
                        if hasattr(subprocess, 'DETACHED_PROCESS'):
                            creationflags = subprocess.DETACHED_PROCESS
                        else:
                            creationflags = 0

                        result = subprocess.Popen(
                            cmd,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            creationflags=creationflags
                        )

                        st.success(f"✅ Producer started at {speed} events/sec!")
                        st.info("Check logs for real-time activity")

                    except Exception as e:
                        st.error(f"❌ Failed to start: {str(e)}")

        with col2:
            if st.button("⏹️ Stop Producer", key="stop_producer", use_container_width=True):
                with st.spinner("Stopping producer..."):
                    try:
                        # Cross-platform kill
                        killed = False
                        for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
                            try:
                                if "data_producer.py" in " ".join(proc.cmdline()):
                                    proc.terminate()
                                    killed = True
                            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                                pass
                        
                        if killed:
                            st.success("✅ Producer stopped!")
                        else:
                            st.warning("⚠️ No producer was running")

                    except Exception as e:
                        st.error(f"❌ Failed to stop: {str(e)}")

        # Producer status check
        st.subheader("📈 Producer Status")
        try:
            # Cross-platform check
            running_pids = []
            for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
                try:
                    if "data_producer.py" in " ".join(proc.cmdline()):
                        running_pids.append(str(proc.pid))
                except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                    pass
            
            if running_pids:
                st.success("🟢 Producer is running")
                st.info(f"PIDs: {', '.join(running_pids)}")
            else:
                st.warning("🔴 Producer is not running")
        except Exception as e:
            st.error(f"❌ Cannot check producer status: {e}")

        # Statistics
        st.subheader("📊 Session Statistics")
        st.metric("Predictions", len(st.session_state.predictions_data))
        st.metric("Campaigns", len(st.session_state.campaigns_data))
        st.metric("Purchases", len(st.session_state.purchases_data))

    # Initialize Kafka consumer
    init_kafka_consumer()

    # Auto refresh container
    placeholder = st.empty()

    with placeholder.container():
        # Update data
        update_data()

        # Calculate conversion metrics
        conversion_rate, total_campaigns, total_purchases, total_revenue = calculate_conversion_rate()

        # Calculate probability ranges
        prob_ranges = {"High (>0.7)": 0, "Medium (0.3-0.7)": 0, "Low (<0.3)": 0}
        purchase_ranges = {"High (>0.7)": 0, "Medium (0.3-0.7)": 0, "Low (<0.3)": 0}

        if st.session_state.predictions_data:
            for pred in st.session_state.predictions_data:
                prob = pred.get('conversion_probability', 0)
                is_purchase = pred.get('actual_conversion', 0)

                if prob > 0.7:
                    prob_ranges["High (>0.7)"] += 1
                    if is_purchase:
                        purchase_ranges["High (>0.7)"] += 1
                elif prob >= 0.3:
                    prob_ranges["Medium (0.3-0.7)"] += 1
                    if is_purchase:
                        purchase_ranges["Medium (0.3-0.7)"] += 1
                else:
                    prob_ranges["Low (<0.3)"] += 1
                    if is_purchase:
                        purchase_ranges["Low (<0.3)"] += 1

        # Enhanced metrics row
        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            st.metric(
                label="🔮 Total Predictions",
                value=len(st.session_state.predictions_data),
                delta=f"Live streaming"
            )

        with col2:
            st.metric(
                label="🔥 High Probability",
                value=prob_ranges["High (>0.7)"],
                delta=f"{purchase_ranges['High (>0.7)']} purchases"
            )

        with col3:
            st.metric(
                label="🔶 Medium Probability",
                value=prob_ranges["Medium (0.3-0.7)"],
                delta=f"{purchase_ranges['Medium (0.3-0.7)']} purchases"
            )

        with col4:
            st.metric(
                label="🔵 Low Probability",
                value=prob_ranges["Low (<0.3)"],
                delta=f"{purchase_ranges['Low (<0.3)']} purchases"
            )

        with col5:
            if st.session_state.predictions_data:
                avg_prob = sum(p['conversion_probability'] for p in st.session_state.predictions_data) / len(st.session_state.predictions_data)
                total_purchases = sum(p.get('actual_conversion', 0) for p in st.session_state.predictions_data)
                st.metric(
                    label="📊 Overall Stats",
                    value=f"{avg_prob:.3f}",
                    delta=f"{total_purchases} total purchases"
                )
            else:
                st.metric(label="📊 Overall Stats", value="0.000")

        st.markdown("---")

        # Enhanced charts row
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("📊 Probability Range Analysis")
            if st.session_state.predictions_data:
                # Create probability range data
                range_data = pd.DataFrame({
                    'Probability Range': ['High (>0.7)', 'Medium (0.3-0.7)', 'Low (<0.3)'],
                    'Total Predictions': [prob_ranges["High (>0.7)"], prob_ranges["Medium (0.3-0.7)"], prob_ranges["Low (<0.3)"]],
                    'Actual Purchases': [purchase_ranges["High (>0.7)"], purchase_ranges["Medium (0.3-0.7)"], purchase_ranges["Low (<0.3)"]]
                })

                fig = px.bar(
                    range_data,
                    x='Probability Range',
                    y=['Total Predictions', 'Actual Purchases'],
                    title="Predictions vs Actual Purchases by Probability Range",
                    barmode='group',
                    color_discrete_map={'Total Predictions': '#1f77b4', 'Actual Purchases': '#2ca02c'}
                )
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Waiting for data...")

        with col2:
            st.subheader("📈 Model Accuracy by Range")
            if st.session_state.predictions_data:
                # Calculate accuracy for each range
                accuracy_data = []
                for range_name, total in prob_ranges.items():
                    if total > 0:
                        purchases = purchase_ranges[range_name]
                        accuracy = (purchases / total) * 100
                        accuracy_data.append({
                            'Range': range_name,
                            'Accuracy': accuracy,
                            'Count': total
                        })

                if accuracy_data:
                    accuracy_df = pd.DataFrame(accuracy_data)
                    fig = px.bar(
                        accuracy_df,
                        x='Range',
                        y='Accuracy',
                        title="Model Accuracy by Probability Range",
                        color='Accuracy',
                        color_continuous_scale='RdYlGn'
                    )
                    fig.update_layout(
                        height=400,
                        yaxis_title="Accuracy (%)"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Calculating accuracy...")
            else:
                st.info("Waiting for prediction data...")

        with col3:
            st.subheader("🍰 Probability Distribution")
            if st.session_state.predictions_data:
                # Pie chart showing distribution of probability ranges
                pie_data = pd.DataFrame({
                    'Range': list(prob_ranges.keys()),
                    'Count': list(prob_ranges.values())
                })

                # Filter out zero values
                pie_data = pie_data[pie_data['Count'] > 0]

                if len(pie_data) > 0:
                    fig = px.pie(
                        pie_data,
                        values='Count',
                        names='Range',
                        title="Distribution of Prediction Ranges",
                        color_discrete_map={
                            'High (>0.7)': '#ff4444',
                            'Medium (0.3-0.7)': '#ffaa44',
                            'Low (<0.3)': '#4444ff'
                        }
                    )
                    fig.update_layout(height=400)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Calculating distribution...")
            else:
                st.info("Waiting for prediction data...")

        # Detailed tables
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📊 Recent High Probability Predictions")
            if st.session_state.predictions_data:
                # Show only high probability predictions (>0.7)
                high_prob_predictions = [p for p in st.session_state.predictions_data if p.get('conversion_probability', 0) > 0.7]

                if high_prob_predictions:
                    recent_high = high_prob_predictions[-10:]
                    display_data = []

                    for pred in recent_high:
                        purchase_status = "✅ Purchased" if pred.get('actual_conversion', 0) == 1 else "❌ No Purchase"
                        display_data.append({
                            'Session': pred['session_id'][:12] + '...',
                            'User ID': pred['user_id'],
                            'Probability': f"{pred['conversion_probability']:.3f}",
                            'Actual Outcome': purchase_status,
                            'Time': pred['timestamp'].strftime('%H:%M:%S')
                        })

                    display_df = pd.DataFrame(display_data)
                    st.dataframe(display_df, use_container_width=True)
                else:
                    st.info("No high probability predictions yet...")
            else:
                st.info("No predictions yet...")

        with col2:
            st.subheader("📈 Model Performance Summary")
            if st.session_state.predictions_data:
                # Summary statistics by probability range
                summary_data = []
                for range_name in prob_ranges.keys():
                    total = prob_ranges[range_name]
                    purchases = purchase_ranges[range_name]
                    conversion_rate = (purchases / total * 100) if total > 0 else 0

                    # Calculate expected vs actual for this range
                    if range_name == "High (>0.7)":
                        expected_msg = "Expected: High conversion"
                    elif range_name == "Medium (0.3-0.7)":
                        expected_msg = "Expected: Medium conversion"
                    else:
                        expected_msg = "Expected: Low conversion"

                    summary_data.append({
                        'Probability Range': range_name,
                        'Predictions': total,
                        'Actual Purchases': purchases,
                        'Conversion Rate': f"{conversion_rate:.1f}%",
                        'Performance': expected_msg
                    })

                summary_df = pd.DataFrame(summary_data)
                st.dataframe(summary_df, use_container_width=True)

                # Overall model performance
                total_predictions = len(st.session_state.predictions_data)
                total_actual_purchases = sum(p.get('actual_conversion', 0) for p in st.session_state.predictions_data)

                # Calculate correct predictions (both positive and negative)
                correct_predictions = 0
                for p in st.session_state.predictions_data:
                    probability = p.get('conversion_probability', 0)
                    actual = p.get('actual_conversion', 0)
                    predicted = 1 if probability > 0.5 else 0  # Using 0.5 threshold
                    if predicted == actual:
                        correct_predictions += 1

                overall_accuracy = (correct_predictions / total_predictions * 100) if total_predictions > 0 else 0
                conversion_rate = (total_actual_purchases / total_predictions * 100) if total_predictions > 0 else 0

                st.info(f"🎯 Model Accuracy: {overall_accuracy:.2f}% ({correct_predictions}/{total_predictions})")
                st.info(f"📊 Actual Conversion Rate: {conversion_rate:.2f}% ({total_actual_purchases}/{total_predictions})")
            else:
                st.info("No predictions yet...")

        # Real-time performance metrics
        st.subheader("📊 Real-time Performance Metrics")
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            if total_campaigns > 0:
                campaign_rate = total_campaigns / len(st.session_state.predictions_data) * 100
                st.metric("Campaign Trigger Rate", f"{campaign_rate:.1f}%")
            else:
                st.metric("Campaign Trigger Rate", "0.0%")

        with col2:
            if total_purchases > 0:
                avg_purchase = total_revenue / total_purchases
                st.metric("Avg Purchase Value", f"${avg_purchase:.2f}")
            else:
                st.metric("Avg Purchase Value", "$0.00")

        with col3:
            if st.session_state.purchases_data:
                avg_conversion_time = sum(p.get('conversion_time_seconds', 0) for p in st.session_state.purchases_data) / len(st.session_state.purchases_data)
                st.metric("Avg Conversion Time", f"{avg_conversion_time:.0f}s")
            else:
                st.metric("Avg Conversion Time", "N/A")

        with col4:
            high_value_purchases = sum(1 for p in st.session_state.purchases_data if p.get('amount', 0) > 200)
            st.metric("High Value Sales", high_value_purchases)

    # Auto refresh
    time.sleep(2)
    st.rerun()

if __name__ == "__main__":
    main()