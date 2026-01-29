#!/bin/bash

# BDA Dashboard Launch Script - HAFTA 6
# Streamlit dashboard'u ve campaign service'i başlatır

echo "🚀 Starting BDA Dashboard & Campaign Service..."
echo "=================================================="

# Check if Streamlit is installed
if ! command -v streamlit &> /dev/null; then
    echo "❌ Streamlit not found. Installing requirements..."
    pip install -r requirements_dashboard.txt
fi

# Check if Kafka is running
echo "🔍 Checking Kafka connection..."
if ! nc -z localhost 9092; then
    echo "⚠️  Kafka not running on localhost:9092"
    echo "   Start Kafka first: docker-compose up -d kafka"
    echo "   Or check your Kafka configuration"
    exit 1
fi

echo "✅ Kafka is running"

# Start campaign service in background
echo "🎯 Starting Campaign Service..."
python src/streaming/campaign_service.py &
CAMPAIGN_PID=$!
echo "✅ Campaign Service started (PID: $CAMPAIGN_PID)"

# Wait a moment for service to initialize
sleep 2

# Start Streamlit dashboard
echo "📊 Starting Streamlit Dashboard..."
echo "   Dashboard will be available at: http://localhost:8501"
echo "   Press Ctrl+C to stop both services"

# Function to cleanup on exit
cleanup() {
    echo "🛑 Stopping services..."
    kill $CAMPAIGN_PID 2>/dev/null
    echo "✅ Services stopped"
}

# Set trap for cleanup
trap cleanup EXIT

# Start Streamlit (this will run in foreground)
streamlit run src/dashboard/app.py

# Cleanup will be called automatically when Streamlit exits