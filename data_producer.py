#!/usr/bin/env python3

"""
Real Data Producer using Mart Data & Trained ML Model
===================================================

Bu script gerçek mart verilerini kullanarak:
- Trained ML model ile gerçek predictions yapar
- Gerçek user sessions'ları streaming simule eder
- Real-time campaign triggers & purchase tracking
"""

import json
import time
import random
import pandas as pd
import numpy as np
import pickle
import joblib
from datetime import datetime, timedelta
from kafka import KafkaProducer
import logging
import argparse
from collections import defaultdict
import os
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RealDataProducer:
    def __init__(self, events_per_second=2):
        """Initialize producer with real data and trained model"""
        self.events_per_second = events_per_second
        self.campaign_tracking = defaultdict(dict)

        # Load real data
        self.load_real_data()
        self.load_trained_model()

        # Initialize Kafka producer
        try:
            self.producer = KafkaProducer(
                bootstrap_servers=['localhost:9092'],
                value_serializer=lambda v: json.dumps(v).encode('utf-8'),
                key_serializer=lambda k: str(k).encode('utf-8')
            )
            logger.info("✅ Real data Kafka producer initialized")
            logger.info(f"🚀 Speed: {events_per_second} events/second")
            logger.info(f"📊 Loaded {len(self.real_sessions)} real sessions")
        except Exception as e:
            logger.error(f"❌ Failed to initialize producer: {e}")
            raise

    def load_real_data(self):
        """Load real processed session data"""
        try:
            # First try mini dataset - it's faster for demo
            logger.info("📂 Loading mini dataset for real-time demo...")
            self.load_mini_dataset()

        except Exception as e:
            logger.error(f"❌ Error loading real data: {e}")
            raise

    def load_mini_dataset(self):
        """Fallback: load mini dataset and create features"""
        try:
            mini_path = "mini/sample_10k.csv"
            if os.path.exists(mini_path):
                logger.info("📂 Loading mini dataset as fallback...")
                df = pd.read_csv(mini_path)

                # Create session features matching the trained model (25 features)
                session_features = []
                for session_id, group in df.groupby('user_session'):
                    purchases = group[group['event_type'] == 'purchase']
                    carts = group[group['event_type'] == 'cart']
                    views = group[group['event_type'] == 'view']

                    total_events = len(group)
                    purchase_count = len(purchases)
                    cart_count = len(carts)
                    view_count = len(views)

                    # Calculate session duration in minutes
                    session_start = pd.to_datetime(group['event_time']).min()
                    session_end = pd.to_datetime(group['event_time']).max()
                    session_duration_min = (session_end - session_start).total_seconds() / 60

                    # Calculate unique categories
                    unique_categories = group['category_code'].nunique()
                    unique_categories_detailed = unique_categories  # Same for mini dataset

                    # Time-based calculations (approximate for demo)
                    cart_to_purchase_time_sec = 30.0 if cart_count > 0 and purchase_count > 0 else 0.0
                    view_to_cart_time_sec = 15.0 if view_count > 0 and cart_count > 0 else 0.0

                    features = {
                        'user_session': session_id,
                        'user_id': group['user_id'].iloc[0],

                        # All 25 features in exact order expected by model
                        'purchase_rate': purchase_count / total_events if total_events > 0 else 0.0,
                        'cart_to_purchase_rate': purchase_count / cart_count if cart_count > 0 else 0.0,
                        'cart_to_purchase_time_sec': cart_to_purchase_time_sec,
                        'avg_cart_to_viewed_price_ratio': (carts['price'].mean() / views['price'].mean()) if len(views) > 0 and len(carts) > 0 else 0.0,
                        'cart_rate': cart_count / total_events if total_events > 0 else 0.0,
                        'cart_count': float(cart_count),
                        'total_events': float(total_events),
                        'session_duration_min': session_duration_min,
                        'view_to_cart_time_sec': view_to_cart_time_sec,
                        'view_to_cart_transitions': min(view_count, cart_count),  # Approximation
                        'product_exploration_rate': group['product_id'].nunique() / total_events if total_events > 0 else 0.0,
                        'avg_viewed_price': views['price'].mean() if len(views) > 0 else 0.0,
                        'long_session': 1.0 if session_duration_min > 30 else 0.0,
                        'cart_abandonment': 1.0 if cart_count > 0 and purchase_count == 0 else 0.0,
                        'multi_category_session': 1.0 if unique_categories > 1 else 0.0,
                        'session_intensity': total_events / max(session_duration_min, 1.0),
                        'category_exploration_rate': unique_categories / total_events if total_events > 0 else 0.0,
                        'unique_categories': float(unique_categories),
                        'unique_categories_detailed': float(unique_categories_detailed),
                        'high_engagement_session': 1.0 if total_events > 10 else 0.0,
                        'session_vs_user_avg_duration': 1.0,  # Simplified - would need user history
                        'has_appliances': 1.0 if any('appliance' in str(cat).lower() for cat in group['category_code'].dropna()) else 0.0,
                        'mid_range_product_view': 1.0 if any(50 <= price <= 500 for price in group['price']) else 0.0,
                        'behavioral_complexity': float(group['product_id'].nunique() + unique_categories),
                        'user_avg_session_duration': session_duration_min,  # Simplified - would need user history

                        # Label
                        'conversion_label': 1 if purchase_count > 0 else 0
                    }
                    session_features.append(features)

                self.real_sessions = pd.DataFrame(session_features)
                self.feature_columns = [col for col in self.real_sessions.columns
                                      if col not in ['conversion_label', 'user_session', 'user_id']]

                self.streaming_sessions = self.real_sessions.sample(
                    min(1000, len(self.real_sessions)),
                    random_state=42
                ).reset_index(drop=True)

                logger.info(f"✅ Created {len(self.real_sessions)} session features from mini dataset")

            else:
                raise FileNotFoundError("No data found")

        except Exception as e:
            logger.error(f"❌ Failed to load any real data: {e}")
            raise

    def load_trained_model(self):
        """Load trained ML model"""
        try:
            # Use specific trained model path
            model_path = "models/lr_baseline/baseline_lr_model_20260107_212714"

            if os.path.exists(model_path):
                logger.info(f"📂 Loading trained model from {model_path}")

                # Try to load PySpark MLlib model
                try:
                    from pyspark.sql import SparkSession
                    from pyspark.ml import PipelineModel
                    from pyspark.sql.types import StructType, StructField, DoubleType

                    # Initialize Spark session
                    spark = SparkSession.builder \
                        .appName("ModelLoading") \
                        .config("spark.ui.showConsoleProgress", "false") \
                        .config("spark.sql.adaptive.enabled", "false") \
                        .getOrCreate()

                    # Load PySpark pipeline model
                    self.pipeline_model = PipelineModel.load(model_path)
                    self.spark = spark
                    self.model_type = "pyspark"

                    logger.info(f"✅ Loaded PySpark MLlib model from {model_path}")
                    logger.info(f"🧠 Model stages: {[stage.__class__.__name__ for stage in self.pipeline_model.stages]}")

                    return

                except Exception as spark_error:
                    logger.warning(f"❌ PySpark model loading failed: {spark_error}")

                # Try MLflow fallback
                try:
                    import mlflow.pyfunc
                    self.model = mlflow.pyfunc.load_model(model_path)
                    self.model_type = "mlflow"
                    logger.info(f"✅ Loaded MLflow model from {model_path}")
                    return
                except Exception as mlflow_error:
                    logger.warning(f"❌ MLflow model loading failed: {mlflow_error}")

            # Fallback to simple model
            logger.info("🔄 Falling back to simple model training...")
            self.load_simple_model()

        except Exception as e:
            logger.error(f"❌ Error loading model: {e}")
            self.load_simple_model()

    def load_simple_model(self):
        """Load or create a simple logistic regression model"""
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler

            # Create a simple model based on the features
            if hasattr(self, 'real_sessions') and len(self.real_sessions) > 0:
                X = self.real_sessions[self.feature_columns].fillna(0)
                y = self.real_sessions['conversion_label']

                # Simple model training
                self.scaler = StandardScaler()
                X_scaled = self.scaler.fit_transform(X)

                self.model = LogisticRegression(random_state=42, max_iter=1000)
                self.model.fit(X_scaled, y)
                self.model_type = "sklearn"

                logger.info("✅ Created and trained simple LogisticRegression model")
            else:
                # Create dummy model
                self.create_dummy_model()

        except Exception as e:
            logger.error(f"❌ Error creating simple model: {e}")
            self.create_dummy_model()

    def create_dummy_model(self):
        """Create a dummy model for demo purposes"""
        class DummyModel:
            def predict_proba(self, X):
                # Return random probabilities based on some features
                probs = np.random.beta(2, 5, len(X))  # Skewed toward lower probabilities
                return np.column_stack([1-probs, probs])

        self.model = DummyModel()
        self.model_type = "dummy"
        self.scaler = None
        logger.info("⚠️ Using dummy model for predictions")

    def get_next_session(self):
        """Get next real session data for prediction"""
        if not hasattr(self, 'session_index'):
            self.session_index = 0

        if self.session_index >= len(self.streaming_sessions):
            self.session_index = 0  # Loop back to beginning

        session = self.streaming_sessions.iloc[self.session_index].copy()
        self.session_index += 1

        return session

    def make_real_prediction(self, session_data):
        """Make prediction using trained model with real session data"""
        try:
            if self.model_type == "pyspark":
                # PySpark MLlib model prediction
                from pyspark.sql import Row
                from pyspark.sql.types import StructType, StructField, DoubleType

                # Exact feature order expected by the trained model
                model_feature_order = [
                    'purchase_rate', 'cart_to_purchase_rate', 'cart_to_purchase_time_sec',
                    'avg_cart_to_viewed_price_ratio', 'cart_rate', 'cart_count', 'total_events',
                    'session_duration_min', 'view_to_cart_time_sec', 'view_to_cart_transitions',
                    'product_exploration_rate', 'avg_viewed_price', 'long_session',
                    'cart_abandonment', 'multi_category_session', 'session_intensity',
                    'category_exploration_rate', 'unique_categories', 'unique_categories_detailed',
                    'high_engagement_session', 'session_vs_user_avg_duration', 'has_appliances',
                    'mid_range_product_view', 'behavioral_complexity', 'user_avg_session_duration'
                ]

                # Convert session data to Spark DataFrame format in correct order
                feature_values = []
                for col in model_feature_order:
                    value = float(session_data.get(col, 0))
                    feature_values.append(value)

                # Create Spark DataFrame with single row
                schema = StructType([StructField(col, DoubleType(), True) for col in model_feature_order])
                row = Row(*feature_values)
                spark_df = self.spark.createDataFrame([row], schema=schema)

                # Make prediction using PySpark pipeline
                prediction_df = self.pipeline_model.transform(spark_df)

                # Extract probability from prediction result
                prediction_result = prediction_df.select("probability").collect()
                if prediction_result:
                    probability_vector = prediction_result[0]["probability"]
                    # Get probability of positive class (index 1)
                    prediction_proba = float(probability_vector[1])
                else:
                    prediction_proba = 0.0

                logger.debug(f"🧠 PySpark prediction: {prediction_proba:.3f}")
                return prediction_proba

            elif self.model_type == "mlflow":
                # MLflow model prediction
                pred_df = pd.DataFrame([session_data[self.feature_columns]])
                prediction_proba = self.model.predict(pred_df)[0]

            elif self.model_type == "sklearn":
                # Sklearn model prediction
                features = session_data[self.feature_columns].values.reshape(1, -1)
                if self.scaler:
                    features_scaled = self.scaler.transform(features)
                else:
                    features_scaled = features
                prediction_proba = self.model.predict_proba(features_scaled)[0][1]

            else:
                # Dummy model prediction
                features = session_data[self.feature_columns].values.reshape(1, -1)
                prediction_proba = self.model.predict_proba(features)[0][1]

            return float(prediction_proba)

        except Exception as e:
            logger.error(f"❌ Prediction error ({self.model_type}): {e}")
            # Fallback to random prediction
            return random.uniform(0.1, 0.9)

    def create_prediction_message(self, session_data, prediction_probability):
        """Create prediction message from real session data"""
        prediction = {
            'session_id': str(session_data.get('user_session', f"session_{int(time.time())}")),
            'user_id': str(session_data.get('user_id', f"user_{random.randint(100, 999)}")),
            'prediction_timestamp': datetime.now().isoformat(),
            'conversion_probability': round(float(prediction_probability), 3),
            'risk_level': self.get_risk_level(prediction_probability),
            'model_features': {
                'purchase_count': int(session_data.get('purchase_count', 0)),
                'purchase_rate': float(session_data.get('purchase_rate', 0)),
                'avg_purchase_value': float(session_data.get('avg_purchase_value', 0)),
                'total_purchased_price': float(session_data.get('total_purchased_price', 0)),
                'unique_products': int(session_data.get('unique_products', 0)),
                'avg_price': float(session_data.get('avg_price', 0))
            },
            'actual_conversion': int(session_data.get('conversion_label', 0))  # Ground truth
        }
        return prediction

    def get_risk_level(self, probability):
        """Get risk level based on probability"""
        if probability > 0.7:
            return "HIGH"
        elif probability > 0.4:
            return "MEDIUM"
        else:
            return "LOW"

    def generate_campaign_trigger(self, prediction):
        """Generate campaign trigger based on prediction"""
        if prediction['conversion_probability'] > 0.7:
            campaign_id = f"camp_{int(time.time())}_{random.randint(100, 999)}"

            # More realistic campaign actions based on features
            features = prediction['model_features']
            action_weights = {
                'DISCOUNT_20_PERCENT': 0.3,
                'FREE_SHIPPING': 0.2,
                'PRODUCT_RECOMMENDATION': 0.25,
                'EXIT_INTENT_POPUP': 0.15,
                'RETARGETING_AD': 0.1
            }

            # Adjust weights based on user behavior
            if features['avg_price'] > 200:
                action_weights['FREE_SHIPPING'] += 0.2
            if features.get('cart_count', 0) > 2:
                action_weights['DISCOUNT_20_PERCENT'] += 0.2
            if features['unique_products'] > 5:
                action_weights['PRODUCT_RECOMMENDATION'] += 0.15

            # Normalize weights
            total_weight = sum(action_weights.values())
            action_weights = {k: v/total_weight for k, v in action_weights.items()}

            # Select action
            actions = list(action_weights.keys())
            weights = list(action_weights.values())
            selected_action = np.random.choice(actions, p=weights)

            campaign = {
                'campaign_id': campaign_id,
                'user_id': prediction['user_id'],
                'session_id': prediction['session_id'],
                'trigger_timestamp': datetime.now().isoformat(),
                'action_type': selected_action,
                'prediction_probability': prediction['conversion_probability'],
                'priority': 'HIGH' if prediction['conversion_probability'] > 0.8 else 'MEDIUM',
                'expected_revenue': round(features['avg_price'] * 1.2, 2),
                'user_features': features
            }

            # Track campaign for future purchase simulation
            self.campaign_tracking[campaign_id] = {
                'user_id': prediction['user_id'],
                'trigger_time': datetime.now(),
                'action_type': campaign['action_type'],
                'prediction_probability': prediction['conversion_probability'],
                'expected_revenue': campaign['expected_revenue'],
                'actual_conversion': prediction.get('actual_conversion', 0)
            }

            return campaign
        return None

    def simulate_purchase_outcomes(self):
        """Simulate realistic purchase outcomes"""
        current_time = datetime.now()
        purchases_generated = []

        campaigns_to_check = []
        for campaign_id, info in self.campaign_tracking.items():
            time_diff = (current_time - info['trigger_time']).total_seconds()
            if 30 <= time_diff <= 300:  # Between 30 seconds and 5 minutes
                campaigns_to_check.append((campaign_id, info))

        for campaign_id, info in campaigns_to_check:
            # Use more realistic conversion based on original prediction + campaign boost
            base_prob = info['prediction_probability']

            # Campaign effectiveness varies by type
            campaign_boost = {
                'DISCOUNT_20_PERCENT': 0.4,
                'FREE_SHIPPING': 0.3,
                'PRODUCT_RECOMMENDATION': 0.2,
                'EXIT_INTENT_POPUP': 0.25,
                'RETARGETING_AD': 0.15
            }

            boost = campaign_boost.get(info['action_type'], 0.2)
            purchase_probability = min(0.95, base_prob + boost)

            # If we have actual conversion data, use it with some probability
            if info.get('actual_conversion', 0) == 1:
                purchase_probability = min(0.9, purchase_probability + 0.2)

            if random.random() < purchase_probability:
                purchase = {
                    'purchase_id': f"purchase_{int(time.time())}_{random.randint(100, 999)}",
                    'campaign_id': campaign_id,
                    'user_id': info['user_id'],
                    'purchase_timestamp': datetime.now().isoformat(),
                    'amount': info['expected_revenue'] * random.uniform(0.8, 1.2),
                    'action_type': info['action_type'],
                    'conversion_time_seconds': int((current_time - info['trigger_time']).total_seconds()),
                    'was_actual_converter': info.get('actual_conversion', 0)
                }
                purchases_generated.append(purchase)
                del self.campaign_tracking[campaign_id]

        return purchases_generated

    def run_demo(self, duration_minutes=10):
        """Run real data demo"""
        logger.info(f"🚀 Starting REAL DATA streaming demo for {duration_minutes} minutes...")
        logger.info(f"⚡ Speed: {self.events_per_second} events/second")
        logger.info(f"🧠 Model type: {self.model_type}")

        end_time = time.time() + (duration_minutes * 60)
        predictions_sent = 0
        campaigns_sent = 0
        purchases_sent = 0

        # Create topics if needed
        self.create_topics()

        try:
            while time.time() < end_time:
                batch_start = time.time()

                # Get real session data
                session_data = self.get_next_session()

                # Make real ML prediction
                prediction_proba = self.make_real_prediction(session_data)
                prediction = self.create_prediction_message(session_data, prediction_proba)

                # Send to predictions topic
                self.producer.send(
                    'purchase-predictions',
                    key=prediction['session_id'],
                    value=prediction
                )
                predictions_sent += 1

                logger.info(f"📊 Real Prediction: {prediction['session_id'][:12]}... "
                           f"(p={prediction['conversion_probability']}) "
                           f"[GT: {prediction['actual_conversion']}]")

                # Generate campaign if high probability
                campaign = self.generate_campaign_trigger(prediction)
                if campaign:
                    self.producer.send(
                        'campaign-triggers',
                        key=campaign['campaign_id'],
                        value=campaign
                    )
                    campaigns_sent += 1
                    logger.info(f"🎯 Campaign: {campaign['action_type']} → {campaign['user_id']}")

                # Simulate purchase outcomes
                purchases = self.simulate_purchase_outcomes()
                for purchase in purchases:
                    self.producer.send(
                        'purchase-conversions',
                        key=purchase['purchase_id'],
                        value=purchase
                    )
                    purchases_sent += 1
                    actual_flag = "✅" if purchase.get('was_actual_converter') else "🔮"
                    logger.info(f"💰 Purchase {actual_flag}: {purchase['user_id']} → "
                               f"${purchase['amount']:.2f} from {purchase['action_type']}")

                # Flush messages
                self.producer.flush()

                # Rate limiting
                elapsed = time.time() - batch_start
                sleep_time = max(0, (1.0 / self.events_per_second) - elapsed)
                if sleep_time > 0:
                    time.sleep(sleep_time)

        except KeyboardInterrupt:
            logger.info("⏹️ Real data demo stopped by user")

        finally:
            self.producer.close()

            # Clean up Spark session if used
            if hasattr(self, 'spark') and self.spark:
                try:
                    self.spark.stop()
                    logger.info("🔄 Spark session stopped")
                except:
                    pass

            conversion_rate = (purchases_sent / campaigns_sent * 100) if campaigns_sent > 0 else 0
            logger.info(f"✅ REAL DATA demo completed!")
            logger.info(f"📊 Predictions: {predictions_sent}")
            logger.info(f"🎯 Campaigns: {campaigns_sent}")
            logger.info(f"💰 Purchases: {purchases_sent}")
            logger.info(f"📈 Conversion Rate: {conversion_rate:.1f}%")
            logger.info(f"🧠 Using {self.model_type} model with real mart data")

    def create_topics(self):
        """Create Kafka topics if they don't exist"""
        try:
            from kafka.admin import KafkaAdminClient, NewTopic
            admin_client = KafkaAdminClient(bootstrap_servers=['localhost:9092'])
            topic_list = [
                NewTopic(name="purchase-conversions", num_partitions=1, replication_factor=1)
            ]
            try:
                admin_client.create_topics(new_topics=topic_list, validate_only=False)
                logger.info("📝 Created purchase-conversions topic")
            except:
                pass  # Topic already exists
        except:
            pass

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Real Data Producer")
    parser.add_argument("--duration", type=int, default=10,
                       help="Demo duration in minutes (default: 10)")
    parser.add_argument("--speed", type=float, default=2.0,
                       help="Events per second (default: 2.0)")

    args = parser.parse_args()

    try:
        producer = RealDataProducer(events_per_second=args.speed)
        producer.run_demo(duration_minutes=args.duration)
    except Exception as e:
        logger.error(f"❌ Real data demo failed: {e}")

if __name__ == "__main__":
    main()