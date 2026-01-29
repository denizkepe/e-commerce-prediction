#!/usr/bin/env python3

import os
import sys
from datetime import datetime
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import *
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio

class ECommerceEDA:
    def __init__(self, spark_session=None):
        if spark_session is None:
            self.spark = SparkSession.builder \
                .appName("ECommerceEDA") \
                .config("spark.sql.adaptive.enabled", "true") \
                .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
                .config("spark.driver.memory", "16g") \
                .config("spark.executor.memory", "16g") \
                .config("spark.driver.maxResultSize", "8g") \
                .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
                .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
                .config("spark.sql.adaptive.advisoryPartitionSizeInBytes", "128MB") \
                .config("spark.sql.adaptive.coalescePartitions.parallelismFirst", "false") \
                .getOrCreate()
        else:
            self.spark = spark_session

        # Set log level to reduce output
        self.spark.sparkContext.setLogLevel("ERROR")

        self.results = {}
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def load_data(self, file_path: str) -> DataFrame:
        """Load CSV data with proper schema"""
        print(f"Loading data from {file_path}...")

        schema = StructType([
            StructField("event_time", StringType(), True),
            StructField("event_type", StringType(), True),
            StructField("product_id", LongType(), True),
            StructField("category_id", LongType(), True),
            StructField("category_code", StringType(), True),
            StructField("brand", StringType(), True),
            StructField("price", DoubleType(), True),
            StructField("user_id", LongType(), True),
            StructField("user_session", StringType(), True)
        ])

        df = self.spark.read.csv(file_path, header=True, schema=schema)

        # Convert event_time to timestamp
        df = df.withColumn("event_time", F.to_timestamp("event_time", "yyyy-MM-dd HH:mm:ss 'UTC'"))
        df = df.withColumn("hour", F.hour("event_time"))
        df = df.withColumn("dayofweek", F.dayofweek("event_time"))
        df = df.withColumn("date", F.to_date("event_time"))

        return df

    def basic_statistics(self, df: DataFrame) -> dict:
        """Calculate basic statistics"""
        print("\n" + "="*50)
        print("BASIC STATISTICS")
        print("="*50)

        stats = {}

        # Row counts and unique values
        total_rows = df.count()
        unique_users = df.select("user_id").distinct().count()
        unique_sessions = df.select("user_session").distinct().count()
        unique_products = df.select("product_id").distinct().count()

        stats['total_rows'] = total_rows
        stats['unique_users'] = unique_users
        stats['unique_sessions'] = unique_sessions
        stats['unique_products'] = unique_products

        print(f"Total rows: {total_rows:,}")
        print(f"Unique users: {unique_users:,}")
        print(f"Unique sessions: {unique_sessions:,}")
        print(f"Unique products: {unique_products:,}")

        # Event type distribution
        print("\nEvent Type Distribution:")
        event_dist = df.groupBy("event_type").count().orderBy(F.desc("count")).collect()
        for row in event_dist:
            percentage = (row['count'] / total_rows) * 100
            print(f"  {row['event_type']}: {row['count']:,} ({percentage:.2f}%)")
            stats[f'event_{row["event_type"]}_count'] = row['count']
            stats[f'event_{row["event_type"]}_pct'] = percentage

        # Null value counts
        print("\nNull Value Counts:")
        null_counts = df.select([F.count(F.when(F.col(c).isNull(), c)).alias(c) for c in df.columns]).collect()[0]
        for col in df.columns:
            null_count = null_counts[col]
            null_pct = (null_count / total_rows) * 100
            print(f"  {col}: {null_count:,} ({null_pct:.2f}%)")
            stats[f'null_{col}'] = null_count
            stats[f'null_{col}_pct'] = null_pct

        # Price statistics
        print("\nPrice Statistics:")
        price_stats = df.select(
            F.min("price").alias("min_price"),
            F.max("price").alias("max_price"),
            F.mean("price").alias("mean_price"),
            F.expr("percentile_approx(price, 0.5)").alias("median_price"),
            F.stddev("price").alias("std_price")
        ).collect()[0]

        for stat_name, value in price_stats.asDict().items():
            if value is not None:
                print(f"  {stat_name}: ${value:.2f}")
                stats[stat_name] = value

        # Top brands and categories
        print("\nTop 10 Brands:")
        top_brands = df.filter(F.col("brand").isNotNull()) \
                      .groupBy("brand").count() \
                      .orderBy(F.desc("count")) \
                      .limit(10).collect()

        brand_list = []
        for i, row in enumerate(top_brands, 1):
            print(f"  {i}. {row['brand']}: {row['count']:,}")
            brand_list.append({'brand': row['brand'], 'count': row['count']})
        stats['top_brands'] = brand_list

        print("\nTop 10 Categories:")
        top_categories = df.filter(F.col("category_code").isNotNull()) \
                          .groupBy("category_code").count() \
                          .orderBy(F.desc("count")) \
                          .limit(10).collect()

        category_list = []
        for i, row in enumerate(top_categories, 1):
            print(f"  {i}. {row['category_code']}: {row['count']:,}")
            category_list.append({'category': row['category_code'], 'count': row['count']})
        stats['top_categories'] = category_list

        # Hourly distribution
        print("\nHourly Event Distribution:")
        hourly_dist = df.groupBy("hour").count().orderBy("hour").collect()
        for row in hourly_dist:
            percentage = (row['count'] / total_rows) * 100
            print(f"  Hour {row['hour']:2d}: {row['count']:,} ({percentage:.2f}%)")

        self.results['basic_statistics'] = stats
        return stats

    def data_quality_checks(self, df: DataFrame) -> dict:
        """Perform data quality checks"""
        print("\n" + "="*50)
        print("DATA QUALITY CHECKS")
        print("="*50)

        quality_stats = {}
        total_rows = df.count()

        # Duplicate rows check
        print("Checking for duplicate rows...")
        unique_rows = df.dropDuplicates().count()
        duplicates = total_rows - unique_rows
        quality_stats['duplicate_rows'] = duplicates
        quality_stats['duplicate_pct'] = (duplicates / total_rows) * 100
        print(f"Duplicate rows: {duplicates:,} ({quality_stats['duplicate_pct']:.2f}%)")

        # Invalid prices
        print("\nChecking invalid prices...")
        invalid_prices = df.filter(
            (F.col("price") <= 0) |
            (F.col("price") > 10000) |
            F.col("price").isNull()
        ).count()
        quality_stats['invalid_prices'] = invalid_prices
        quality_stats['invalid_prices_pct'] = (invalid_prices / total_rows) * 100
        print(f"Invalid prices (<=0, >10000, null): {invalid_prices:,} ({quality_stats['invalid_prices_pct']:.2f}%)")

        # Timestamp validation
        print("\nChecking timestamp format...")
        null_timestamps = df.filter(F.col("event_time").isNull()).count()
        quality_stats['invalid_timestamps'] = null_timestamps
        quality_stats['invalid_timestamps_pct'] = (null_timestamps / total_rows) * 100
        print(f"Invalid timestamps: {null_timestamps:,} ({quality_stats['invalid_timestamps_pct']:.2f}%)")

        # Session integrity check
        print("\nChecking session integrity...")
        session_user_conflicts = df.groupBy("user_session") \
                                  .agg(F.countDistinct("user_id").alias("unique_users")) \
                                  .filter(F.col("unique_users") > 1).count()
        quality_stats['session_conflicts'] = session_user_conflicts
        print(f"Sessions with multiple user_ids: {session_user_conflicts:,}")

        # Event sequence logic
        print("\nChecking event sequence logic...")

        # Users with purchase but no cart
        user_events = df.groupBy("user_id").agg(
            F.collect_set("event_type").alias("events")
        )

        purchase_no_cart = user_events.filter(
            F.array_contains(F.col("events"), "purchase") &
            ~F.array_contains(F.col("events"), "cart")
        ).count()

        quality_stats['purchase_without_cart'] = purchase_no_cart
        print(f"Users with purchase but no cart events: {purchase_no_cart:,}")

        self.results['data_quality'] = quality_stats
        return quality_stats

    def user_behavior_analysis(self, df: DataFrame) -> dict:
        """Analyze user behavior patterns"""
        print("\n" + "="*50)
        print("USER BEHAVIOR ANALYSIS")
        print("="*50)

        behavior_stats = {}

        # Events per user
        print("Calculating events per user...")
        user_events = df.groupBy("user_id").count().select("count").describe().collect()
        events_per_user = {row['summary']: float(row['count']) for row in user_events}
        behavior_stats['events_per_user'] = events_per_user

        for stat, value in events_per_user.items():
            print(f"  Events per user - {stat}: {value:.2f}")

        # Events per session
        print("\nCalculating events per session...")
        session_events = df.groupBy("user_session").count().select("count").describe().collect()
        events_per_session = {row['summary']: float(row['count']) for row in session_events}
        behavior_stats['events_per_session'] = events_per_session

        for stat, value in events_per_session.items():
            print(f"  Events per session - {stat}: {value:.2f}")

        # Session duration
        print("\nCalculating session durations...")
        session_duration = df.groupBy("user_session") \
                            .agg(
                                F.min("event_time").alias("start_time"),
                                F.max("event_time").alias("end_time")
                            ) \
                            .withColumn("duration_minutes",
                                       (F.col("end_time").cast("long") - F.col("start_time").cast("long")) / 60) \
                            .select("duration_minutes").describe().collect()

        session_durations = {row['summary']: float(row['duration_minutes']) if row['duration_minutes'] else 0 for row in session_duration}
        behavior_stats['session_duration_minutes'] = session_durations

        for stat, value in session_durations.items():
            print(f"  Session duration (minutes) - {stat}: {value:.2f}")

        # Conversion funnel
        print("\nCalculating conversion funnel...")
        total_users = df.select("user_id").distinct().count()

        funnel_data = df.groupBy("user_id") \
                       .agg(F.collect_set("event_type").alias("events")) \
                       .select(
                           F.sum(F.when(F.array_contains(F.col("events"), "view"), 1).otherwise(0)).alias("view_users"),
                           F.sum(F.when(F.array_contains(F.col("events"), "cart"), 1).otherwise(0)).alias("cart_users"),
                           F.sum(F.when(F.array_contains(F.col("events"), "purchase"), 1).otherwise(0)).alias("purchase_users")
                       ).collect()[0]

        view_users = funnel_data['view_users']
        cart_users = funnel_data['cart_users']
        purchase_users = funnel_data['purchase_users']

        view_to_cart = (cart_users / view_users * 100) if view_users > 0 else 0
        cart_to_purchase = (purchase_users / cart_users * 100) if cart_users > 0 else 0
        view_to_purchase = (purchase_users / view_users * 100) if view_users > 0 else 0

        print(f"  Users with views: {view_users:,}")
        print(f"  Users with cart: {cart_users:,}")
        print(f"  Users with purchase: {purchase_users:,}")
        print(f"  View → Cart conversion: {view_to_cart:.2f}%")
        print(f"  Cart → Purchase conversion: {cart_to_purchase:.2f}%")
        print(f"  Overall View → Purchase: {view_to_purchase:.2f}%")

        behavior_stats['conversion_funnel'] = {
            'view_users': view_users,
            'cart_users': cart_users,
            'purchase_users': purchase_users,
            'view_to_cart_pct': view_to_cart,
            'cart_to_purchase_pct': cart_to_purchase,
            'view_to_purchase_pct': view_to_purchase
        }

        # Cart abandonment
        cart_abandonment = 100 - cart_to_purchase
        behavior_stats['cart_abandonment_rate'] = cart_abandonment
        print(f"  Cart abandonment rate: {cart_abandonment:.2f}%")

        self.results['user_behavior'] = behavior_stats
        return behavior_stats

    def temporal_patterns_analysis(self, df: DataFrame) -> dict:
        """Analyze temporal patterns"""
        print("\n" + "="*50)
        print("TEMPORAL PATTERNS ANALYSIS")
        print("="*50)

        temporal_stats = {}

        # Daily event volume
        print("Analyzing daily event patterns...")
        daily_events = df.groupBy("date").count() \
                        .orderBy("date") \
                        .select("count").describe().collect()

        daily_stats = {}
        for row in daily_events:
            if row['count'] is not None:
                daily_stats[row['summary']] = float(row['count'])
            else:
                daily_stats[row['summary']] = 0.0

        temporal_stats['daily_events'] = daily_stats

        for stat, value in daily_stats.items():
            print(f"  Daily events - {stat}: {value:.0f}")

        # Hour of day distribution
        print("\nHour of day patterns:")
        hourly_events = df.groupBy("hour").count().orderBy("hour").collect()
        hourly_data = [(row['hour'], row['count']) for row in hourly_events]
        temporal_stats['hourly_distribution'] = hourly_data

        # Find peak hours
        max_hour_count = max(hourly_data, key=lambda x: x[1])
        min_hour_count = min(hourly_data, key=lambda x: x[1])

        print(f"  Peak hour: {max_hour_count[0]}:00 with {max_hour_count[1]:,} events")
        print(f"  Lowest hour: {min_hour_count[0]}:00 with {min_hour_count[1]:,} events")

        temporal_stats['peak_hour'] = max_hour_count[0]
        temporal_stats['lowest_hour'] = min_hour_count[0]

        # Day of week patterns
        print("\nDay of week patterns:")
        dow_events = df.groupBy("dayofweek").count().orderBy("dayofweek").collect()
        dow_data = []

        day_names = {1: 'Sunday', 2: 'Monday', 3: 'Tuesday', 4: 'Wednesday',
                    5: 'Thursday', 6: 'Friday', 7: 'Saturday'}

        for row in dow_events:
            day_name = day_names[row['dayofweek']]
            print(f"  {day_name}: {row['count']:,} events")
            dow_data.append({'day': day_name, 'dayofweek': row['dayofweek'], 'count': row['count']})

        temporal_stats['day_of_week_distribution'] = dow_data

        # Weekday vs Weekend
        weekday_events = sum(row['count'] for row in dow_events if row['dayofweek'] in [2,3,4,5,6])
        weekend_events = sum(row['count'] for row in dow_events if row['dayofweek'] in [1,7])
        total_events = weekday_events + weekend_events

        print(f"\nWeekday vs Weekend:")
        print(f"  Weekday events: {weekday_events:,} ({weekday_events/total_events*100:.1f}%)")
        print(f"  Weekend events: {weekend_events:,} ({weekend_events/total_events*100:.1f}%)")

        temporal_stats['weekday_events'] = weekday_events
        temporal_stats['weekend_events'] = weekend_events
        temporal_stats['weekday_pct'] = weekday_events/total_events*100
        temporal_stats['weekend_pct'] = weekend_events/total_events*100

        self.results['temporal_patterns'] = temporal_stats
        return temporal_stats

    def create_visualizations(self, df: DataFrame):
        """Create visualizations using Plotly"""
        print("\n" + "="*50)
        print("CREATING VISUALIZATIONS")
        print("="*50)

        # Create subplots
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=[
                'Event Type Distribution', 'Hourly Event Pattern',
                'Day of Week Distribution', 'Price Distribution',
                'Top 10 Brands', 'Conversion Funnel'
            ],
            specs=[[{"type": "pie"}, {"type": "xy"}],
                   [{"type": "xy"}, {"type": "histogram"}],
                   [{"type": "xy"}, {"type": "xy"}]]
        )

        # 1. Event Type Distribution (Pie Chart)
        event_types = df.groupBy("event_type").count().collect()
        event_labels = [row['event_type'] for row in event_types]
        event_values = [row['count'] for row in event_types]

        fig.add_trace(
            go.Pie(labels=event_labels, values=event_values, name="Event Types"),
            row=1, col=1
        )

        # 2. Hourly Pattern
        hourly_data = df.groupBy("hour").count().orderBy("hour").collect()
        hours = [row['hour'] for row in hourly_data]
        counts = [row['count'] for row in hourly_data]

        fig.add_trace(
            go.Scatter(x=hours, y=counts, mode='lines+markers', name="Hourly Events"),
            row=1, col=2
        )

        # 3. Day of Week
        dow_data = df.groupBy("dayofweek").count().orderBy("dayofweek").collect()
        day_names = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat']
        dow_counts = [row['count'] for row in dow_data]

        fig.add_trace(
            go.Bar(x=day_names, y=dow_counts, name="Day of Week"),
            row=2, col=1
        )

        # 4. Price Distribution (sample for visualization)
        price_sample = df.filter(F.col("price").isNotNull()) \
                        .sample(0.01, seed=42) \
                        .select("price").toPandas()

        fig.add_trace(
            go.Histogram(x=price_sample['price'], nbinsx=50, name="Price Distribution"),
            row=2, col=2
        )

        # 5. Top 10 Brands
        top_brands = df.filter(F.col("brand").isNotNull()) \
                      .groupBy("brand").count() \
                      .orderBy(F.desc("count")) \
                      .limit(10).collect()

        brand_names = [row['brand'] for row in top_brands]
        brand_counts = [row['count'] for row in top_brands]

        fig.add_trace(
            go.Bar(x=brand_counts, y=brand_names, orientation='h', name="Top Brands"),
            row=3, col=1
        )

        # 6. Conversion Funnel
        if 'user_behavior' in self.results:
            funnel = self.results['user_behavior']['conversion_funnel']
            funnel_stages = ['Views', 'Cart', 'Purchase']
            funnel_values = [funnel['view_users'], funnel['cart_users'], funnel['purchase_users']]

            fig.add_trace(
                go.Bar(x=funnel_stages, y=funnel_values, name="Conversion Funnel"),
                row=3, col=2
            )

        # Update layout
        fig.update_layout(
            height=1200,
            title_text="E-commerce Data Analysis Dashboard",
            showlegend=False
        )

        # Save as HTML
        output_file = f"results/eda_plots.html"
        fig.write_html(output_file)
        print(f"Visualizations saved to {output_file}")

    def save_results(self):
        """Save results to CSV"""
        print("\n" + "="*50)
        print("SAVING RESULTS")
        print("="*50)

        # Flatten results for CSV export
        flat_results = {}

        for category, data in self.results.items():
            if isinstance(data, dict):
                for key, value in data.items():
                    if isinstance(value, (int, float, str)):
                        flat_results[f"{category}_{key}"] = value
                    elif isinstance(value, list) and len(value) > 0:
                        if isinstance(value[0], dict):
                            flat_results[f"{category}_{key}_count"] = len(value)
                        else:
                            flat_results[f"{category}_{key}_first"] = str(value[0])

        # Create DataFrame and save
        results_df = pd.DataFrame([flat_results])
        output_file = f"results/eda_summary_{self.timestamp}.csv"
        results_df.to_csv(output_file, index=False)

        print(f"Summary results saved to {output_file}")

        # Also save detailed results as separate CSVs
        for category, data in self.results.items():
            if category == 'user_behavior' and 'conversion_funnel' in data:
                funnel_df = pd.DataFrame([data['conversion_funnel']])
                funnel_df.to_csv(f"results/conversion_funnel_{self.timestamp}.csv", index=False)

            elif category == 'temporal_patterns':
                if 'hourly_distribution' in data:
                    hourly_df = pd.DataFrame(data['hourly_distribution'], columns=['hour', 'count'])
                    hourly_df.to_csv(f"results/hourly_patterns_{self.timestamp}.csv", index=False)

                if 'day_of_week_distribution' in data:
                    dow_df = pd.DataFrame(data['day_of_week_distribution'])
                    dow_df.to_csv(f"results/day_of_week_patterns_{self.timestamp}.csv", index=False)

        print("Detailed results saved to individual CSV files")

    def run_full_analysis(self, file_path: str):
        """Run complete EDA analysis"""
        print("="*70)
        print("STARTING E-COMMERCE DATA ANALYSIS")
        print("="*70)
        print(f"Timestamp: {self.timestamp}")
        print(f"File: {file_path}")
        print("="*70)

        # Load data
        df = self.load_data(file_path)

        # Display file size info
        if file_path.endswith('.csv'):
            file_size = os.path.getsize(file_path)
            print(f"File size: {file_size/1024/1024/1024:.2f} GB")
            print("Processing full dataset (no sampling)")

        df = df.persist()  # Persist for multiple operations

        # Run all analyses
        self.basic_statistics(df)
        self.data_quality_checks(df)
        self.user_behavior_analysis(df)
        self.temporal_patterns_analysis(df)

        # Create visualizations
        self.create_visualizations(df)

        # Save results
        self.save_results()

        print("\n" + "="*70)
        print("ANALYSIS COMPLETED SUCCESSFULLY")
        print("="*70)
        print(f"Check 'results/' directory for output files")
        print("="*70)

        # Cleanup
        df.unpersist()

def main():
    """Main function to run EDA"""
    if len(sys.argv) != 2:
        print("Usage: python eda.py <csv_file_path>")
        print("Example: python eda.py ../mini/2019-Oct.csv")
        sys.exit(1)

    file_path = sys.argv[1]

    if not os.path.exists(file_path):
        print(f"Error: File {file_path} does not exist")
        sys.exit(1)

    # Initialize and run analysis
    eda = ECommerceEDA()
    try:
        eda.run_full_analysis(file_path)
    finally:
        eda.spark.stop()

if __name__ == "__main__":
    main()