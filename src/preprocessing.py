#!/usr/bin/env python3

import os
import sys
from datetime import datetime
from pyspark.sql import SparkSession, DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql.types import *
import json

class ECommercePreprocessor:
    def __init__(self, spark_session=None):
        if spark_session is None:
            self.spark = SparkSession.builder \
                .appName("ECommercePreprocessing") \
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

        self.spark.sparkContext.setLogLevel("ERROR")
        self.schema_version = "1.0"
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

        # Display file size info
        if file_path.endswith('.csv'):
            file_size = os.path.getsize(file_path)
            print(f"File size: {file_size/1024/1024/1024:.2f} GB")

        return df

    def clean_data(self, df: DataFrame) -> DataFrame:
        """Clean and standardize the data"""
        print("\n🧹 Cleaning data...")

        initial_count = df.count()
        print(f"Initial row count: {initial_count:,}")

        # Parse event_time to timestamp
        df = df.withColumn("event_time", F.to_timestamp("event_time", "yyyy-MM-dd HH:mm:ss 'UTC'"))

        # Handle nulls
        df = df.withColumn("category_code",
                          F.when(F.col("category_code").isNull(), "unknown")
                          .otherwise(F.col("category_code")))

        df = df.withColumn("brand",
                          F.when(F.col("brand").isNull(), "unknown")
                          .otherwise(F.col("brand")))

        # Lowercase brand and category_code for consistency
        df = df.withColumn("brand", F.lower(F.col("brand")))
        df = df.withColumn("category_code", F.lower(F.col("category_code")))

        # Remove negative or zero prices
        df = df.filter(F.col("price") > 0)

        # Remove duplicate rows
        df = df.dropDuplicates()

        final_count = df.count()
        removed = initial_count - final_count
        print(f"Cleaned row count: {final_count:,}")
        print(f"Removed rows: {removed:,} ({removed/initial_count*100:.2f}%)")

        return df

    def add_temporal_features(self, df: DataFrame) -> DataFrame:
        """Add temporal features"""
        print("\n⏰ Adding temporal features...")

        df = df.withColumn("hour", F.hour("event_time")) \
               .withColumn("day_of_week", F.dayofweek("event_time")) \
               .withColumn("day_of_month", F.dayofmonth("event_time")) \
               .withColumn("month", F.month("event_time")) \
               .withColumn("date", F.to_date("event_time"))

        # is_weekend (Saturday=7, Sunday=1)
        df = df.withColumn("is_weekend",
                          F.when(F.col("day_of_week").isin([1, 7]), True).otherwise(False))

        # time_period
        df = df.withColumn("time_period",
                          F.when(F.col("hour").between(6, 11), "morning")
                           .when(F.col("hour").between(12, 17), "afternoon")
                           .when(F.col("hour").between(18, 22), "evening")
                           .otherwise("night"))

        print("✅ Temporal features added: hour, day_of_week, day_of_month, is_weekend, time_period")
        return df

    def add_session_features(self, df: DataFrame) -> DataFrame:
        """Add session-level behavioral features"""
        print("\n👥 Adding session features...")

        # Window for session-level aggregations
        session_window = Window.partitionBy("user_session")

        # Session event counts
        df = df.withColumn("session_event_count", F.count("*").over(session_window))

        # Event type counts per session
        df = df.withColumn("session_view_count",
                          F.sum(F.when(F.col("event_type") == "view", 1).otherwise(0)).over(session_window))

        df = df.withColumn("session_cart_count",
                          F.sum(F.when(F.col("event_type") == "cart", 1).otherwise(0)).over(session_window))

        df = df.withColumn("session_remove_count",
                          F.sum(F.when(F.col("event_type") == "remove_from_cart", 1).otherwise(0)).over(session_window))

        df = df.withColumn("session_purchase_count",
                          F.sum(F.when(F.col("event_type") == "purchase", 1).otherwise(0)).over(session_window))

        # Unique products per session
        df = df.withColumn("session_unique_product_count",
                          F.size(F.collect_set("product_id").over(session_window)))

        # Session duration
        df = df.withColumn("session_start_time", F.min("event_time").over(session_window))
        df = df.withColumn("session_end_time", F.max("event_time").over(session_window))
        df = df.withColumn("session_duration_sec",
                          (F.col("session_end_time").cast("long") - F.col("session_start_time").cast("long")))

        # Ratios (handle division by zero)
        df = df.withColumn("view_to_cart_ratio",
                          F.when(F.col("session_view_count") > 0,
                                F.col("session_cart_count") / F.col("session_view_count"))
                          .otherwise(0.0))

        df = df.withColumn("cart_to_purchase_ratio",
                          F.when(F.col("session_cart_count") > 0,
                                F.col("session_purchase_count") / F.col("session_cart_count"))
                          .otherwise(0.0))

        # Cart abandonment flag
        df = df.withColumn("cart_abandonment_flag",
                          F.when((F.col("session_cart_count") > 0) & (F.col("session_purchase_count") == 0), True)
                          .otherwise(False))

        print("✅ Session features added: counts, ratios, duration, abandonment flags")
        return df

    def add_recency_features(self, df: DataFrame) -> DataFrame:
        """Add recency and velocity features"""
        print("\n🕐 Adding recency and velocity features...")

        # Window for user-level time-ordered operations
        user_time_window = Window.partitionBy("user_id").orderBy("event_time")

        # Time since last event
        df = df.withColumn("prev_event_time", F.lag("event_time", 1).over(user_time_window))
        df = df.withColumn("time_since_last_event",
                          F.when(F.col("prev_event_time").isNotNull(),
                                (F.col("event_time").cast("long") - F.col("prev_event_time").cast("long")))
                          .otherwise(0))

        # Time since last specific event types
        user_view_window = Window.partitionBy("user_id").orderBy("event_time") \
                          .rowsBetween(Window.unboundedPreceding, Window.currentRow)

        df = df.withColumn("last_view_time",
                          F.last(F.when(F.col("event_type") == "view", F.col("event_time")), True)
                          .over(user_view_window))

        df = df.withColumn("last_cart_time",
                          F.last(F.when(F.col("event_type") == "cart", F.col("event_time")), True)
                          .over(user_view_window))

        df = df.withColumn("time_since_last_view",
                          F.when(F.col("last_view_time").isNotNull(),
                                (F.col("event_time").cast("long") - F.col("last_view_time").cast("long")))
                          .otherwise(0))

        df = df.withColumn("time_since_last_cart",
                          F.when(F.col("last_cart_time").isNotNull(),
                                (F.col("event_time").cast("long") - F.col("last_cart_time").cast("long")))
                          .otherwise(0))

        # Events in recent time windows (using row-based windows instead of range)
        df = df.withColumn("event_timestamp", F.col("event_time").cast("long"))

        # Events in last 5 minutes using row-based window (approximate)
        recent_events_window = Window.partitionBy("user_id") \
                              .orderBy("event_time") \
                              .rowsBetween(-10, 0)

        df = df.withColumn("events_last_5min",
                          F.count("*").over(recent_events_window) - 1)  # Subtract current event

        # Cart events in last 10 minutes using row-based window (approximate)
        recent_cart_window = Window.partitionBy("user_id") \
                            .orderBy("event_time") \
                            .rowsBetween(-20, 0)

        df = df.withColumn("cart_events_last_10min",
                          F.sum(F.when(F.col("event_type") == "cart", 1).otherwise(0))
                          .over(recent_cart_window))

        print("✅ Recency features added: time_since_last_event, events_last_5min, cart_events_last_10min")
        return df

    def add_user_history_features(self, df: DataFrame) -> DataFrame:
        """Add user-level historical aggregates"""
        print("\n📊 Adding user history features...")

        # User-level window for all historical data
        user_window = Window.partitionBy("user_id")

        # Count distinct sessions per user
        df = df.withColumn("user_total_sessions",
                          F.size(F.collect_set("user_session").over(user_window)))

        # Average session duration (calculate at session level first)
        session_duration_per_user = df.select("user_id", "user_session", "session_duration_sec") \
                                     .distinct() \
                                     .groupBy("user_id") \
                                     .agg(F.avg("session_duration_sec").alias("user_avg_session_duration"))

        df = df.join(session_duration_per_user, on="user_id", how="left")

        # User purchase rate
        df = df.withColumn("user_total_events", F.count("*").over(user_window))
        df = df.withColumn("user_purchase_events",
                          F.sum(F.when(F.col("event_type") == "purchase", 1).otherwise(0)).over(user_window))
        df = df.withColumn("user_purchase_rate",
                          F.when(F.col("user_total_events") > 0,
                                F.col("user_purchase_events") / F.col("user_total_events"))
                          .otherwise(0.0))

        # User cart abandonment rate (session-based)
        user_cart_abandonment = df.select("user_id", "user_session", "cart_abandonment_flag", "session_cart_count") \
                               .distinct() \
                               .filter(F.col("session_cart_count") > 0) \
                               .groupBy("user_id") \
                               .agg(F.avg(F.col("cart_abandonment_flag").cast("int")).alias("user_cart_abandonment_rate"))

        df = df.join(user_cart_abandonment, on="user_id", how="left")
        df = df.withColumn("user_cart_abandonment_rate", F.coalesce(F.col("user_cart_abandonment_rate"), F.lit(0.0)))

        # User average viewed price
        df = df.withColumn("user_avg_viewed_price",
                          F.avg(F.when(F.col("event_type") == "view", F.col("price"))).over(user_window))

        print("✅ User history features added: sessions, purchase_rate, cart_abandonment_rate, avg_price")
        return df

    def add_product_price_features(self, df: DataFrame) -> DataFrame:
        """Add product, price and category context features"""
        print("\n💰 Adding product price features...")

        # Category-level price statistics
        category_stats = df.groupBy("category_code") \
                          .agg(F.avg("price").alias("category_avg_price"),
                              F.stddev("price").alias("category_std_price"),
                              F.expr("percentile_approx(price, 0.8)").alias("category_80th_percentile"))

        df = df.join(category_stats, on="category_code", how="left")

        # Price relative to category average
        df = df.withColumn("price_relative_to_category_avg",
                          F.when(F.col("category_avg_price") > 0,
                                F.col("price") / F.col("category_avg_price"))
                          .otherwise(1.0))

        # Price relative to user average
        df = df.withColumn("price_relative_to_user_avg",
                          F.when(F.col("user_avg_viewed_price") > 0,
                                F.col("price") / F.col("user_avg_viewed_price"))
                          .otherwise(1.0))

        # High price item flag (above 80th percentile in category)
        df = df.withColumn("is_high_price_item",
                          F.when(F.col("price") >= F.col("category_80th_percentile"), True)
                          .otherwise(False))

        # Product popularity score (views in recent data)
        product_popularity = df.filter(F.col("event_type") == "view") \
                            .groupBy("product_id") \
                            .agg(F.count("*").alias("product_view_count"))

        # Add rank for popularity score
        product_popularity = product_popularity.withColumn("product_popularity_score",
                                                          F.percent_rank().over(Window.orderBy("product_view_count")))

        df = df.join(product_popularity.select("product_id", "product_popularity_score"),
                    on="product_id", how="left")
        df = df.withColumn("product_popularity_score", F.coalesce(F.col("product_popularity_score"), F.lit(0.0)))

        # Brand popularity score
        brand_popularity = df.filter(F.col("event_type") == "view") \
                          .groupBy("brand") \
                          .agg(F.count("*").alias("brand_view_count"))

        brand_popularity = brand_popularity.withColumn("brand_popularity_score",
                                                      F.percent_rank().over(Window.orderBy("brand_view_count")))

        df = df.join(brand_popularity.select("brand", "brand_popularity_score"),
                    on="brand", how="left")
        df = df.withColumn("brand_popularity_score", F.coalesce(F.col("brand_popularity_score"), F.lit(0.0)))

        print("✅ Product price features added: relative prices, popularity scores, high_price_item flag")
        return df

    def add_sequence_features(self, df: DataFrame) -> DataFrame:
        """Add sequence and pattern-based features"""
        print("\n🔄 Adding sequence pattern features...")

        # Window for session-level sequence analysis
        session_time_window = Window.partitionBy("user_session").orderBy("event_time")

        # Add sequence number within session
        df = df.withColumn("event_sequence_in_session", F.row_number().over(session_time_window))

        # Check for view after cart (same product)
        df = df.withColumn("prev_event_type", F.lag("event_type", 1).over(session_time_window))
        df = df.withColumn("prev_product_id", F.lag("product_id", 1).over(session_time_window))

        df = df.withColumn("has_view_after_cart",
                          F.when((F.col("event_type") == "view") &
                                (F.col("prev_event_type") == "cart") &
                                (F.col("product_id") == F.col("prev_product_id")), True)
                          .otherwise(False))

        # Cart then remove flag (same product)
        df = df.withColumn("cart_then_remove_flag",
                          F.when((F.col("event_type") == "remove_from_cart") &
                                (F.col("prev_event_type") == "cart") &
                                (F.col("product_id") == F.col("prev_product_id")), True)
                          .otherwise(False))

        # Repeated view same product flag (within session)
        product_view_count_in_session = Window.partitionBy("user_session", "product_id") \
                                             .orderBy("event_time") \
                                             .rowsBetween(Window.unboundedPreceding, Window.currentRow)

        df = df.withColumn("product_views_in_session_so_far",
                          F.sum(F.when(F.col("event_type") == "view", 1).otherwise(0))
                          .over(product_view_count_in_session))

        df = df.withColumn("repeated_view_same_product_flag",
                          F.when((F.col("event_type") == "view") &
                                (F.col("product_views_in_session_so_far") > 1), True)
                          .otherwise(False))

        # Repeated view same category flag
        category_view_count_in_session = Window.partitionBy("user_session", "category_code") \
                                              .orderBy("event_time") \
                                              .rowsBetween(Window.unboundedPreceding, Window.currentRow)

        df = df.withColumn("category_views_in_session_so_far",
                          F.sum(F.when(F.col("event_type") == "view", 1).otherwise(0))
                          .over(category_view_count_in_session))

        df = df.withColumn("repeated_view_same_category_flag",
                          F.when((F.col("event_type") == "view") &
                                (F.col("category_views_in_session_so_far") > 3), True)
                          .otherwise(False))

        print("✅ Sequence features added: view_after_cart, cart_then_remove, repeated_views")
        return df

    def add_quality_flags(self, df: DataFrame) -> DataFrame:
        """Add data quality and noise flags"""
        print("\n🚩 Adding data quality flags...")

        # Missing data flags
        df = df.withColumn("missing_brand_flag", F.col("brand") == "unknown")
        df = df.withColumn("missing_category_flag", F.col("category_code") == "unknown")

        # Short session flag (less than 2 minutes)
        df = df.withColumn("short_session_flag", F.col("session_duration_sec") < 120)

        # Price outlier flag (using IQR method per category)
        category_price_stats = df.groupBy("category_code") \
                              .agg(F.expr("percentile_approx(price, 0.25)").alias("q1"),
                                   F.expr("percentile_approx(price, 0.75)").alias("q3"))

        category_price_stats = category_price_stats.withColumn("iqr", F.col("q3") - F.col("q1"))
        category_price_stats = category_price_stats.withColumn("lower_bound", F.col("q1") - 1.5 * F.col("iqr"))
        category_price_stats = category_price_stats.withColumn("upper_bound", F.col("q3") + 1.5 * F.col("iqr"))

        df = df.join(category_price_stats.select("category_code", "lower_bound", "upper_bound"),
                    on="category_code", how="left")

        df = df.withColumn("price_outlier_flag",
                          (F.col("price") < F.col("lower_bound")) | (F.col("price") > F.col("upper_bound")))

        print("✅ Quality flags added: missing_brand, missing_category, short_session, price_outlier")
        return df

    def validate_processed_data(self, df: DataFrame) -> DataFrame:
        """Validate the processed data"""
        print("\n✅ Validating processed data...")

        total_rows = df.count()
        print(f"Total processed rows: {total_rows:,}")

        # Check for nulls in critical columns
        critical_columns = ["event_time", "event_type", "product_id", "user_id", "user_session", "price"]

        for col in critical_columns:
            null_count = df.filter(F.col(col).isNull()).count()
            if null_count > 0:
                print(f"❌ VALIDATION ERROR: {null_count:,} nulls found in critical column '{col}'")
            else:
                print(f"✅ No nulls in '{col}'")

        # Check price validation
        invalid_prices = df.filter(F.col("price") <= 0).count()
        if invalid_prices > 0:
            print(f"❌ VALIDATION ERROR: {invalid_prices:,} invalid prices (<=0) found")
        else:
            print(f"✅ All prices are valid (>0)")

        # Check timestamp range
        time_stats = df.agg(F.min("event_time").alias("min_time"),
                           F.max("event_time").alias("max_time")).collect()[0]

        print(f"✅ Timestamp range: {time_stats['min_time']} to {time_stats['max_time']}")

        # Feature counts
        feature_columns = [col for col in df.columns if col not in
                          ["event_time", "event_type", "product_id", "category_id", "category_code",
                           "brand", "price", "user_id", "user_session"]]

        print(f"✅ Total engineered features: {len(feature_columns)}")
        print(f"✅ Total columns: {len(df.columns)}")

        return df

    def save_processed_data(self, df: DataFrame, output_path: str, data_type: str = "train"):
        """Save processed data in Parquet format with partitioning"""
        print(f"\n💾 Saving processed data to {output_path}...")

        # Create metadata
        metadata = {
            "schema_version": self.schema_version,
            "processed_timestamp": self.timestamp,
            "data_type": data_type,
            "total_rows": df.count(),
            "total_columns": len(df.columns),
            "feature_columns": [col for col in df.columns if col not in
                               ["event_time", "event_type", "product_id", "category_id", "category_code",
                                "brand", "price", "user_id", "user_session"]]
        }

        # Save metadata
        os.makedirs(output_path, exist_ok=True)
        metadata_path = os.path.join(output_path, "_metadata.json")

        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)

        print(f"Metadata saved to {metadata_path}")

        # Save data partitioned by date
        print("Saving data partitioned by date...")
        df.write \
            .mode("append") \
            .partitionBy("date") \
            .option("compression", "snappy") \
            .parquet(output_path)

        print(f"✅ Data saved successfully to {output_path}")
        print(f"✅ Partitioned by date with Snappy compression")

    def run_preprocessing_pipeline(self, input_path: str, output_path: str, data_type: str = "train"):
        """Run the complete preprocessing pipeline"""
        print("="*80)
        print("🚀 STARTING E-COMMERCE PREPROCESSING PIPELINE")
        print("="*80)
        print(f"Input: {input_path}")
        print(f"Output: {output_path}")
        print(f"Data Type: {data_type}")
        print(f"Timestamp: {self.timestamp}")
        print("="*80)

        # Load data
        df = self.load_data(input_path)

        # Apply all preprocessing steps
        df = self.clean_data(df)
        df = self.add_temporal_features(df)
        df = self.add_session_features(df)
        df = self.add_recency_features(df)
        df = self.add_user_history_features(df)
        df = self.add_product_price_features(df)
        df = self.add_sequence_features(df)
        df = self.add_quality_flags(df)

        # Validate
        df = self.validate_processed_data(df)

        # Save
        self.save_processed_data(df, output_path, data_type)

        print("\n" + "="*80)
        print("✅ PREPROCESSING PIPELINE COMPLETED SUCCESSFULLY")
        print("="*80)

        # Clean up
        df.unpersist()

def main():
    """Main function"""
    if len(sys.argv) != 3:
        print("Usage: python preprocessing.py <input_csv_path> <output_parquet_path>")
        print("Example: python preprocessing.py mini/2019-Oct.csv processed/train/")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    if not os.path.exists(input_path):
        print(f"Error: Input file {input_path} does not exist")
        sys.exit(1)

    # Initialize preprocessor
    preprocessor = ECommercePreprocessor()

    try:
        # Determine data type from path
        data_type = "train" if "train" in input_path.lower() else "test"

        # Run preprocessing
        preprocessor.run_preprocessing_pipeline(input_path, output_path, data_type)

    finally:
        preprocessor.spark.stop()

if __name__ == "__main__":
    main()