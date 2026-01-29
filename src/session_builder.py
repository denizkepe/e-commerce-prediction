#!/usr/bin/env python3

import os
import sys
from datetime import datetime
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import *
import json

class SessionBuilder:
    def __init__(self, spark_session=None):
        if spark_session is None:
            self.spark = SparkSession.builder \
                .appName("SessionAggregation") \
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
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def load_processed_data(self, parquet_path: str) -> DataFrame:
        """Load preprocessed event data"""
        print(f"📖 Loading preprocessed data from {parquet_path}...")

        if not os.path.exists(parquet_path):
            raise FileNotFoundError(f"Path does not exist: {parquet_path}")

        df = self.spark.read.option("basePath", parquet_path) \
            .parquet(f"{parquet_path}/date=*")

        row_count = df.count()
        print(f"Loaded {row_count:,} event records")

        # Show schema info
        print(f"Columns: {len(df.columns)}")
        print("Event types:")
        df.groupBy("event_type").count().orderBy(F.desc("count")).show(10)

        return df

    def build_session_features(self, events_df: DataFrame) -> DataFrame:
        """Build session-level aggregated features from event-level data"""
        print("\n🔨 Building session features...")

        # Validate input
        required_columns = ["user_session", "user_id", "event_time", "event_type",
                           "product_id", "category_id", "brand", "price"]

        missing_columns = [col for col in required_columns if col not in events_df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")

        print(f"Input events: {events_df.count():,}")
        session_count = events_df.select("user_session").distinct().count()
        print(f"Unique sessions: {session_count:,}")

        # Group by session and aggregate
        session_features = events_df.groupBy("user_session").agg(
            # === Identifiers ===
            F.first("user_id").alias("user_id"),

            # === Temporal boundaries ===
            F.min("event_time").alias("session_start"),
            F.max("event_time").alias("session_end"),

            # === Event counts ===
            F.count("*").alias("total_events"),
            F.sum(F.when(F.col("event_type") == "view", 1).otherwise(0)).alias("view_count"),
            F.sum(F.when(F.col("event_type") == "cart", 1).otherwise(0)).alias("cart_count"),
            F.sum(F.when(F.col("event_type") == "remove_from_cart", 1).otherwise(0)).alias("remove_count"),
            F.sum(F.when(F.col("event_type") == "purchase", 1).otherwise(0)).alias("purchase_count"),

            # === Product diversity ===
            F.countDistinct("product_id").alias("unique_products"),
            F.countDistinct("category_id").alias("unique_categories"),
            F.countDistinct("brand").alias("unique_brands"),

            # === Price-based features ===
            F.sum(F.when(F.col("event_type") == "view", F.col("price")).otherwise(0)).alias("total_viewed_price"),
            F.avg(F.when(F.col("event_type") == "view", F.col("price"))).alias("avg_viewed_price"),
            F.max(F.when(F.col("event_type") == "cart", F.col("price"))).alias("max_cart_price"),
            F.sum(F.when(F.col("event_type") == "purchase", F.col("price")).otherwise(0)).alias("total_purchased_price"),

            # === Additional aggregates for ratios ===
            F.min("price").alias("min_price"),
            F.max("price").alias("max_price"),
            F.avg("price").alias("avg_price"),
            F.stddev("price").alias("price_stddev")
        )

        # === Calculate derived features ===
        session_features = session_features.withColumn(
            "session_duration_min",
            (F.col("session_end").cast("long") - F.col("session_start").cast("long")) / 60.0
        )

        # === Safe ratio calculations (handle division by zero) ===
        session_features = self._add_safe_ratios(session_features)

        # === Target label ===
        session_features = session_features.withColumn(
            "converted",
            F.when(F.col("purchase_count") > 0, 1).otherwise(0)
        )

        # === Additional behavioral features ===
        session_features = self._add_behavioral_features(session_features)

        print(f"Generated session features: {session_features.count():,} sessions")

        # Show feature distribution
        print("\nSession feature summary:")
        session_features.select("total_events", "view_count", "cart_count",
                               "purchase_count", "converted").describe().show()

        return session_features

    def _add_safe_ratios(self, df: DataFrame) -> DataFrame:
        """Add ratio features with safe division (no NaN/Inf)"""
        print("  🔢 Adding safe ratio calculations...")

        # Cart rate: cart events / view events
        df = df.withColumn("cart_rate",
                          F.when(F.col("view_count") > 0,
                                F.col("cart_count") / F.col("view_count"))
                          .otherwise(0.0))

        # Purchase rate: purchase events / view events
        df = df.withColumn("purchase_rate",
                          F.when(F.col("view_count") > 0,
                                F.col("purchase_count") / F.col("view_count"))
                          .otherwise(0.0))

        # Cart to purchase rate: purchases / cart events
        df = df.withColumn("cart_to_purchase_rate",
                          F.when(F.col("cart_count") > 0,
                                F.col("purchase_count") / F.col("cart_count"))
                          .otherwise(0.0))

        # Remove to cart ratio
        df = df.withColumn("remove_to_cart_rate",
                          F.when(F.col("cart_count") > 0,
                                F.col("remove_count") / F.col("cart_count"))
                          .otherwise(0.0))

        # Product exploration rate: unique products / total events
        df = df.withColumn("product_exploration_rate",
                          F.when(F.col("total_events") > 0,
                                F.col("unique_products") / F.col("total_events"))
                          .otherwise(0.0))

        # Category exploration rate: unique categories / unique products
        df = df.withColumn("category_exploration_rate",
                          F.when(F.col("unique_products") > 0,
                                F.col("unique_categories") / F.col("unique_products"))
                          .otherwise(0.0))

        print("  ✅ Safe ratios added: cart_rate, purchase_rate, cart_to_purchase_rate, etc.")
        return df

    def _add_behavioral_features(self, df: DataFrame) -> DataFrame:
        """Add additional behavioral features"""
        print("  🧠 Adding behavioral features...")

        # Session intensity: events per minute
        df = df.withColumn("session_intensity",
                          F.when(F.col("session_duration_min") > 0,
                                F.col("total_events") / F.col("session_duration_min"))
                          .otherwise(F.col("total_events").cast("double")))

        # Price value features
        df = df.withColumn("avg_cart_to_viewed_price_ratio",
                          F.when((F.col("avg_viewed_price") > 0) & (F.col("max_cart_price").isNotNull()),
                                F.col("max_cart_price") / F.col("avg_viewed_price"))
                          .otherwise(0.0))

        # Engagement flags
        df = df.withColumn("high_engagement_session",
                          F.when(F.col("total_events") >= 10, 1).otherwise(0))

        df = df.withColumn("long_session",
                          F.when(F.col("session_duration_min") >= 30, 1).otherwise(0))

        df = df.withColumn("multi_category_session",
                          F.when(F.col("unique_categories") >= 3, 1).otherwise(0))

        # Purchase value features
        df = df.withColumn("avg_purchase_value",
                          F.when(F.col("purchase_count") > 0,
                                F.col("total_purchased_price") / F.col("purchase_count"))
                          .otherwise(0.0))

        # Cart abandonment flag
        df = df.withColumn("cart_abandonment",
                          F.when((F.col("cart_count") > 0) & (F.col("purchase_count") == 0), 1)
                          .otherwise(0))

        print("  ✅ Behavioral features added: intensity, engagement, abandonment flags")
        return df

    def validate_session_features(self, session_df: DataFrame) -> DataFrame:
        """Validate session features according to rules"""
        print("\n✅ Validating session features...")

        initial_count = session_df.count()
        print(f"Initial sessions: {initial_count:,}")

        # Check for duplicates (one row per user_session)
        unique_sessions = session_df.select("user_session").distinct().count()
        if unique_sessions != initial_count:
            print(f"❌ WARNING: Found duplicate sessions. Unique: {unique_sessions}, Total: {initial_count}")
            session_df = session_df.dropDuplicates(["user_session"])
            print(f"After deduplication: {session_df.count():,}")

        # Check for negative durations
        negative_durations = session_df.filter(F.col("session_duration_min") < 0).count()
        if negative_durations > 0:
            print(f"❌ WARNING: Found {negative_durations} sessions with negative duration")
            session_df = session_df.filter(F.col("session_duration_min") >= 0)
            print(f"After filtering negative durations: {session_df.count():,}")

        # Replace any potential NaN/Inf values in ratio columns with 0
        ratio_columns = ["cart_rate", "purchase_rate", "cart_to_purchase_rate",
                        "remove_to_cart_rate", "product_exploration_rate",
                        "category_exploration_rate", "session_intensity",
                        "avg_cart_to_viewed_price_ratio"]

        for col_name in ratio_columns:
            if col_name in session_df.columns:
                session_df = session_df.withColumn(col_name,
                                                  F.when(F.col(col_name).isNull() |
                                                        F.isnan(F.col(col_name)), 0.0)
                                                  .otherwise(F.col(col_name)))

        # Validate converted column is binary
        converted_values = session_df.select("converted").distinct().collect()
        converted_set = {row["converted"] for row in converted_values}
        if not converted_set.issubset({0, 1}):
            print(f"❌ WARNING: converted column has non-binary values: {converted_set}")

        # Final validation checks
        print("\nValidation Summary:")
        print(f"✅ Final session count: {session_df.count():,}")
        print(f"✅ Unique sessions: {session_df.select('user_session').distinct().count():,}")

        # Check conversion distribution
        conversion_stats = session_df.groupBy("converted").count().collect()
        for row in conversion_stats:
            print(f"  Converted={row['converted']}: {row['count']:,}")

        # Check for any remaining null values in key columns
        key_columns = ["user_session", "user_id", "total_events", "converted"]
        for col in key_columns:
            null_count = session_df.filter(F.col(col).isNull()).count()
            if null_count > 0:
                print(f"❌ WARNING: {null_count} null values in {col}")
            else:
                print(f"✅ No nulls in {col}")

        return session_df

    def save_session_features(self, session_df: DataFrame, output_path: str, data_type: str = "train"):
        """Save session features as Parquet"""
        print(f"\n💾 Saving session features to {output_path}...")

        # Create output directory
        os.makedirs(output_path, exist_ok=True)

        # Create metadata
        feature_columns = [col for col in session_df.columns if col not in ["user_session", "user_id"]]

        metadata = {
            "pipeline": "session_aggregation",
            "timestamp": self.timestamp,
            "data_type": data_type,
            "total_sessions": session_df.count(),
            "total_columns": len(session_df.columns),
            "feature_columns": feature_columns,
            "target_column": "converted",
            "conversion_rate": session_df.agg(F.avg("converted")).collect()[0][0]
        }

        # Save metadata
        metadata_path = os.path.join(output_path, "_session_metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)

        print(f"Metadata saved to {metadata_path}")

        # Save session features
        output_file = os.path.join(output_path, f"{data_type}_sessions.parquet")

        print(f"Saving session features to {output_file}...")
        session_df.write \
            .mode("overwrite") \
            .option("compression", "snappy") \
            .parquet(output_file)

        print(f"✅ Session features saved successfully!")
        print(f"✅ File: {output_file}")
        print(f"✅ Sessions: {metadata['total_sessions']:,}")
        print(f"✅ Features: {len(feature_columns)}")
        print(f"✅ Conversion rate: {metadata['conversion_rate']:.4f}")

    def run_session_aggregation(self, input_parquet_path: str, output_path: str, data_type: str = "train"):
        """Run complete session aggregation pipeline"""
        print("="*80)
        print("🔨 STARTING SESSION AGGREGATION PIPELINE")
        print("="*80)
        print(f"Input: {input_parquet_path}")
        print(f"Output: {output_path}")
        print(f"Data Type: {data_type}")
        print(f"Timestamp: {self.timestamp}")
        print("="*80)

        # Load preprocessed event data
        events_df = self.load_processed_data(input_parquet_path)

        # Build session features
        session_df = self.build_session_features(events_df)

        # Validate features
        session_df = self.validate_session_features(session_df)

        # Save results
        self.save_session_features(session_df, output_path, data_type)

        print("\n" + "="*80)
        print("✅ SESSION AGGREGATION COMPLETED SUCCESSFULLY")
        print("="*80)

        # Cleanup
        events_df.unpersist()
        session_df.unpersist()

    def show_feature_summary(self, session_df: DataFrame):
        """Display summary of session features"""
        print("\n📊 SESSION FEATURE SUMMARY")
        print("="*50)

        print("Basic Statistics:")
        session_df.select(
            "total_events", "view_count", "cart_count", "purchase_count",
            "session_duration_min", "unique_products", "converted"
        ).describe().show()

        print("Conversion Analysis:")
        session_df.groupBy("converted") \
                  .agg(F.count("*").alias("count"),
                       F.avg("total_events").alias("avg_events"),
                       F.avg("session_duration_min").alias("avg_duration"),
                       F.avg("unique_products").alias("avg_products")) \
                  .show()

def main():
    """Main function"""
    if len(sys.argv) != 3:
        print("Usage: python session_builder.py <input_parquet_path> <output_path>")
        print("Example: python session_builder.py processed/test/ processed/sessions/")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    if not os.path.exists(input_path):
        print(f"Error: Input path {input_path} does not exist")
        sys.exit(1)

    # Initialize session builder
    session_builder = SessionBuilder()

    try:
        # Determine data type from path
        data_type = "train" if "train" in input_path.lower() else "test"

        # Run session aggregation
        session_builder.run_session_aggregation(input_path, output_path, data_type)

    finally:
        session_builder.spark.stop()

if __name__ == "__main__":
    main()