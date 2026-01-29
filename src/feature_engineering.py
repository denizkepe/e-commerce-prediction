#!/usr/bin/env python3

import os
import sys
import math
from datetime import datetime, date
from typing import Dict, List, Optional, Tuple
from pyspark.sql import SparkSession, DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql.types import *
import numpy as np
import json
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class AdvancedFeatureEngineer:
    def __init__(self, spark_session=None):
        """
        Initialize Advanced Feature Engineer for BDA project

        Args:
            spark_session: Existing Spark session (optional)
        """
        if spark_session is None:
            self.spark = SparkSession.builder \
                .appName("BDA-AdvancedFeatureEngineering") \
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

    def load_event_data(self, event_data_path: str) -> DataFrame:
        """
        Load event-level data for sequence analysis

        Args:
            event_data_path: Path to event-level data (Parquet)

        Returns:
            DataFrame: Event-level data
        """
        logger.info(f"📖 Loading event data from: {event_data_path}")

        try:
            df = self.spark.read.parquet(event_data_path)
            logger.info(f"✅ Loaded {df.count():,} events")
            return df
        except Exception as e:
            logger.error(f"❌ Failed to load event data: {e}")
            raise

    def load_session_data(self, session_data_path: str) -> DataFrame:
        """
        Load session-level data

        Args:
            session_data_path: Path to session-level data (Parquet)

        Returns:
            DataFrame: Session-level data
        """
        logger.info(f"📖 Loading session data from: {session_data_path}")

        try:
            df = self.spark.read.parquet(session_data_path)
            logger.info(f"✅ Loaded {df.count():,} sessions")
            return df
        except Exception as e:
            logger.error(f"❌ Failed to load session data: {e}")
            raise

    def add_sequence_features(self, sessions_df: DataFrame, events_df: DataFrame) -> DataFrame:
        """
        Add sequence and interaction features

        Args:
            sessions_df: Session-level DataFrame
            events_df: Event-level DataFrame

        Returns:
            DataFrame: Enhanced with sequence features
        """
        logger.info("🔄 Adding sequence and interaction features...")

        # Window for event ordering within sessions
        session_window = Window.partitionBy("user_session").orderBy("event_time")

        # Add sequence numbers and event order
        events_with_seq = events_df.withColumn("event_sequence", F.row_number().over(session_window))

        # First and last event types per session
        first_last_events = events_with_seq.groupBy("user_session").agg(
            F.first("event_type").alias("first_event_type"),
            F.last("event_type").alias("last_event_type"),
            F.first("event_time").alias("first_event_time"),
            F.last("event_time").alias("last_event_time")
        )

        # Join first/last events with sessions
        sessions_df = sessions_df.join(first_last_events, on="user_session", how="left")

        # Calculate timing features
        events_timing = events_with_seq.groupBy("user_session").agg(
            F.min(F.when(F.col("event_type") == "view", F.col("event_time"))).alias("first_view_time"),
            F.min(F.when(F.col("event_type") == "cart", F.col("event_time"))).alias("first_cart_time"),
            F.min(F.when(F.col("event_type") == "purchase", F.col("event_time"))).alias("first_purchase_time")
        )

        sessions_df = sessions_df.join(events_timing, on="user_session", how="left")

        # View to cart time (seconds)
        sessions_df = sessions_df.withColumn("view_to_cart_time_sec",
                                           F.when(F.col("first_cart_time").isNotNull() &
                                                 F.col("first_view_time").isNotNull(),
                                                 (F.col("first_cart_time").cast("long") -
                                                  F.col("first_view_time").cast("long")))
                                           .otherwise(None))

        # Cart to purchase time (seconds)
        sessions_df = sessions_df.withColumn("cart_to_purchase_time_sec",
                                           F.when(F.col("first_purchase_time").isNotNull() &
                                                 F.col("first_cart_time").isNotNull(),
                                                 (F.col("first_purchase_time").cast("long") -
                                                  F.col("first_cart_time").cast("long")))
                                           .otherwise(None))

        # Events per minute (intensity)
        sessions_df = sessions_df.withColumn("events_per_minute",
                                           F.when(F.col("session_duration_min") > 0,
                                                 F.col("total_events") / F.col("session_duration_min"))
                                           .otherwise(F.col("total_events").cast("double")))

        # Check for view → cart → remove sequence
        sequence_patterns = events_with_seq.withColumn("prev_event_type",
                                                     F.lag("event_type", 1).over(session_window)) \
                                          .withColumn("prev2_event_type",
                                                     F.lag("event_type", 2).over(session_window))

        view_cart_remove_sessions = sequence_patterns.filter(
            (F.col("event_type") == "remove_from_cart") &
            (F.col("prev_event_type") == "cart") &
            (F.col("prev2_event_type") == "view")
        ).select("user_session").distinct().withColumn("has_view_cart_remove_seq", F.lit(1))

        sessions_df = sessions_df.join(view_cart_remove_sessions, on="user_session", how="left")
        sessions_df = sessions_df.withColumn("has_view_cart_remove_seq",
                                           F.coalesce(F.col("has_view_cart_remove_seq"), F.lit(0)))

        # Event type transition features
        transitions = events_with_seq.withColumn("next_event_type",
                                                F.lead("event_type", 1).over(session_window))

        view_to_cart_transitions = transitions.filter(
            (F.col("event_type") == "view") & (F.col("next_event_type") == "cart")
        ).groupBy("user_session").count().withColumnRenamed("count", "view_to_cart_transitions")

        sessions_df = sessions_df.join(view_to_cart_transitions, on="user_session", how="left")
        sessions_df = sessions_df.withColumn("view_to_cart_transitions",
                                           F.coalesce(F.col("view_to_cart_transitions"), F.lit(0)))

        logger.info("✅ Sequence features added: first/last events, timing, transitions, patterns")
        return sessions_df

    def add_category_features(self, sessions_df: DataFrame, events_df: DataFrame) -> DataFrame:
        """
        Add product and category context features

        Args:
            sessions_df: Session-level DataFrame
            events_df: Event-level DataFrame

        Returns:
            DataFrame: Enhanced with category features
        """
        logger.info("🏷️ Adding product and category context features...")

        # Category presence features
        category_features = events_df.groupBy("user_session").agg(
            F.max(F.when(F.col("category_code").rlike("electronics"), 1).otherwise(0)).alias("has_electronics"),
            F.max(F.when(F.col("category_code").rlike("computers"), 1).otherwise(0)).alias("has_computers"),
            F.max(F.when(F.col("category_code").rlike("furniture"), 1).otherwise(0)).alias("has_furniture"),
            F.max(F.when(F.col("category_code").rlike("appliances"), 1).otherwise(0)).alias("has_appliances"),
            F.max(F.when(F.col("category_code").rlike("apparel"), 1).otherwise(0)).alias("has_apparel"),

            # Category diversity
            F.countDistinct("category_code").alias("unique_categories_detailed"),
            F.count("*").alias("total_events_for_diversity")
        )

        sessions_df = sessions_df.join(category_features, on="user_session", how="left")

        # Category diversity ratio
        sessions_df = sessions_df.withColumn("category_diversity",
                                           F.when(F.col("total_events_for_diversity") > 0,
                                                 F.col("unique_categories_detailed") /
                                                 F.col("total_events_for_diversity"))
                                           .otherwise(0.0))

        # Premium product features
        premium_features = events_df.groupBy("user_session").agg(
            F.max(F.when(F.col("price") > 1000, 1).otherwise(0)).alias("premium_product_view"),
            F.max(F.when(F.col("price") > 500, 1).otherwise(0)).alias("mid_range_product_view"),
            F.avg("price").alias("avg_session_price"),
            F.max("price").alias("max_session_price"),
            F.min("price").alias("min_session_price"),
            F.stddev("price").alias("price_std_session")
        )

        sessions_df = sessions_df.join(premium_features, on="user_session", how="left")

        # Brand diversity features using distinct brands from events
        brand_features = events_df.filter(F.col("brand").isNotNull() & (F.col("brand") != "unknown")) \
                                 .groupBy("user_session").agg(
                                     F.countDistinct("brand").alias("event_unique_brands"),
                                     F.count("*").alias("events_with_brand")
                                 )

        sessions_df = sessions_df.join(brand_features, on="user_session", how="left")

        # Brand diversity ratio - use existing unique_brands column from session data if available
        if "unique_brands" in sessions_df.columns:
            sessions_df = sessions_df.withColumn("brand_diversity_ratio",
                                               F.when((F.col("total_events").isNotNull()) & (F.col("total_events") > 0),
                                                     F.col("unique_brands").cast("double") / F.col("total_events").cast("double"))
                                               .otherwise(0.0))
        elif "event_unique_brands" in sessions_df.columns and "events_with_brand" in sessions_df.columns:
            sessions_df = sessions_df.withColumn("brand_diversity_ratio",
                                               F.when((F.col("events_with_brand").isNotNull()) & (F.col("events_with_brand") > 0),
                                                     F.col("event_unique_brands").cast("double") / F.col("events_with_brand").cast("double"))
                                               .otherwise(0.0))
        else:
            sessions_df = sessions_df.withColumn("brand_diversity_ratio", F.lit(0.0))

        # Fill nulls with appropriate defaults
        sessions_df = sessions_df.fillna({
            'has_electronics': 0, 'has_computers': 0, 'has_furniture': 0,
            'has_appliances': 0, 'has_apparel': 0,
            'premium_product_view': 0, 'mid_range_product_view': 0,
            'event_unique_brands': 0, 'events_with_brand': 0, 'brand_diversity_ratio': 0.0,
            'price_std_session': 0.0
        })

        logger.info("✅ Category features added: electronics, computers, furniture, premium products, brand diversity")
        return sessions_df

    def add_user_history_features(self, sessions_df: DataFrame, events_df: DataFrame) -> DataFrame:
        """
        Add user historical behavior features (avoiding leakage)

        Args:
            sessions_df: Session-level DataFrame
            events_df: Event-level DataFrame

        Returns:
            DataFrame: Enhanced with user history features
        """
        logger.info("👤 Adding user historical behavior features...")

        # Create user session history (ordered by session start time)
        user_session_history = sessions_df.select(
            "user_id", "user_session", "session_start", "converted",
            "session_duration_min", "cart_rate", "total_events"
        ).withColumn("session_rank",
                    F.row_number().over(Window.partitionBy("user_id").orderBy("session_start")))

        # Calculate historical features (only from previous sessions)
        user_history_window = Window.partitionBy("user_id") \
                                   .orderBy("session_start") \
                                   .rowsBetween(Window.unboundedPreceding, -1)

        user_history = user_session_history.withColumn(
            "user_previous_sessions",
            F.count("*").over(user_history_window)
        ).withColumn(
            "user_avg_conversion_rate",
            F.avg("converted").over(user_history_window)
        ).withColumn(
            "user_avg_session_duration",
            F.avg("session_duration_min").over(user_history_window)
        ).withColumn(
            "user_avg_cart_rate",
            F.avg("cart_rate").over(user_history_window)
        ).withColumn(
            "user_avg_events_per_session",
            F.avg("total_events").over(user_history_window)
        )

        # Calculate lifetime value proxy (sum of purchases in previous sessions)
        purchase_events = events_df.filter(F.col("event_type") == "purchase")

        # Use aliases to prevent column conflicts
        user_ltv = purchase_events.alias("pe").join(
            user_session_history.select("user_session", "session_start", "user_id").alias("ush"),
            F.col("pe.user_session") == F.col("ush.user_session"),
            how="inner"
        ).select("ush.user_id", "ush.session_start", "pe.price").withColumn(
            "purchase_rank",
            F.row_number().over(Window.partitionBy("user_id").orderBy("session_start"))
        )

        # Calculate cumulative purchase value (excluding current session)
        ltv_window = Window.partitionBy("user_id") \
                          .orderBy("session_start") \
                          .rowsBetween(Window.unboundedPreceding, -1)

        user_ltv = user_ltv.withColumn(
            "user_lifetime_value_proxy",
            F.sum("price").over(ltv_window)
        ).select("user_id", "session_start", "user_lifetime_value_proxy").distinct()

        # Join history features back to sessions
        sessions_df = sessions_df.join(
            user_history.select("user_session", "user_previous_sessions", "user_avg_conversion_rate",
                               "user_avg_session_duration", "user_avg_cart_rate", "user_avg_events_per_session"),
            on="user_session", how="left"
        )

        sessions_df = sessions_df.join(
            user_ltv.select("user_id", "session_start", "user_lifetime_value_proxy"),
            on=["user_id", "session_start"], how="left"
        )

        # Fill nulls for new users
        sessions_df = sessions_df.fillna({
            'user_previous_sessions': 0,
            'user_avg_conversion_rate': 0.0,
            'user_avg_session_duration': 0.0,
            'user_avg_cart_rate': 0.0,
            'user_avg_events_per_session': 0.0,
            'user_lifetime_value_proxy': 0.0
        })

        # User experience features
        sessions_df = sessions_df.withColumn(
            "is_new_user",
            F.when(F.col("user_previous_sessions") == 0, 1).otherwise(0)
        ).withColumn(
            "is_returning_user",
            F.when(F.col("user_previous_sessions") > 0, 1).otherwise(0)
        ).withColumn(
            "is_frequent_user",
            F.when(F.col("user_previous_sessions") >= 5, 1).otherwise(0)
        )

        logger.info("✅ User history features added: conversion rate, session patterns, LTV, user experience")
        return sessions_df

    def add_temporal_context(self, sessions_df: DataFrame) -> DataFrame:
        """
        Add temporal context features with cyclic encoding

        Args:
            sessions_df: Session-level DataFrame

        Returns:
            DataFrame: Enhanced with temporal features
        """
        logger.info("🕐 Adding temporal context features...")

        # Extract time components
        sessions_df = sessions_df.withColumn("hour", F.hour("session_start")) \
                               .withColumn("day_of_week", F.dayofweek("session_start")) \
                               .withColumn("day_of_month", F.dayofmonth("session_start")) \
                               .withColumn("month", F.month("session_start"))

        # Cyclic encoding for hour (24-hour cycle)
        sessions_df = sessions_df.withColumn(
            "hour_sin",
            F.sin(2 * math.pi * F.col("hour") / 24)
        ).withColumn(
            "hour_cos",
            F.cos(2 * math.pi * F.col("hour") / 24)
        )

        # Cyclic encoding for day of week (7-day cycle)
        sessions_df = sessions_df.withColumn(
            "day_of_week_sin",
            F.sin(2 * math.pi * F.col("day_of_week") / 7)
        ).withColumn(
            "day_of_week_cos",
            F.cos(2 * math.pi * F.col("day_of_week") / 7)
        )

        # Cyclic encoding for month (12-month cycle)
        sessions_df = sessions_df.withColumn(
            "month_sin",
            F.sin(2 * math.pi * F.col("month") / 12)
        ).withColumn(
            "month_cos",
            F.cos(2 * math.pi * F.col("month") / 12)
        )

        # Boolean temporal features
        sessions_df = sessions_df.withColumn(
            "is_weekend",
            F.when(F.col("day_of_week").isin([1, 7]), 1).otherwise(0)  # Sunday=1, Saturday=7
        )

        # Business hours
        sessions_df = sessions_df.withColumn(
            "is_business_hours",
            F.when(F.col("hour").between(9, 17), 1).otherwise(0)
        )

        # Peak shopping hours
        sessions_df = sessions_df.withColumn(
            "is_peak_hours",
            F.when(F.col("hour").isin([12, 13, 19, 20, 21]), 1).otherwise(0)
        )

        # Late night browsing
        sessions_df = sessions_df.withColumn(
            "is_late_night",
            F.when(F.col("hour").between(22, 5), 1).otherwise(0)
        )

        # Holiday and sale period detection (simplified)
        # Note: This is a simplified implementation. In production, you'd use external holiday data
        sessions_df = sessions_df.withColumn(
            "is_holiday_season",
            F.when(F.col("month").isin([11, 12]), 1).otherwise(0)  # Nov-Dec
        )

        # Black Friday / Cyber Monday approximation (last week of November)
        sessions_df = sessions_df.withColumn(
            "is_sale_period",
            F.when((F.col("month") == 11) & (F.col("day_of_month") >= 24), 1)
             .when((F.col("month") == 12) & (F.col("day_of_month") <= 7), 1)
             .otherwise(0)
        )

        # End of month effect
        sessions_df = sessions_df.withColumn(
            "is_month_end",
            F.when(F.col("day_of_month") >= 28, 1).otherwise(0)
        )

        logger.info("✅ Temporal features added: cyclic encoding, business patterns, seasonality")
        return sessions_df

    def add_interaction_features(self, sessions_df: DataFrame) -> DataFrame:
        """
        Add interaction and derived features

        Args:
            sessions_df: Session-level DataFrame

        Returns:
            DataFrame: Enhanced with interaction features
        """
        logger.info("🔗 Adding interaction and derived features...")

        # Price and behavior interactions
        sessions_df = sessions_df.withColumn(
            "price_per_event",
            F.when(F.col("total_events") > 0,
                  F.col("avg_session_price") / F.col("total_events"))
            .otherwise(0.0)
        )

        sessions_df = sessions_df.withColumn(
            "premium_to_total_ratio",
            F.when(F.col("total_events") > 0,
                  F.col("premium_product_view") / F.col("total_events"))
            .otherwise(0.0)
        )

        # Behavioral complexity - use available brand column
        brand_col = "unique_brands" if "unique_brands" in sessions_df.columns else "event_unique_brands"
        sessions_df = sessions_df.withColumn(
            "behavioral_complexity",
            (F.col("unique_categories") * 0.3 +
             F.coalesce(F.col(brand_col), F.lit(0)) * 0.2 +
             F.col("view_to_cart_transitions") * 0.5)
        )

        # User engagement score
        sessions_df = sessions_df.withColumn(
            "engagement_score",
            (F.col("session_duration_min") * 0.2 +
             F.col("total_events") * 0.3 +
             F.col("unique_products") * 0.2 +
             F.col("cart_count") * 0.3)
        )

        # Purchase intent score (non-target feature)
        sessions_df = sessions_df.withColumn(
            "purchase_intent_score",
            (F.col("cart_rate") * 0.4 +
             F.col("events_per_minute") * 0.1 +
             F.col("view_to_cart_transitions") / F.greatest(F.col("view_count"), F.lit(1)) * 0.3 +
             F.col("premium_product_view") * 0.2)
        )

        # Historical vs current session comparison (for returning users)
        sessions_df = sessions_df.withColumn(
            "session_vs_user_avg_duration",
            F.when(F.col("user_avg_session_duration") > 0,
                  F.col("session_duration_min") / F.col("user_avg_session_duration"))
            .otherwise(1.0)
        )

        sessions_df = sessions_df.withColumn(
            "session_vs_user_avg_events",
            F.when(F.col("user_avg_events_per_session") > 0,
                  F.col("total_events") / F.col("user_avg_events_per_session"))
            .otherwise(1.0)
        )

        logger.info("✅ Interaction features added: price interactions, complexity scores, engagement metrics")
        return sessions_df

    def validate_features(self, sessions_df: DataFrame) -> Dict:
        """
        Validate and analyze the engineered features

        Args:
            sessions_df: DataFrame with engineered features

        Returns:
            Dict: Validation results
        """
        logger.info("✅ Validating engineered features...")

        validation_results = {}

        # Check for missing values
        logger.info("🔍 Checking for missing values...")
        null_counts = {}
        for column in sessions_df.columns:
            null_count = sessions_df.filter(F.col(column).isNull()).count()
            if null_count > 0:
                null_counts[column] = null_count

        validation_results['null_counts'] = null_counts

        # Check for infinite values
        logger.info("🔍 Checking for infinite values...")
        numeric_columns = [field.name for field in sessions_df.schema.fields
                          if field.dataType in [DoubleType(), FloatType(), IntegerType(), LongType()]]

        inf_counts = {}
        for column in numeric_columns:
            inf_count = sessions_df.filter(
                F.col(column).isNull() | F.isnan(F.col(column)) |
                (F.col(column) == float('inf')) | (F.col(column) == float('-inf'))
            ).count()
            if inf_count > 0:
                inf_counts[column] = inf_count

        validation_results['inf_counts'] = inf_counts

        # Feature statistics
        logger.info("📊 Computing feature statistics...")
        feature_stats = sessions_df.describe().collect()
        validation_results['feature_stats'] = {row['summary']: dict(zip(sessions_df.columns, row[1:]))
                                             for row in feature_stats}

        # Skip correlation analysis for now due to potential zero variance features
        logger.info("ℹ️  Skipping correlation analysis to avoid division by zero errors")
        validation_results['high_correlations'] = {}

        # Feature count by type
        feature_types = {
            'boolean_features': [col for col in sessions_df.columns
                               if col.startswith('is_') or col.startswith('has_')],
            'numeric_features': numeric_columns,
            'cyclic_features': [col for col in sessions_df.columns
                              if col.endswith('_sin') or col.endswith('_cos')],
            'ratio_features': [col for col in sessions_df.columns
                             if 'rate' in col or 'ratio' in col or 'diversity' in col]
        }

        validation_results['feature_counts'] = {k: len(v) for k, v in feature_types.items()}
        validation_results['total_features'] = len(sessions_df.columns)

        # Summary
        logger.info(f"📊 Validation summary:")
        logger.info(f"  • Total features: {validation_results['total_features']}")
        logger.info(f"  • Boolean features: {validation_results['feature_counts']['boolean_features']}")
        logger.info(f"  • Numeric features: {validation_results['feature_counts']['numeric_features']}")
        logger.info(f"  • Cyclic features: {validation_results['feature_counts']['cyclic_features']}")
        logger.info(f"  • Ratio features: {validation_results['feature_counts']['ratio_features']}")

        if null_counts:
            logger.warning(f"⚠️  Features with nulls: {list(null_counts.keys())}")
        else:
            logger.info("✅ No null values found")

        if inf_counts:
            logger.warning(f"⚠️  Features with infinite values: {list(inf_counts.keys())}")
        else:
            logger.info("✅ No infinite values found")

        return validation_results

    def clean_features(self, sessions_df: DataFrame) -> DataFrame:
        """
        Clean features by handling nulls, infinites, and outliers

        Args:
            sessions_df: DataFrame with features to clean

        Returns:
            DataFrame: Cleaned DataFrame
        """
        logger.info("🧹 Cleaning engineered features...")

        # Replace nulls with appropriate defaults
        sessions_df = sessions_df.fillna({
            'view_to_cart_time_sec': 0,
            'cart_to_purchase_time_sec': 0,
            'avg_session_price': 0.0,
            'max_session_price': 0.0,
            'min_session_price': 0.0,
            'price_std_session': 0.0
        })

        # Handle infinite values in ratio features
        ratio_features = [col for col in sessions_df.columns
                         if 'rate' in col or 'ratio' in col or 'diversity' in col or 'score' in col]

        for feature in ratio_features:
            if feature in sessions_df.columns:
                sessions_df = sessions_df.withColumn(feature,
                    F.when(F.col(feature).isNull() | F.isnan(F.col(feature)) |
                          (F.col(feature) == float('inf')) | (F.col(feature) == float('-inf')), 0.0)
                    .otherwise(F.col(feature)))

        # Ensure boolean features are 0/1
        boolean_features = [col for col in sessions_df.columns
                          if col.startswith('is_') or col.startswith('has_')]

        for feature in boolean_features:
            if feature in sessions_df.columns:
                sessions_df = sessions_df.withColumn(feature,
                    F.when(F.col(feature).isNull(), 0)
                    .otherwise(F.col(feature).cast("int")))

        logger.info("✅ Features cleaned: nulls handled, infinite values replaced, booleans normalized")
        return sessions_df

    def save_enhanced_sessions(self, sessions_df: DataFrame, output_path: str, data_type: str = "train"):
        """
        Save feature-enhanced session data

        Args:
            sessions_df: Enhanced DataFrame
            output_path: Output path for Parquet file
            data_type: Data type (train/test/validation)
        """
        logger.info(f"💾 Saving enhanced session data to {output_path}...")

        # Create output directory
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Create metadata
        feature_columns = [col for col in sessions_df.columns
                          if col not in ['user_id', 'user_session']]

        metadata = {
            "pipeline": "advanced_feature_engineering",
            "timestamp": self.timestamp,
            "data_type": data_type,
            "total_sessions": sessions_df.count(),
            "total_features": len(feature_columns),
            "feature_categories": {
                "sequence_features": [col for col in feature_columns
                                    if any(x in col for x in ['time_sec', 'sequence', 'transition', 'first_', 'last_'])],
                "category_features": [col for col in feature_columns
                                    if any(x in col for x in ['has_', 'category', 'brand', 'premium'])],
                "temporal_features": [col for col in feature_columns
                                    if any(x in col for x in ['hour', 'day', 'month', 'weekend', 'holiday', 'sale'])],
                "user_history_features": [col for col in feature_columns
                                        if any(x in col for x in ['user_', 'lifetime', 'previous'])],
                "interaction_features": [col for col in feature_columns
                                       if any(x in col for x in ['score', 'complexity', 'engagement', 'intent'])]
            },
            "target_column": "converted"
        }

        # Save metadata
        metadata_path = output_path.replace('.parquet', '_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)

        logger.info(f"Metadata saved to {metadata_path}")

        # Save enhanced data
        sessions_df.write \
            .mode("overwrite") \
            .option("compression", "snappy") \
            .parquet(output_path)

        logger.info(f"✅ Enhanced session data saved successfully!")
        logger.info(f"✅ Sessions: {metadata['total_sessions']:,}")
        logger.info(f"✅ Features: {metadata['total_features']}")

    def run_advanced_feature_engineering(self, session_data_path: str, event_data_path: str,
                                       output_path: str, data_type: str = "train"):
        """
        Run complete advanced feature engineering pipeline

        Args:
            session_data_path: Path to session-level data
            event_data_path: Path to event-level data
            output_path: Output path for enhanced data
            data_type: Data type (train/test/validation)
        """
        logger.info("🚀 Starting Advanced Feature Engineering Pipeline...")
        logger.info(f"Session data: {session_data_path}")
        logger.info(f"Event data: {event_data_path}")
        logger.info(f"Output: {output_path}")

        # Load data
        sessions_df = self.load_session_data(session_data_path)
        events_df = self.load_event_data(event_data_path)

        # Apply feature engineering steps
        logger.info("\n" + "="*60)
        logger.info("FEATURE ENGINEERING PIPELINE")
        logger.info("="*60)

        sessions_df = self.add_sequence_features(sessions_df, events_df)
        sessions_df = self.add_category_features(sessions_df, events_df)
        sessions_df = self.add_user_history_features(sessions_df, events_df)
        sessions_df = self.add_temporal_context(sessions_df)
        sessions_df = self.add_interaction_features(sessions_df)

        # Validate and clean features
        validation_results = self.validate_features(sessions_df)
        sessions_df = self.clean_features(sessions_df)

        # Save enhanced data
        self.save_enhanced_sessions(sessions_df, output_path, data_type)

        logger.info("\n" + "="*60)
        logger.info("✅ ADVANCED FEATURE ENGINEERING COMPLETED")
        logger.info("="*60)

        return sessions_df, validation_results

def main():
    """Main function for running advanced feature engineering"""
    if len(sys.argv) < 4:
        print("Usage: python feature_engineering.py <session_data_path> <event_data_path> <output_path> [data_type]")
        print("Examples:")
        print("  python feature_engineering.py processed/sessions/train_sessions.parquet processed/train_daily/ processed/sessions/train_sessions_features.parquet")
        print("  python feature_engineering.py processed/sessions/test_sessions.parquet processed/test_daily/ processed/sessions/test_sessions_features.parquet test")
        sys.exit(1)

    session_data_path = sys.argv[1]
    event_data_path = sys.argv[2]
    output_path = sys.argv[3]
    data_type = sys.argv[4] if len(sys.argv) > 4 else "train"

    # Initialize feature engineer
    feature_engineer = AdvancedFeatureEngineer()

    try:
        # Run feature engineering
        enhanced_sessions, validation_results = feature_engineer.run_advanced_feature_engineering(
            session_data_path=session_data_path,
            event_data_path=event_data_path,
            output_path=output_path,
            data_type=data_type
        )

        logger.info("\n🎉 Advanced Feature Engineering completed successfully!")
        logger.info(f"📁 Enhanced data available at: {output_path}")

    except Exception as e:
        logger.error(f"❌ Feature engineering failed: {e}")
        sys.exit(1)

    finally:
        feature_engineer.spark.stop()

if __name__ == "__main__":
    main()