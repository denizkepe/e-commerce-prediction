#!/usr/bin/env python3

import os
import sys
import json
import math
from datetime import datetime, date
from typing import Dict, List, Tuple, Optional
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import *
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class TrainTestSplitter:
    def __init__(self, spark_session=None):
        """
        Initialize Train/Test Splitter for BDA project

        Args:
            spark_session: Existing Spark session (optional)
        """
        if spark_session is None:
            self.spark = SparkSession.builder \
                .appName("BDA-TrainTestSplit") \
                .config("spark.sql.adaptive.enabled", "true") \
                .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
                .config("spark.driver.memory", "16g") \
                .config("spark.executor.memory", "16g") \
                .config("spark.driver.maxResultSize", "8g") \
                .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
                .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
                .getOrCreate()
        else:
            self.spark = spark_session

        self.spark.sparkContext.setLogLevel("ERROR")
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def load_selected_data(self, selected_data_path: str) -> DataFrame:
        """
        Load feature-selected session data

        Args:
            selected_data_path: Path to feature-selected data (Parquet)

        Returns:
            DataFrame: Feature-selected session data
        """
        logger.info(f"📖 Loading selected feature data from: {selected_data_path}")

        try:
            df = self.spark.read.parquet(selected_data_path)
            logger.info(f"✅ Loaded {df.count():,} sessions with {len(df.columns)} columns")

            # Show basic info
            logger.info(f"Columns: {df.columns}")
            return df
        except Exception as e:
            logger.error(f"❌ Failed to load selected data: {e}")
            raise

    def temporal_split(self, df: DataFrame, split_date: str = "2020-03-01") -> Tuple[DataFrame, DataFrame]:
        """
        Perform temporal train/test split

        Args:
            df: Input DataFrame with session data
            split_date: Date threshold for splitting (YYYY-MM-DD format)

        Returns:
            Tuple[DataFrame, DataFrame]: Train and test DataFrames
        """
        logger.info(f"🕐 Performing temporal split with cutoff: {split_date}")

        # Ensure session_start is timestamp type
        if 'session_start' not in df.columns:
            logger.error("❌ session_start column not found!")
            raise ValueError("session_start column is required for temporal split")

        # Convert split_date to date for comparison
        split_date_obj = datetime.strptime(split_date, "%Y-%m-%d").date()

        # Create train set: session_start < split_date
        train_df = df.filter(F.to_date(F.col("session_start")) < F.lit(split_date_obj))

        # Create test set: session_start >= split_date
        test_df = df.filter(F.to_date(F.col("session_start")) >= F.lit(split_date_obj))

        # Log split results
        train_count = train_df.count()
        test_count = test_df.count()
        total_count = df.count()

        logger.info(f"📊 Temporal split results:")
        logger.info(f"  • Train set: {train_count:,} sessions ({train_count/total_count*100:.1f}%)")
        logger.info(f"  • Test set: {test_count:,} sessions ({test_count/total_count*100:.1f}%)")
        logger.info(f"  • Split date: {split_date}")

        # Validate split
        if train_count == 0:
            logger.error("❌ Train set is empty! Check split date.")
            raise ValueError("Train set is empty")

        if test_count == 0:
            logger.error("❌ Test set is empty! Check split date.")
            raise ValueError("Test set is empty")

        return train_df, test_df

    def leakage_detection(self, train_df: DataFrame, test_df: DataFrame) -> Dict:
        """
        Detect potential data leakage between train and test sets

        Args:
            train_df: Training DataFrame
            test_df: Test DataFrame

        Returns:
            Dict: Leakage detection results
        """
        logger.info("🔍 Performing leakage detection...")

        leakage_results = {}

        # 1. Check for user_session overlap
        logger.info("Checking for user_session overlap...")
        train_sessions = train_df.select("user_session").distinct()
        test_sessions = test_df.select("user_session").distinct()

        session_overlap = train_sessions.join(test_sessions, on="user_session", how="inner")
        overlap_count = session_overlap.count()

        leakage_results['session_overlap'] = {
            'overlap_count': overlap_count,
            'train_unique_sessions': train_sessions.count(),
            'test_unique_sessions': test_sessions.count()
        }

        if overlap_count > 0:
            logger.error(f"❌ LEAKAGE DETECTED: {overlap_count} user_sessions appear in both train and test!")
            leakage_results['session_overlap']['status'] = 'FAILED'
        else:
            logger.info("✅ No user_session overlap detected")
            leakage_results['session_overlap']['status'] = 'PASSED'

        # 2. Check for user_id overlap (informational)
        logger.info("Checking for user_id overlap...")
        train_users = train_df.select("user_id").distinct()
        test_users = test_df.select("user_id").distinct()

        user_overlap = train_users.join(test_users, on="user_id", how="inner")
        user_overlap_count = user_overlap.count()

        leakage_results['user_overlap'] = {
            'overlap_count': user_overlap_count,
            'train_unique_users': train_users.count(),
            'test_unique_users': test_users.count()
        }

        if user_overlap_count > 0:
            logger.warning(f"⚠️ User overlap: {user_overlap_count} users appear in both sets (expected for temporal split)")
        else:
            logger.info("ℹ️ No user overlap")

        leakage_results['user_overlap']['status'] = 'INFORMATIONAL'

        # 3. Temporal consistency check
        logger.info("Checking temporal consistency...")
        train_max_date = train_df.agg(F.max("session_start").alias("max_date")).collect()[0]["max_date"]
        test_min_date = test_df.agg(F.min("session_start").alias("min_date")).collect()[0]["min_date"]

        temporal_gap = (test_min_date - train_max_date).days if train_max_date and test_min_date else None

        leakage_results['temporal_consistency'] = {
            'train_max_date': train_max_date.strftime("%Y-%m-%d") if train_max_date else None,
            'test_min_date': test_min_date.strftime("%Y-%m-%d") if test_min_date else None,
            'temporal_gap_days': temporal_gap
        }

        if temporal_gap is not None and temporal_gap >= 0:
            logger.info(f"✅ Temporal consistency maintained (gap: {temporal_gap} days)")
            leakage_results['temporal_consistency']['status'] = 'PASSED'
        else:
            logger.error("❌ Temporal consistency violated! Test data precedes train data.")
            leakage_results['temporal_consistency']['status'] = 'FAILED'

        return leakage_results

    def class_distribution_analysis(self, train_df: DataFrame, test_df: DataFrame,
                                  target_col: str = 'converted') -> Dict:
        """
        Analyze class distribution in train and test sets

        Args:
            train_df: Training DataFrame
            test_df: Test DataFrame
            target_col: Target column name

        Returns:
            Dict: Class distribution analysis results
        """
        logger.info(f"📊 Analyzing class distribution for '{target_col}' column...")

        distribution_results = {}

        # Train set distribution
        train_class_dist = train_df.groupBy(target_col).count().collect()
        train_total = train_df.count()

        train_distribution = {}
        for row in train_class_dist:
            class_value = row[target_col]
            count = row['count']
            percentage = (count / train_total) * 100
            train_distribution[class_value] = {
                'count': count,
                'percentage': percentage
            }

        # Test set distribution
        test_class_dist = test_df.groupBy(target_col).count().collect()
        test_total = test_df.count()

        test_distribution = {}
        for row in test_class_dist:
            class_value = row[target_col]
            count = row['count']
            percentage = (count / test_total) * 100
            test_distribution[class_value] = {
                'count': count,
                'percentage': percentage
            }

        # Calculate class balance metrics
        train_positive_ratio = train_distribution.get(1, {}).get('percentage', 0) / 100
        test_positive_ratio = test_distribution.get(1, {}).get('percentage', 0) / 100

        # Imbalance severity assessment
        imbalance_ratio_train = min(train_positive_ratio, 1 - train_positive_ratio) / max(train_positive_ratio, 1 - train_positive_ratio)
        imbalance_ratio_test = min(test_positive_ratio, 1 - test_positive_ratio) / max(test_positive_ratio, 1 - test_positive_ratio)

        # Class weights for handling imbalance
        if train_positive_ratio > 0 and train_positive_ratio < 1:
            class_weights = {
                0: 1 / (1 - train_positive_ratio),
                1: 1 / train_positive_ratio
            }
            # Normalize to sum to 2 (for binary classification)
            weight_sum = sum(class_weights.values())
            class_weights = {k: (v / weight_sum) * 2 for k, v in class_weights.items()}
        else:
            class_weights = {0: 1.0, 1: 1.0}

        distribution_results = {
            'train_set': {
                'total_sessions': train_total,
                'distribution': train_distribution,
                'positive_class_ratio': train_positive_ratio,
                'imbalance_ratio': imbalance_ratio_train
            },
            'test_set': {
                'total_sessions': test_total,
                'distribution': test_distribution,
                'positive_class_ratio': test_positive_ratio,
                'imbalance_ratio': imbalance_ratio_test
            },
            'comparison': {
                'train_test_ratio_diff': abs(train_positive_ratio - test_positive_ratio),
                'similar_distribution': abs(train_positive_ratio - test_positive_ratio) < 0.05
            },
            'class_weights': class_weights
        }

        # Log results
        logger.info(f"📊 Class Distribution Analysis:")
        logger.info(f"  Train Set ({train_total:,} sessions):")
        for class_val, stats in train_distribution.items():
            label = 'Converted' if class_val == 1 else 'Not Converted'
            logger.info(f"    • {label}: {stats['count']:,} ({stats['percentage']:.1f}%)")

        logger.info(f"  Test Set ({test_total:,} sessions):")
        for class_val, stats in test_distribution.items():
            label = 'Converted' if class_val == 1 else 'Not Converted'
            logger.info(f"    • {label}: {stats['count']:,} ({stats['percentage']:.1f}%)")

        logger.info(f"  Class Balance:")
        logger.info(f"    • Train positive ratio: {train_positive_ratio:.3f}")
        logger.info(f"    • Test positive ratio: {test_positive_ratio:.3f}")
        logger.info(f"    • Distribution similarity: {'✅ Similar' if distribution_results['comparison']['similar_distribution'] else '⚠️ Different'}")

        # Imbalance warnings
        if imbalance_ratio_train < 0.1:
            logger.warning(f"⚠️ Severe class imbalance detected in train set (ratio: {imbalance_ratio_train:.3f})")

        if imbalance_ratio_test < 0.1:
            logger.warning(f"⚠️ Severe class imbalance detected in test set (ratio: {imbalance_ratio_test:.3f})")

        logger.info(f"  Recommended class weights: {class_weights}")

        return distribution_results

    def sanity_checks(self, train_df: DataFrame, test_df: DataFrame) -> Dict:
        """
        Perform comprehensive sanity checks on train and test sets

        Args:
            train_df: Training DataFrame
            test_df: Test DataFrame

        Returns:
            Dict: Sanity check results
        """
        logger.info("🔍 Performing sanity checks...")

        check_results = {'train': {}, 'test': {}}

        for set_name, df in [('train', train_df), ('test', test_df)]:
            logger.info(f"Checking {set_name} set...")

            # 1. Check for required columns
            required_cols = ['user_session', 'user_id', 'session_start', 'converted']
            missing_cols = [col for col in required_cols if col not in df.columns]

            check_results[set_name]['required_columns'] = {
                'missing_columns': missing_cols,
                'status': 'PASSED' if len(missing_cols) == 0 else 'FAILED'
            }

            if missing_cols:
                logger.error(f"❌ Missing required columns in {set_name}: {missing_cols}")
                continue

            # 2. Check converted column values
            converted_values = df.select("converted").distinct().collect()
            converted_unique = [row['converted'] for row in converted_values]

            valid_converted = all(val in [0, 1] for val in converted_unique)

            check_results[set_name]['converted_values'] = {
                'unique_values': sorted(converted_unique),
                'valid_binary': valid_converted,
                'status': 'PASSED' if valid_converted else 'FAILED'
            }

            if not valid_converted:
                logger.error(f"❌ Invalid converted values in {set_name}: {converted_unique}")

            # 3. Check for null values in critical columns
            null_counts = {}
            for col in required_cols:
                if col in df.columns:
                    null_count = df.filter(F.col(col).isNull()).count()
                    null_counts[col] = null_count

            has_nulls = any(count > 0 for count in null_counts.values())

            check_results[set_name]['null_values'] = {
                'null_counts': null_counts,
                'has_nulls': has_nulls,
                'status': 'FAILED' if has_nulls else 'PASSED'
            }

            if has_nulls:
                logger.error(f"❌ Null values found in {set_name}: {null_counts}")

            # 4. Check for infinite/NaN values in numeric features
            numeric_cols = [field.name for field in df.schema.fields
                          if field.dataType in [DoubleType(), FloatType(), IntegerType(), LongType()]
                          and field.name not in ['user_id', 'user_session', 'converted']]

            inf_nan_counts = {}
            for col in numeric_cols[:10]:  # Check first 10 numeric columns
                try:
                    inf_nan_count = df.filter(
                        F.isnan(F.col(col)) | F.isinf(F.col(col))
                    ).count()
                    inf_nan_counts[col] = inf_nan_count
                except:
                    pass

            has_inf_nan = any(count > 0 for count in inf_nan_counts.values())

            check_results[set_name]['inf_nan_values'] = {
                'inf_nan_counts': inf_nan_counts,
                'has_inf_nan': has_inf_nan,
                'status': 'FAILED' if has_inf_nan else 'PASSED'
            }

            if has_inf_nan:
                logger.warning(f"⚠️ Infinite/NaN values found in {set_name}: {inf_nan_counts}")

            # 5. Check session_start validity
            session_start_stats = df.agg(
                F.min("session_start").alias("min_date"),
                F.max("session_start").alias("max_date"),
                F.count("session_start").alias("count")
            ).collect()[0]

            valid_date_range = (
                session_start_stats["min_date"] is not None and
                session_start_stats["max_date"] is not None and
                session_start_stats["min_date"] <= session_start_stats["max_date"]
            )

            check_results[set_name]['session_start_validity'] = {
                'min_date': session_start_stats["min_date"].strftime("%Y-%m-%d") if session_start_stats["min_date"] else None,
                'max_date': session_start_stats["max_date"].strftime("%Y-%m-%d") if session_start_stats["max_date"] else None,
                'valid_range': valid_date_range,
                'status': 'PASSED' if valid_date_range else 'FAILED'
            }

            # 6. Overall set status
            all_checks_passed = all(
                check['status'] == 'PASSED'
                for check in check_results[set_name].values()
                if isinstance(check, dict) and 'status' in check
            )

            check_results[set_name]['overall_status'] = 'PASSED' if all_checks_passed else 'FAILED'

            if all_checks_passed:
                logger.info(f"✅ All sanity checks passed for {set_name} set")
            else:
                logger.error(f"❌ Some sanity checks failed for {set_name} set")

        return check_results

    def save_train_test_data(self, train_df: DataFrame, test_df: DataFrame,
                           output_dir: str = "processed/model_input") -> Tuple[str, str]:
        """
        Save train and test datasets to separate files

        Args:
            train_df: Training DataFrame
            test_df: Test DataFrame
            output_dir: Output directory path

        Returns:
            Tuple[str, str]: Train and test file paths
        """
        logger.info(f"💾 Saving train and test datasets to {output_dir}...")

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        train_path = os.path.join(output_dir, "train.parquet")
        test_path = os.path.join(output_dir, "test.parquet")

        # Save train set
        train_df.write \
            .mode("overwrite") \
            .option("compression", "snappy") \
            .parquet(train_path)

        # Save test set
        test_df.write \
            .mode("overwrite") \
            .option("compression", "snappy") \
            .parquet(test_path)

        logger.info(f"✅ Train data saved to: {train_path}")
        logger.info(f"✅ Test data saved to: {test_path}")

        return train_path, test_path

    def save_split_metadata(self, distribution_results: Dict, leakage_results: Dict,
                          sanity_results: Dict, train_path: str, test_path: str,
                          split_date: str, output_dir: str = "processed/model_input"):
        """
        Save comprehensive metadata about the train/test split

        Args:
            distribution_results: Class distribution analysis results
            leakage_results: Leakage detection results
            sanity_results: Sanity check results
            train_path: Train data file path
            test_path: Test data file path
            split_date: Split date used
            output_dir: Output directory path
        """
        logger.info("📄 Saving split metadata...")

        metadata = {
            "pipeline": "train_test_split",
            "timestamp": self.timestamp,
            "split_configuration": {
                "split_date": split_date,
                "split_method": "temporal",
                "train_data_path": train_path,
                "test_data_path": test_path
            },
            "class_distribution": distribution_results,
            "leakage_detection": leakage_results,
            "sanity_checks": sanity_results,
            "summary": {
                "train_sessions": distribution_results['train_set']['total_sessions'],
                "test_sessions": distribution_results['test_set']['total_sessions'],
                "train_positive_ratio": distribution_results['train_set']['positive_class_ratio'],
                "test_positive_ratio": distribution_results['test_set']['positive_class_ratio'],
                "recommended_class_weights": distribution_results['class_weights'],
                "leakage_detected": any(
                    result.get('status') == 'FAILED'
                    for result in leakage_results.values()
                    if isinstance(result, dict) and 'status' in result
                ),
                "sanity_checks_passed": all(
                    set_results.get('overall_status') == 'PASSED'
                    for set_results in sanity_results.values()
                )
            }
        }

        # Save metadata
        metadata_path = os.path.join(output_dir, "train_test_split_metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)

        logger.info(f"✅ Metadata saved to: {metadata_path}")

    def run_train_test_split(self, selected_data_path: str, output_dir: str = "processed/model_input",
                           split_date: str = "2020-03-01") -> Tuple[str, str, Dict]:
        """
        Run complete train/test split pipeline

        Args:
            selected_data_path: Path to feature-selected data
            output_dir: Output directory for train/test data
            split_date: Date threshold for temporal split

        Returns:
            Tuple[str, str, Dict]: Train path, test path, and complete results
        """
        logger.info("🚀 Starting Train/Test Split Pipeline...")
        logger.info(f"Input: {selected_data_path}")
        logger.info(f"Output: {output_dir}")
        logger.info(f"Split date: {split_date}")

        # Load selected data
        df = self.load_selected_data(selected_data_path)

        logger.info("\n" + "="*60)
        logger.info("TRAIN/TEST SPLIT PIPELINE")
        logger.info("="*60)

        # Step 1: Temporal split
        train_df, test_df = self.temporal_split(df, split_date)

        # Step 2: Leakage detection
        leakage_results = self.leakage_detection(train_df, test_df)

        # Step 3: Class distribution analysis
        distribution_results = self.class_distribution_analysis(train_df, test_df)

        # Step 4: Sanity checks
        sanity_results = self.sanity_checks(train_df, test_df)

        # Step 5: Save data
        train_path, test_path = self.save_train_test_data(train_df, test_df, output_dir)

        # Step 6: Save metadata
        self.save_split_metadata(
            distribution_results, leakage_results, sanity_results,
            train_path, test_path, split_date, output_dir
        )

        # Combine results
        complete_results = {
            'distribution_results': distribution_results,
            'leakage_results': leakage_results,
            'sanity_results': sanity_results,
            'paths': {
                'train_path': train_path,
                'test_path': test_path
            }
        }

        logger.info("\n" + "="*60)
        logger.info("✅ TRAIN/TEST SPLIT COMPLETED")
        logger.info("="*60)

        return train_path, test_path, complete_results

def main():
    """Main function for running train/test split"""
    if len(sys.argv) < 2:
        print("Usage: python train_test_split.py <selected_data_path> [output_dir] [split_date]")
        print("Examples:")
        print("  python train_test_split.py processed/sessions/test_sessions_selected.parquet")
        print("  python train_test_split.py processed/sessions/train_sessions_selected.parquet processed/model_input 2020-03-01")
        sys.exit(1)

    selected_data_path = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "processed/model_input"
    split_date = sys.argv[3] if len(sys.argv) > 3 else "2020-03-01"

    # Initialize train/test splitter
    splitter = TrainTestSplitter()

    try:
        # Run train/test split
        train_path, test_path, results = splitter.run_train_test_split(
            selected_data_path=selected_data_path,
            output_dir=output_dir,
            split_date=split_date
        )

        logger.info("\n🎉 Train/Test Split completed successfully!")
        logger.info(f"📁 Train data: {train_path}")
        logger.info(f"📁 Test data: {test_path}")

        # Print summary
        summary = results['distribution_results']
        logger.info(f"📊 Final Summary:")
        logger.info(f"  • Train: {summary['train_set']['total_sessions']:,} sessions ({summary['train_set']['positive_class_ratio']:.1%} positive)")
        logger.info(f"  • Test: {summary['test_set']['total_sessions']:,} sessions ({summary['test_set']['positive_class_ratio']:.1%} positive)")

        leakage_status = results['leakage_results']['session_overlap']['status']
        logger.info(f"  • Leakage check: {leakage_status}")

        sanity_status = all(
            set_results.get('overall_status') == 'PASSED'
            for set_results in results['sanity_results'].values()
        )
        logger.info(f"  • Sanity checks: {'PASSED' if sanity_status else 'FAILED'}")

    except Exception as e:
        logger.error(f"❌ Train/test split failed: {e}")
        sys.exit(1)

    finally:
        splitter.spark.stop()

if __name__ == "__main__":
    main()