#!/usr/bin/env python3

import os
import sys
import json
import math
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import *
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import RandomForestClassifier, LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml import Pipeline
from pyspark.mllib.stat import Statistics
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class FeatureSelector:
    def __init__(self, spark_session=None):
        """
        Initialize Feature Selector for BDA project

        Args:
            spark_session: Existing Spark session (optional)
        """
        if spark_session is None:
            self.spark = SparkSession.builder \
                .appName("BDA-FeatureSelection") \
                .config("spark.sql.adaptive.enabled", "true") \
                .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
                .config("spark.driver.memory", "16g") \
                .config("spark.executor.memory", "16g") \
                .config("spark.driver.maxResultSize", "8g") \
                .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
                .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
                .config("spark.sql.adaptive.advisoryPartitionSizeInBytes", "128MB") \
                .getOrCreate()
        else:
            self.spark = spark_session

        self.spark.sparkContext.setLogLevel("ERROR")
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def load_feature_data(self, feature_data_path: str) -> DataFrame:
        """
        Load feature-enhanced session data

        Args:
            feature_data_path: Path to feature-enhanced data (Parquet)

        Returns:
            DataFrame: Feature-enhanced session data
        """
        logger.info(f"📖 Loading feature data from: {feature_data_path}")

        try:
            df = self.spark.read.parquet(feature_data_path)
            logger.info(f"✅ Loaded {df.count():,} sessions with {len(df.columns)} features")
            return df
        except Exception as e:
            logger.error(f"❌ Failed to load feature data: {e}")
            raise

    def pre_selection_checks(self, df: DataFrame) -> Tuple[DataFrame, Dict]:
        """
        Perform basic sanity checks and cleaning before feature selection

        Args:
            df: Input DataFrame with features

        Returns:
            Tuple[DataFrame, Dict]: Cleaned DataFrame and check results
        """
        logger.info("🔍 Performing pre-selection checks...")

        check_results = {}

        # Identify feature columns (exclude ID and target columns, but keep session_start for temporal split)
        exclude_cols = ['user_id', 'user_session', 'converted', 'session_end']
        feature_columns = [col for col in df.columns if col not in exclude_cols]

        # Keep session_start separate for later inclusion
        temporal_cols = ['session_start'] if 'session_start' in df.columns else []
        feature_columns = [col for col in feature_columns if col not in temporal_cols]
        check_results['original_feature_count'] = len(feature_columns)

        logger.info(f"Original feature count: {len(feature_columns)}")

        # Check for non-numeric columns and remove them (don't convert)
        non_numeric_cols = []
        for field in df.schema.fields:
            if field.name in feature_columns:
                if field.dataType not in [DoubleType(), FloatType(), IntegerType(), LongType()]:
                    non_numeric_cols.append(field.name)

        if non_numeric_cols:
            logger.warning(f"⚠️ Non-numeric columns found and removed: {non_numeric_cols}")
            # Remove non-numeric columns from feature list
            for col in non_numeric_cols:
                if col in feature_columns:
                    feature_columns.remove(col)

        # Check for constant/near-constant features
        logger.info("Checking for constant/near-constant features...")
        constant_features = []

        for col in feature_columns[:20]:  # Check first 20 for performance
            try:
                stats = df.select(col).describe().collect()
                std_dev = float([row[col] for row in stats if row['summary'] == 'stddev'][0])
                if std_dev < 1e-8:  # Near-zero variance
                    constant_features.append(col)
            except:
                pass

        if constant_features:
            logger.info(f"Removing {len(constant_features)} constant features: {constant_features}")
            feature_columns = [col for col in feature_columns if col not in constant_features]

        check_results['constant_features_removed'] = len(constant_features)
        check_results['features_after_cleanup'] = len(feature_columns)

        # Handle remaining nulls/infinites
        logger.info("Handling remaining nulls and infinites...")
        for col in feature_columns:
            # Fill nulls with 0
            df = df.withColumn(col, F.when(F.col(col).isNull(), 0.0).otherwise(F.col(col)))

            # Handle infinites
            df = df.withColumn(col,
                F.when(F.col(col) == float('inf'), 0.0)
                .when(F.col(col) == float('-inf'), 0.0)
                .when(F.isnan(F.col(col)), 0.0)
                .otherwise(F.col(col)))

        check_results['final_feature_columns'] = feature_columns

        logger.info(f"✅ Pre-selection complete: {len(feature_columns)} clean features")
        return df, check_results

    def correlation_analysis(self, df: DataFrame, feature_columns: List[str],
                           threshold: float = 0.8) -> Tuple[Dict, List[str]]:
        """
        Analyze correlation matrix and identify highly correlated features

        Args:
            df: DataFrame with features
            feature_columns: List of feature column names
            threshold: Correlation threshold for removal

        Returns:
            Tuple[Dict, List[str]]: Correlation analysis results and features to remove
        """
        logger.info(f"🔗 Analyzing correlations (threshold: {threshold})...")

        # Sample for performance if dataset is large
        sample_df = df.sample(0.1, seed=42) if df.count() > 10000 else df

        # Limit to first 30 features for correlation analysis (performance)
        analysis_features = feature_columns[:30]
        logger.info(f"Analyzing correlations for {len(analysis_features)} features...")

        correlation_results = {}
        high_corr_pairs = []
        features_to_remove = []

        try:
            # Calculate pairwise correlations
            for i, feat1 in enumerate(analysis_features):
                for j, feat2 in enumerate(analysis_features[i+1:], i+1):
                    try:
                        # Use Spark's correlation function with error handling
                        corr_df = sample_df.select(feat1, feat2).filter(
                            F.col(feat1).isNotNull() & F.col(feat2).isNotNull() &
                            ~F.isnan(F.col(feat1)) & ~F.isnan(F.col(feat2)) &
                            (F.col(feat1) != 0.0) & (F.col(feat2) != 0.0)  # Avoid zero variance
                        )

                        # Check for sufficient non-zero variance
                        if corr_df.count() > 50:  # Need enough diverse data points
                            # Check basic variance before correlation
                            var1 = corr_df.agg(F.variance(feat1).alias('var')).collect()[0]['var']
                            var2 = corr_df.agg(F.variance(feat2).alias('var')).collect()[0]['var']

                            if var1 and var2 and var1 > 1e-10 and var2 > 1e-10:
                                corr_value = corr_df.stat.corr(feat1, feat2)
                            else:
                                corr_value = None

                            if corr_value is not None and not math.isnan(corr_value):
                                if abs(corr_value) > threshold:
                                    high_corr_pairs.append({
                                        'feature1': feat1,
                                        'feature2': feat2,
                                        'correlation': corr_value
                                    })

                                    # Keep the feature with more descriptive name or first occurrence
                                    if feat2 not in features_to_remove:
                                        features_to_remove.append(feat2)

                    except Exception as e:
                        logger.debug(f"Correlation calculation failed for {feat1}, {feat2}: {e}")
                        continue

        except Exception as e:
            logger.warning(f"⚠️ Correlation analysis failed: {e}")

        correlation_results['high_correlation_pairs'] = high_corr_pairs
        correlation_results['features_to_remove'] = features_to_remove
        correlation_results['pairs_found'] = len(high_corr_pairs)

        logger.info(f"Found {len(high_corr_pairs)} high correlation pairs")
        logger.info(f"Marked {len(features_to_remove)} features for removal due to correlation")

        return correlation_results, features_to_remove

    def variance_thresholding(self, df: DataFrame, feature_columns: List[str],
                            threshold: float = 0.01) -> Tuple[Dict, List[str]]:
        """
        Remove low variance features

        Args:
            df: DataFrame with features
            feature_columns: List of feature column names
            threshold: Minimum variance threshold

        Returns:
            Tuple[Dict, List[str]]: Variance analysis results and features to remove
        """
        logger.info(f"📊 Analyzing feature variance (threshold: {threshold})...")

        variance_results = {}
        low_variance_features = []

        # Calculate variance for each feature
        variance_stats = {}

        for col in feature_columns[:50]:  # Limit for performance
            try:
                # Calculate variance using Spark functions
                variance_df = df.select(col).filter(F.col(col).isNotNull())
                if variance_df.count() > 1:
                    stats = variance_df.agg(F.variance(col).alias('variance')).collect()
                    variance = stats[0]['variance']

                    if variance is not None and not math.isnan(variance):
                        variance_stats[col] = variance

                        if variance < threshold:
                            low_variance_features.append(col)

            except Exception as e:
                logger.debug(f"Variance calculation failed for {col}: {e}")
                continue

        variance_results['variance_stats'] = variance_stats
        variance_results['low_variance_features'] = low_variance_features
        variance_results['threshold_used'] = threshold

        logger.info(f"Found {len(low_variance_features)} low variance features")

        return variance_results, low_variance_features

    def model_based_importance(self, df: DataFrame, feature_columns: List[str],
                             target_col: str = 'converted') -> Tuple[Dict, List[str]]:
        """
        Use Random Forest to calculate feature importance

        Args:
            df: DataFrame with features and target
            feature_columns: List of feature column names
            target_col: Target column name

        Returns:
            Tuple[Dict, List[str]]: Importance results and ranked features
        """
        logger.info("🌳 Calculating model-based feature importance using Random Forest...")

        # Limit features for Random Forest (performance consideration)
        rf_features = feature_columns[:40]  # Use top 40 features

        try:
            # Prepare data for Random Forest
            assembler = VectorAssembler(
                inputCols=rf_features,
                outputCol="features",
                handleInvalid="skip"
            )

            # Create Random Forest classifier
            rf = RandomForestClassifier(
                featuresCol="features",
                labelCol=target_col,
                numTrees=20,  # Lightweight for feature importance
                maxDepth=5,
                seed=42
            )

            # Create pipeline
            pipeline = Pipeline(stages=[assembler, rf])

            # Sample data for training (performance)
            train_df = df.sample(0.3, seed=42)
            logger.info(f"Training RF on {train_df.count():,} samples for feature importance")

            # Train model
            model = pipeline.fit(train_df)
            rf_model = model.stages[1]

            # Extract feature importance
            feature_importance = rf_model.featureImportances.toArray()

            # Create importance ranking
            importance_ranking = []
            for i, importance in enumerate(feature_importance):
                if i < len(rf_features):
                    importance_ranking.append({
                        'feature': rf_features[i],
                        'importance': float(importance)
                    })

            # Sort by importance (descending)
            importance_ranking.sort(key=lambda x: x['importance'], reverse=True)

            # Extract top features
            top_features = [item['feature'] for item in importance_ranking[:30]]

            importance_results = {
                'feature_importance': importance_ranking,
                'top_features': top_features,
                'rf_features_used': rf_features
            }

            logger.info(f"✅ Feature importance calculated for {len(rf_features)} features")
            logger.info(f"Top 5 features: {[f['feature'] for f in importance_ranking[:5]]}")

            return importance_results, top_features

        except Exception as e:
            logger.error(f"❌ Model-based importance calculation failed: {e}")
            # Return original features if RF fails
            return {'error': str(e)}, feature_columns[:30]

    def feature_selection_strategy(self, df: DataFrame, feature_columns: List[str],
                                 correlation_removals: List[str],
                                 variance_removals: List[str],
                                 importance_ranking: List[str],
                                 target_features: int = 25) -> Tuple[List[str], Dict]:
        """
        Combine all selection criteria to get final feature set

        Args:
            df: DataFrame with features
            feature_columns: Original feature columns
            correlation_removals: Features to remove due to correlation
            variance_removals: Features to remove due to low variance
            importance_ranking: Features ranked by importance
            target_features: Target number of features to select

        Returns:
            Tuple[List[str], Dict]: Selected features and selection summary
        """
        logger.info("🎯 Applying feature selection strategy...")

        # Start with all features
        available_features = set(feature_columns)

        # Remove correlated features
        available_features -= set(correlation_removals)
        logger.info(f"After correlation removal: {len(available_features)} features")

        # Remove low variance features
        available_features -= set(variance_removals)
        logger.info(f"After variance removal: {len(available_features)} features")

        # Prioritize features from importance ranking
        selected_features = []

        # First, add top important features that are still available
        for feature in importance_ranking:
            if feature in available_features and len(selected_features) < target_features:
                selected_features.append(feature)
                available_features.remove(feature)

        # If we still need more features, add remaining ones
        remaining_features = list(available_features)
        while len(selected_features) < target_features and remaining_features:
            selected_features.append(remaining_features.pop(0))

        # Selection summary
        selection_summary = {
            'original_features': len(feature_columns),
            'correlation_removed': len(correlation_removals),
            'variance_removed': len(variance_removals),
            'final_selected': len(selected_features),
            'target_features': target_features,
            'selected_features': selected_features
        }

        logger.info(f"✅ Selected {len(selected_features)} features from {len(feature_columns)} original")

        return selected_features, selection_summary

    def evaluate_selection_performance(self, df: DataFrame,
                                     original_features: List[str],
                                     selected_features: List[str],
                                     target_col: str = 'converted') -> Dict:
        """
        Compare model performance with original vs selected features

        Args:
            df: DataFrame with features and target
            original_features: Original feature set
            selected_features: Selected feature set
            target_col: Target column name

        Returns:
            Dict: Performance comparison results
        """
        logger.info("📈 Evaluating feature selection performance...")

        evaluation_results = {}

        # Sample data for evaluation
        eval_df = df.sample(0.5, seed=42)
        train_df, test_df = eval_df.randomSplit([0.7, 0.3], seed=42)

        logger.info(f"Evaluation on {train_df.count():,} train, {test_df.count():,} test samples")

        # Evaluators
        auc_evaluator = BinaryClassificationEvaluator(labelCol=target_col, metricName="areaUnderROC")

        try:
            # Evaluate with original features (subset for performance)
            original_subset = original_features[:30]  # Limit for evaluation

            if len(original_subset) > 0:
                # Original features model
                assembler_orig = VectorAssembler(
                    inputCols=original_subset,
                    outputCol="features",
                    handleInvalid="skip"
                )

                lr_orig = LogisticRegression(
                    featuresCol="features",
                    labelCol=target_col,
                    maxIter=10
                )

                pipeline_orig = Pipeline(stages=[assembler_orig, lr_orig])
                model_orig = pipeline_orig.fit(train_df)

                predictions_orig = model_orig.transform(test_df)
                auc_orig = auc_evaluator.evaluate(predictions_orig)

                evaluation_results['original_features'] = {
                    'feature_count': len(original_subset),
                    'auc': auc_orig
                }

            # Selected features model
            if len(selected_features) > 0:
                assembler_selected = VectorAssembler(
                    inputCols=selected_features,
                    outputCol="features",
                    handleInvalid="skip"
                )

                lr_selected = LogisticRegression(
                    featuresCol="features",
                    labelCol=target_col,
                    maxIter=10
                )

                pipeline_selected = Pipeline(stages=[assembler_selected, lr_selected])
                model_selected = pipeline_selected.fit(train_df)

                predictions_selected = model_selected.transform(test_df)
                auc_selected = auc_evaluator.evaluate(predictions_selected)

                evaluation_results['selected_features'] = {
                    'feature_count': len(selected_features),
                    'auc': auc_selected
                }

                # Performance comparison
                if 'original_features' in evaluation_results:
                    evaluation_results['performance_change'] = {
                        'auc_change': auc_selected - evaluation_results['original_features']['auc'],
                        'feature_reduction': len(original_subset) - len(selected_features),
                        'reduction_percentage': (len(original_subset) - len(selected_features)) / len(original_subset) * 100
                    }

        except Exception as e:
            logger.error(f"❌ Performance evaluation failed: {e}")
            evaluation_results['error'] = str(e)

        logger.info("✅ Performance evaluation completed")
        return evaluation_results

    def save_selection_results(self, df: DataFrame, selected_features: List[str],
                             selection_summary: Dict, evaluation_results: Dict,
                             output_path: str, data_type: str = "train"):
        """
        Save feature selection results

        Args:
            df: Original DataFrame
            selected_features: Selected feature list
            selection_summary: Selection process summary
            evaluation_results: Performance evaluation results
            output_path: Output path for selected data
            data_type: Data type (train/test/validation)
        """
        logger.info(f"💾 Saving feature selection results to {output_path}...")

        # Create output directory
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Select final columns (IDs + temporal + selected features + target)
        id_cols = ['user_id', 'user_session']
        temporal_cols = ['session_start'] if 'session_start' in df.columns else []
        target_cols = ['converted']
        final_columns = id_cols + temporal_cols + selected_features + target_cols

        # Filter and save selected features DataFrame
        selected_df = df.select(*final_columns)

        selected_df.write \
            .mode("overwrite") \
            .option("compression", "snappy") \
            .parquet(output_path)

        # Create comprehensive metadata
        metadata = {
            "pipeline": "feature_selection",
            "timestamp": self.timestamp,
            "data_type": data_type,
            "total_sessions": df.count(),
            "selection_summary": selection_summary,
            "evaluation_results": evaluation_results,
            "selected_features": selected_features,
            "final_feature_count": len(selected_features),
            "id_columns": id_cols,
            "target_column": target_cols[0]
        }

        # Save metadata
        metadata_path = output_path.replace('.parquet', '_selection_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)

        # Save feature list for easy reference
        feature_list_path = output_path.replace('.parquet', '_selected_features.txt')
        with open(feature_list_path, 'w') as f:
            f.write("# Selected Features from Feature Selection Pipeline\n")
            f.write(f"# Generated: {self.timestamp}\n")
            f.write(f"# Data Type: {data_type}\n")
            f.write(f"# Total Features: {len(selected_features)}\n\n")
            for i, feature in enumerate(selected_features, 1):
                f.write(f"{i:2d}. {feature}\n")

        logger.info(f"✅ Feature selection results saved successfully!")
        logger.info(f"✅ Sessions: {metadata['total_sessions']:,}")
        logger.info(f"✅ Selected features: {metadata['final_feature_count']}")
        logger.info(f"✅ Metadata: {metadata_path}")
        logger.info(f"✅ Feature list: {feature_list_path}")

    def run_feature_selection(self, feature_data_path: str, output_path: str,
                            data_type: str = "train", target_features: int = 25) -> Tuple[DataFrame, Dict]:
        """
        Run complete feature selection pipeline

        Args:
            feature_data_path: Path to feature-enhanced data
            output_path: Output path for selected data
            data_type: Data type (train/test/validation)
            target_features: Target number of features to select

        Returns:
            Tuple[DataFrame, Dict]: Selected features DataFrame and results summary
        """
        logger.info("🚀 Starting Feature Selection Pipeline...")
        logger.info(f"Input: {feature_data_path}")
        logger.info(f"Output: {output_path}")
        logger.info(f"Target features: {target_features}")

        # Load data
        df = self.load_feature_data(feature_data_path)

        logger.info("\n" + "="*60)
        logger.info("FEATURE SELECTION PIPELINE")
        logger.info("="*60)

        # Step 1: Pre-selection checks
        df, check_results = self.pre_selection_checks(df)
        feature_columns = check_results['final_feature_columns']

        # Step 2: Correlation analysis
        correlation_results, correlation_removals = self.correlation_analysis(df, feature_columns)

        # Step 3: Variance thresholding
        variance_results, variance_removals = self.variance_thresholding(df, feature_columns)

        # Step 4: Model-based importance
        importance_results, importance_ranking = self.model_based_importance(df, feature_columns)

        # Step 5: Feature selection strategy
        selected_features, selection_summary = self.feature_selection_strategy(
            df, feature_columns, correlation_removals, variance_removals,
            importance_ranking, target_features
        )

        # Step 6: Performance evaluation
        evaluation_results = self.evaluate_selection_performance(
            df, feature_columns, selected_features
        )

        # Step 7: Save results
        self.save_selection_results(
            df, selected_features, selection_summary, evaluation_results,
            output_path, data_type
        )

        # Combine all results
        complete_results = {
            'check_results': check_results,
            'correlation_results': correlation_results,
            'variance_results': variance_results,
            'importance_results': importance_results,
            'selection_summary': selection_summary,
            'evaluation_results': evaluation_results
        }

        logger.info("\n" + "="*60)
        logger.info("✅ FEATURE SELECTION COMPLETED")
        logger.info("="*60)

        # Create final selected DataFrame
        id_cols = ['user_id', 'user_session']
        target_cols = ['converted']
        final_columns = id_cols + selected_features + target_cols
        selected_df = df.select(*final_columns)

        return selected_df, complete_results

def main():
    """Main function for running feature selection"""
    if len(sys.argv) < 3:
        print("Usage: python feature_selection.py <feature_data_path> <output_path> [data_type] [target_features]")
        print("Examples:")
        print("  python feature_selection.py processed/sessions/train_sessions_features.parquet processed/sessions/train_sessions_selected.parquet")
        print("  python feature_selection.py processed/sessions/test_sessions_features.parquet processed/sessions/test_sessions_selected.parquet test 30")
        sys.exit(1)

    feature_data_path = sys.argv[1]
    output_path = sys.argv[2]
    data_type = sys.argv[3] if len(sys.argv) > 3 else "train"
    target_features = int(sys.argv[4]) if len(sys.argv) > 4 else 25

    # Initialize feature selector
    feature_selector = FeatureSelector()

    try:
        # Run feature selection
        selected_df, results = feature_selector.run_feature_selection(
            feature_data_path=feature_data_path,
            output_path=output_path,
            data_type=data_type,
            target_features=target_features
        )

        logger.info("\n🎉 Feature Selection completed successfully!")
        logger.info(f"📁 Selected features available at: {output_path}")

        # Print summary
        if 'evaluation_results' in results:
            eval_results = results['evaluation_results']
            if 'performance_change' in eval_results:
                perf_change = eval_results['performance_change']
                logger.info(f"📊 Performance Summary:")
                logger.info(f"  • Feature reduction: {perf_change['feature_reduction']} features ({perf_change['reduction_percentage']:.1f}%)")
                logger.info(f"  • AUC change: {perf_change['auc_change']:+.4f}")

    except Exception as e:
        logger.error(f"❌ Feature selection failed: {e}")
        sys.exit(1)

    finally:
        feature_selector.spark.stop()

if __name__ == "__main__":
    main()