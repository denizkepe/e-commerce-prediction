#!/usr/bin/env python3

"""
Big Data Analytics - Baseline Logistic Regression Model (Görev 4.1)
====================================================================

Bu script BDA projesinin baseline ML modelini oluşturur:
• Feature preparation ve pipeline
• Class imbalance handling
• Logistic Regression training
• Comprehensive evaluation
• Results saving

Usage:
    python src/models/baseline_lr.py [train_path] [test_path]

Examples:
    python src/models/baseline_lr.py
    python src/models/baseline_lr.py processed/model_input/train.parquet processed/model_input/test.parquet
"""

import os
import sys
import json
import math
from datetime import datetime
from typing import Dict, Tuple, List, Optional
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import *
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class BaselineLogisticRegression:
    def __init__(self, spark_session=None):
        """
        Initialize Baseline Logistic Regression for BDA project

        Args:
            spark_session: Existing Spark session (optional)
        """
        if spark_session is None:
            self.spark = SparkSession.builder \
                .appName("BDA-BaselineLogisticRegression") \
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

    def load_data(self, train_path: str, test_path: str) -> Tuple[DataFrame, DataFrame]:
        """
        Load train and test datasets

        Args:
            train_path: Path to training data
            test_path: Path to test data

        Returns:
            Tuple[DataFrame, DataFrame]: Training and test DataFrames
        """
        logger.info("📖 Loading train and test datasets...")

        try:
            # Load train data
            train_df = self.spark.read.parquet(train_path)
            train_count = train_df.count()
            logger.info(f"✅ Loaded training data: {train_count:,} sessions")

            # Load test data
            test_df = self.spark.read.parquet(test_path)
            test_count = test_df.count()
            logger.info(f"✅ Loaded test data: {test_count:,} sessions")

            # Show column info
            logger.info(f"Total columns: {len(train_df.columns)}")
            logger.info(f"Feature columns available: {train_df.columns}")

            return train_df, test_df

        except Exception as e:
            logger.error(f"❌ Failed to load data: {e}")
            raise

    def prepare_features(self, train_df: DataFrame, test_df: DataFrame) -> Tuple[DataFrame, DataFrame, List[str]]:
        """
        Prepare features for ML pipeline

        Args:
            train_df: Training DataFrame
            test_df: Test DataFrame

        Returns:
            Tuple[DataFrame, DataFrame, List[str]]: Cleaned train/test DataFrames and feature columns
        """
        logger.info("🔧 Preparing features for ML pipeline...")

        # Define columns to exclude from features
        exclude_cols = ['user_id', 'user_session', 'session_start', 'converted']

        # Get feature columns
        all_columns = train_df.columns
        feature_columns = [col for col in all_columns if col not in exclude_cols]

        logger.info(f"Feature columns identified: {len(feature_columns)} features")
        logger.info(f"Features: {feature_columns}")

        # Feature cleaning function
        def clean_features(df: DataFrame, feature_cols: List[str]) -> DataFrame:
            """Clean features: handle nulls, infinites, and ensure numeric types"""

            for col in feature_cols:
                # Handle nulls → 0.0
                df = df.withColumn(col, F.when(F.col(col).isNull(), 0.0).otherwise(F.col(col)))

                # Handle infinites → 0.0
                df = df.withColumn(col,
                    F.when(F.col(col) == float('inf'), 0.0)
                    .when(F.col(col) == float('-inf'), 0.0)
                    .when(F.isnan(F.col(col)), 0.0)
                    .otherwise(F.col(col)))

                # Ensure numeric type
                df = df.withColumn(col, F.col(col).cast("double"))

            return df

        # Clean features in both datasets
        logger.info("Cleaning training features...")
        train_cleaned = clean_features(train_df, feature_columns)

        logger.info("Cleaning test features...")
        test_cleaned = clean_features(test_df, feature_columns)

        # Validate feature consistency
        train_feature_count = len([col for col in train_cleaned.columns if col in feature_columns])
        test_feature_count = len([col for col in test_cleaned.columns if col in feature_columns])

        if train_feature_count != test_feature_count:
            logger.warning(f"⚠️ Feature count mismatch: Train {train_feature_count}, Test {test_feature_count}")

        # Final feature list (intersection)
        final_feature_columns = [col for col in feature_columns
                                if col in train_cleaned.columns and col in test_cleaned.columns]

        logger.info(f"✅ Final feature set: {len(final_feature_columns)} features")

        return train_cleaned, test_cleaned, final_feature_columns

    def analyze_class_distribution(self, train_df: DataFrame, target_col: str = 'converted') -> Dict:
        """
        Analyze class distribution and detect imbalance

        Args:
            train_df: Training DataFrame
            target_col: Target column name

        Returns:
            Dict: Class distribution analysis
        """
        logger.info("📊 Analyzing class distribution...")

        # Calculate class distribution
        class_dist = train_df.groupBy(target_col).count().collect()
        total_count = train_df.count()

        distribution = {}
        for row in class_dist:
            class_value = row[target_col]
            count = row['count']
            percentage = (count / total_count) * 100
            distribution[class_value] = {
                'count': count,
                'percentage': percentage
            }

        # Calculate imbalance metrics
        positive_count = distribution.get(1, {}).get('count', 0)
        negative_count = distribution.get(0, {}).get('count', 0)

        positive_ratio = positive_count / total_count if total_count > 0 else 0
        negative_ratio = negative_count / total_count if total_count > 0 else 0

        imbalance_ratio = min(positive_ratio, negative_ratio) / max(positive_ratio, negative_ratio) if max(positive_ratio, negative_ratio) > 0 else 0

        # Determine if severely imbalanced
        severely_imbalanced = imbalance_ratio < 0.1

        # Calculate class weights
        if positive_ratio > 0 and negative_ratio > 0:
            class_weights = {
                0: 1.0 / negative_ratio,
                1: 1.0 / positive_ratio
            }
            # Normalize so they sum to 2
            total_weight = sum(class_weights.values())
            class_weights = {k: (v / total_weight) * 2 for k, v in class_weights.items()}
        else:
            class_weights = {0: 1.0, 1: 1.0}

        analysis = {
            'total_samples': total_count,
            'distribution': distribution,
            'positive_ratio': positive_ratio,
            'negative_ratio': negative_ratio,
            'imbalance_ratio': imbalance_ratio,
            'severely_imbalanced': severely_imbalanced,
            'recommended_class_weights': class_weights
        }

        # Log results
        logger.info(f"📊 Class Distribution Analysis:")
        logger.info(f"  Total samples: {total_count:,}")
        for class_val, stats in distribution.items():
            label = 'Converted' if class_val == 1 else 'Not Converted'
            logger.info(f"  {label}: {stats['count']:,} ({stats['percentage']:.1f}%)")

        logger.info(f"  Imbalance ratio: {imbalance_ratio:.3f}")
        if severely_imbalanced:
            logger.warning("⚠️ Severe class imbalance detected! Using class weights.")
            logger.info(f"  Recommended class weights: {class_weights}")

        return analysis

    def create_ml_pipeline(self, feature_columns: List[str], class_weights: Dict = None) -> Pipeline:
        """
        Create ML pipeline with preprocessing and Logistic Regression

        Args:
            feature_columns: List of feature column names
            class_weights: Class weights for imbalanced data

        Returns:
            Pipeline: Complete ML pipeline
        """
        logger.info("🔧 Creating ML pipeline...")

        # 1. Vector Assembler
        vector_assembler = VectorAssembler(
            inputCols=feature_columns,
            outputCol="raw_features",
            handleInvalid="skip"  # Skip rows with invalid values
        )

        # 2. Standard Scaler
        scaler = StandardScaler(
            inputCol="raw_features",
            outputCol="features",
            withStd=True,
            withMean=True
        )

        # 3. Logistic Regression
        lr_params = {
            'featuresCol': 'features',
            'labelCol': 'converted',
            'predictionCol': 'prediction',
            'probabilityCol': 'probability',
            'rawPredictionCol': 'rawPrediction',
            'maxIter': 100,
            'regParam': 0.01,
            'elasticNetParam': 0.5,  # L1 + L2 regularization
            'standardization': False,  # Already standardized
            'threshold': 0.5
        }

        # Add class weights if provided
        if class_weights:
            lr_params["weightCol"] = "class_weight"
            logger.info(f"Using class weights via column: class_weight")

        lr = LogisticRegression(**lr_params)

        # Create pipeline
        pipeline = Pipeline(stages=[vector_assembler, scaler, lr])

        logger.info("✅ ML Pipeline created:")
        logger.info(f"  • VectorAssembler: {len(feature_columns)} features → raw_features")
        logger.info(f"  • StandardScaler: raw_features → features (normalized)")
        logger.info(f"  • LogisticRegression: features → prediction")

        return pipeline

    def handle_class_imbalance(self, train_df: DataFrame, class_analysis: Dict, method: str = "weights") -> DataFrame:
        """
        Handle class imbalance using specified method

        Args:
            train_df: Training DataFrame
            class_analysis: Class distribution analysis
            method: Imbalance handling method ("weights", "undersample", "oversample")

        Returns:
            DataFrame: Balanced training DataFrame
        """
        if not class_analysis['severely_imbalanced']:
            logger.info("✅ No severe imbalance detected, using original data")
            return train_df

        logger.info(f"⚖️ Handling class imbalance using method: {method}")

        if method == "undersample":
            # Undersample majority class
            positive_count = class_analysis['distribution'][1]['count']
            negative_count = class_analysis['distribution'][0]['count']

            minority_count = min(positive_count, negative_count)

            # Sample majority class to match minority
            positive_df = train_df.filter(F.col("converted") == 1)
            negative_df = train_df.filter(F.col("converted") == 0).sample(
                fraction=minority_count / negative_count,
                seed=42
            )

            balanced_df = positive_df.union(negative_df)
            logger.info(f"  Undersampled to {balanced_df.count():,} samples")

            return balanced_df


        elif method == "weights":

            logger.info("  Using class weights in Logistic Regression")

            w0 = class_analysis["recommended_class_weights"][0]

            w1 = class_analysis["recommended_class_weights"][1]

            train_df = train_df.withColumn(

                "class_weight",

                F.when(F.col("converted") == 1, F.lit(w1))

                .otherwise(F.lit(w0))

            )

            return train_df

        else:
            logger.warning(f"Unknown imbalance method: {method}, using original data")
            return train_df

    def train_model(self, pipeline: Pipeline, train_df: DataFrame) -> object:
        """
        Train the ML model

        Args:
            pipeline: ML pipeline
            train_df: Training DataFrame

        Returns:
            object: Trained pipeline model
        """
        logger.info("🚂 Training Logistic Regression model...")

        try:
            # Fit the pipeline
            model = pipeline.fit(train_df)
            logger.info("✅ Model training completed successfully")

            # Extract trained Logistic Regression
            lr_model = model.stages[-1]  # Last stage is LR
            logger.info(f"📊 Model coefficients: {len(lr_model.coefficients)} features")
            logger.info(f"📊 Model intercept: {lr_model.intercept:.4f}")

            return model

        except Exception as e:
            logger.error(f"❌ Model training failed: {e}")
            raise

    def evaluate_model(self, model: object, test_df: DataFrame) -> Dict:
        """
        Comprehensive model evaluation

        Args:
            model: Trained model
            test_df: Test DataFrame

        Returns:
            Dict: Evaluation metrics
        """
        logger.info("📈 Evaluating model performance...")

        try:
            # Make predictions
            predictions = model.transform(test_df)

            # Cache for efficiency
            predictions.cache()

            # Binary classification evaluators
            auc_roc_evaluator = BinaryClassificationEvaluator(
                labelCol="converted",
                rawPredictionCol="rawPrediction",
                metricName="areaUnderROC"
            )

            auc_pr_evaluator = BinaryClassificationEvaluator(
                labelCol="converted",
                rawPredictionCol="rawPrediction",
                metricName="areaUnderPR"
            )

            # Multiclass evaluators
            accuracy_evaluator = MulticlassClassificationEvaluator(
                labelCol="converted",
                predictionCol="prediction",
                metricName="accuracy"
            )

            f1_evaluator = MulticlassClassificationEvaluator(
                labelCol="converted",
                predictionCol="prediction",
                metricName="f1"
            )

            precision_evaluator = MulticlassClassificationEvaluator(
                labelCol="converted",
                predictionCol="prediction",
                metricName="weightedPrecision"
            )

            recall_evaluator = MulticlassClassificationEvaluator(
                labelCol="converted",
                predictionCol="prediction",
                metricName="weightedRecall"
            )

            # Calculate metrics
            auc_roc = auc_roc_evaluator.evaluate(predictions)
            auc_pr = auc_pr_evaluator.evaluate(predictions)
            accuracy = accuracy_evaluator.evaluate(predictions)
            f1_score = f1_evaluator.evaluate(predictions)
            precision = precision_evaluator.evaluate(predictions)
            recall = recall_evaluator.evaluate(predictions)

            # Confusion matrix
            confusion_matrix = predictions.groupBy("converted", "prediction").count().collect()

            # Parse confusion matrix
            cm = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
            for row in confusion_matrix:
                actual = row["converted"]
                predicted = row["prediction"]
                count = row["count"]

                if actual == 1 and predicted == 1:
                    cm["TP"] = count
                elif actual == 0 and predicted == 0:
                    cm["TN"] = count
                elif actual == 0 and predicted == 1:
                    cm["FP"] = count
                elif actual == 1 and predicted == 0:
                    cm["FN"] = count

            # Additional metrics from confusion matrix
            total_predictions = sum(cm.values())

            if cm["TP"] + cm["FP"] > 0:
                precision_manual = cm["TP"] / (cm["TP"] + cm["FP"])
            else:
                precision_manual = 0.0

            if cm["TP"] + cm["FN"] > 0:
                recall_manual = cm["TP"] / (cm["TP"] + cm["FN"])
            else:
                recall_manual = 0.0

            if precision_manual + recall_manual > 0:
                f1_manual = 2 * (precision_manual * recall_manual) / (precision_manual + recall_manual)
            else:
                f1_manual = 0.0

            # Compile evaluation results
            evaluation_results = {
                'auc_roc': auc_roc,
                'auc_pr': auc_pr,
                'accuracy': accuracy,
                'f1_score': f1_score,
                'precision': precision,
                'recall': recall,
                'confusion_matrix': cm,
                'manual_metrics': {
                    'precision': precision_manual,
                    'recall': recall_manual,
                    'f1_score': f1_manual
                },
                'total_predictions': total_predictions,
                'test_samples': test_df.count()
            }

            # Log results
            logger.info("📊 Model Evaluation Results:")
            logger.info(f"  • AUC-ROC: {auc_roc:.4f}")
            logger.info(f"  • AUC-PR: {auc_pr:.4f}")
            logger.info(f"  • Accuracy: {accuracy:.4f}")
            logger.info(f"  • F1-Score: {f1_score:.4f}")
            logger.info(f"  • Precision: {precision:.4f}")
            logger.info(f"  • Recall: {recall:.4f}")

            logger.info(f"📊 Confusion Matrix:")
            logger.info(f"  • True Positives (TP): {cm['TP']}")
            logger.info(f"  • True Negatives (TN): {cm['TN']}")
            logger.info(f"  • False Positives (FP): {cm['FP']}")
            logger.info(f"  • False Negatives (FN): {cm['FN']}")

            return evaluation_results, predictions

        except Exception as e:
            logger.error(f"❌ Model evaluation failed: {e}")
            raise

    def save_model_and_results(self, model: object, evaluation_results: Dict,
                              predictions: DataFrame, class_analysis: Dict,
                              feature_columns: List[str]) -> None:
        """
        Save trained model and evaluation results

        Args:
            model: Trained model
            evaluation_results: Evaluation metrics
            predictions: Predictions DataFrame
            class_analysis: Class distribution analysis
            feature_columns: List of feature columns used
        """
        logger.info("💾 Saving model and results...")

        # Create output directories
        model_dir = "models/lr_baseline"
        results_dir = "results"
        os.makedirs(model_dir, exist_ok=True)
        os.makedirs(results_dir, exist_ok=True)

        # Save model
        model_path = f"{model_dir}/baseline_lr_model_{self.timestamp}"
        model.write().overwrite().save(model_path)
        logger.info(f"✅ Model saved to: {model_path}")

        # Prepare comprehensive results
        comprehensive_results = {
            "pipeline": "baseline_logistic_regression",
            "timestamp": self.timestamp,
            "model_info": {
                "model_type": "LogisticRegression",
                "features_count": len(feature_columns),
                "features_used": feature_columns,
                "regularization": {
                    "regParam": 0.01,
                    "elasticNetParam": 0.5
                },
                "maxIter": 100
            },
            "class_distribution": class_analysis,
            "evaluation_metrics": evaluation_results,
            "model_path": model_path
        }

        # Save comprehensive results
        results_path = f"{results_dir}/baseline_metrics_{self.timestamp}.json"
        with open(results_path, 'w') as f:
            json.dump(comprehensive_results, f, indent=2, default=str)
        logger.info(f"✅ Results saved to: {results_path}")

        # Save sample predictions (first 1000 rows)
        sample_predictions = predictions.select(
            "user_session", "converted", "prediction", "probability"
        ).limit(1000)

        predictions_path = f"{results_dir}/sample_predictions_{self.timestamp}.parquet"
        sample_predictions.write.mode("overwrite").parquet(predictions_path)
        logger.info(f"✅ Sample predictions saved to: {predictions_path}")

        # Save feature importance (coefficients)
        lr_model = model.stages[-1]
        feature_importance = []

        for i, feature in enumerate(feature_columns):
            if i < len(lr_model.coefficients):
                importance = {
                    "feature": feature,
                    "coefficient": float(lr_model.coefficients[i]),
                    "abs_coefficient": abs(float(lr_model.coefficients[i]))
                }
                feature_importance.append(importance)

        # Sort by absolute coefficient value
        feature_importance.sort(key=lambda x: x["abs_coefficient"], reverse=True)

        importance_path = f"{results_dir}/feature_importance_{self.timestamp}.json"
        with open(importance_path, 'w') as f:
            json.dump({
                "model_intercept": float(lr_model.intercept),
                "feature_importance": feature_importance
            }, f, indent=2)
        logger.info(f"✅ Feature importance saved to: {importance_path}")

        # Print top 10 most important features
        logger.info("📊 Top 10 Most Important Features:")
        for i, feat in enumerate(feature_importance[:10], 1):
            logger.info(f"  {i:2d}. {feat['feature']}: {feat['coefficient']:+.4f}")

    def run_baseline_training(self, train_path: str = "processed/model_input/train.parquet",
                            test_path: str = "processed/model_input/test.parquet") -> Dict:
        """
        Run complete baseline model training pipeline

        Args:
            train_path: Path to training data
            test_path: Path to test data

        Returns:
            Dict: Complete training results
        """
        logger.info("🚀 Starting Baseline Logistic Regression Training...")
        logger.info(f"Training data: {train_path}")
        logger.info(f"Test data: {test_path}")

        logger.info("\n" + "="*60)
        logger.info("BASELINE LOGISTIC REGRESSION TRAINING")
        logger.info("="*60)

        # Step 1: Load data
        train_df, test_df = self.load_data(train_path, test_path)

        # Step 2: Prepare features
        train_cleaned, test_cleaned, feature_columns = self.prepare_features(train_df, test_df)

        # Step 3: Analyze class distribution
        class_analysis = self.analyze_class_distribution(train_cleaned)

        # Step 4: Handle class imbalance
        train_balanced = self.handle_class_imbalance(train_cleaned, class_analysis, method="weights")

        # Step 5: Create ML pipeline
        pipeline = self.create_ml_pipeline(feature_columns, class_analysis['recommended_class_weights'])

        # Step 6: Train model
        model = self.train_model(pipeline, train_balanced)

        # Step 7: Evaluate model
        evaluation_results, predictions = self.evaluate_model(model, test_cleaned)

        # Step 8: Save results
        self.save_model_and_results(model, evaluation_results, predictions, class_analysis, feature_columns)

        logger.info("\n" + "="*60)
        logger.info("✅ BASELINE MODEL TRAINING COMPLETED")
        logger.info("="*60)

        # Return comprehensive results
        return {
            'class_analysis': class_analysis,
            'evaluation_results': evaluation_results,
            'feature_count': len(feature_columns),
            'model_timestamp': self.timestamp
        }

def main():
    """Main function for baseline model training"""
    # Default paths
    default_train = "processed/model_input/train.parquet"
    default_test = "processed/model_input/test.parquet"

    train_path = sys.argv[1] if len(sys.argv) > 1 else default_train
    test_path = sys.argv[2] if len(sys.argv) > 2 else default_test

    # Check if files exist
    if not os.path.exists(train_path):
        logger.error(f"❌ Training data not found: {train_path}")
        logger.info("Run the complete pipeline first:")
        logger.info("  python run_complete_pipeline.py 'archive/train/*.csv'")
        sys.exit(1)

    if not os.path.exists(test_path):
        logger.error(f"❌ Test data not found: {test_path}")
        sys.exit(1)

    # Initialize baseline model trainer
    baseline_trainer = BaselineLogisticRegression()

    try:
        # Run baseline training
        results = baseline_trainer.run_baseline_training(train_path, test_path)

        logger.info("\n🎉 Baseline Logistic Regression training completed successfully!")
        logger.info(f"📊 Model Performance Summary:")
        logger.info(f"  • AUC-ROC: {results['evaluation_results']['auc_roc']:.4f}")
        logger.info(f"  • AUC-PR: {results['evaluation_results']['auc_pr']:.4f}")
        logger.info(f"  • F1-Score: {results['evaluation_results']['f1_score']:.4f}")
        logger.info(f"  • Features Used: {results['feature_count']}")

        confusion = results['evaluation_results']['confusion_matrix']
        logger.info(f"  • Confusion Matrix: TP={confusion['TP']}, TN={confusion['TN']}, FP={confusion['FP']}, FN={confusion['FN']}")

    except Exception as e:
        logger.error(f"❌ Baseline model training failed: {e}")
        sys.exit(1)

    finally:
        baseline_trainer.spark.stop()

if __name__ == "__main__":
    main()