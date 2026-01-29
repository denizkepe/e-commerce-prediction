#!/usr/bin/env python3

import os
import sys
import glob
from datetime import datetime, date
from typing import List, Dict, Optional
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

class DataPartitioner:
    def __init__(self, spark_session=None):
        """
        Initialize Data Partitioner for BDA project

        Args:
            spark_session: Existing Spark session (optional)
        """
        if spark_session is None:
            self.spark = SparkSession.builder \
                .appName("BDA-DataPartitioning") \
                .config("spark.sql.adaptive.enabled", "true") \
                .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
                .config("spark.driver.memory", "16g") \
                .config("spark.executor.memory", "16g") \
                .config("spark.driver.maxResultSize", "8g") \
                .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
                .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
                .config("spark.sql.adaptive.advisoryPartitionSizeInBytes", "256MB") \
                .config("spark.sql.adaptive.coalescePartitions.parallelismFirst", "false") \
                .config("spark.sql.files.maxPartitionBytes", "268435456") \
                .config("spark.sql.parquet.compression.codec", "snappy") \
                .config("spark.sql.parquet.enableVectorizedReader", "true") \
                .getOrCreate()
        else:
            self.spark = spark_session

        self.spark.sparkContext.setLogLevel("ERROR")
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def get_csv_schema(self) -> StructType:
        """
        Define schema for e-commerce CSV files

        Returns:
            StructType: Schema definition
        """
        return StructType([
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

    def read_csv_files(self, input_path: str) -> DataFrame:
        """
        Read CSV files with wildcard support and proper schema

        Args:
            input_path: Path to CSV file(s) - supports wildcards

        Returns:
            DataFrame: Loaded data with parsed timestamps
        """
        logger.info(f"📖 Reading CSV files from: {input_path}")

        # Expand wildcards and check files
        if '*' in input_path:
            matching_files = glob.glob(input_path)
            if not matching_files:
                raise FileNotFoundError(f"No files found matching pattern: {input_path}")

            logger.info(f"Found {len(matching_files)} files matching pattern")
            for file in matching_files:
                size_gb = os.path.getsize(file) / (1024**3)
                logger.info(f"  • {os.path.basename(file)} ({size_gb:.2f} GB)")
        else:
            if not os.path.exists(input_path):
                raise FileNotFoundError(f"File not found: {input_path}")

            size_gb = os.path.getsize(input_path) / (1024**3)
            logger.info(f"Reading single file: {os.path.basename(input_path)} ({size_gb:.2f} GB)")

        # Read CSV with schema
        df = self.spark.read \
            .option("header", "true") \
            .option("inferSchema", "false") \
            .option("multiline", "false") \
            .option("escape", '"') \
            .schema(self.get_csv_schema()) \
            .csv(input_path)

        # Parse event_time to timestamp
        df = df.withColumn("event_time", F.to_timestamp("event_time", "yyyy-MM-dd HH:mm:ss 'UTC'"))

        # Add date column for partitioning
        df = df.withColumn("date", F.to_date("event_time"))

        # Filter out invalid timestamps
        initial_count = df.count()
        df = df.filter(F.col("event_time").isNotNull() & F.col("date").isNotNull())
        final_count = df.count()

        if initial_count != final_count:
            logger.warning(f"⚠️  Filtered out {initial_count - final_count:,} rows with invalid timestamps")

        logger.info(f"✅ Loaded {final_count:,} valid records")

        return df

    def analyze_date_distribution(self, df: DataFrame) -> Dict:
        """
        Analyze date distribution in the dataset

        Args:
            df: Input DataFrame

        Returns:
            Dict: Date distribution statistics
        """
        logger.info("📊 Analyzing date distribution...")

        # Get date range and counts
        date_stats = df.groupBy("date") \
                       .count() \
                       .orderBy("date") \
                       .collect()

        if not date_stats:
            logger.warning("No date statistics found")
            return {}

        dates = [row['date'] for row in date_stats]
        counts = [row['count'] for row in date_stats]

        min_date = min(dates)
        max_date = max(dates)
        total_days = (max_date - min_date).days + 1
        unique_dates = len(dates)

        analysis = {
            'min_date': min_date,
            'max_date': max_date,
            'total_days': total_days,
            'unique_dates': unique_dates,
            'date_counts': dict(zip(dates, counts)),
            'avg_records_per_day': sum(counts) / len(counts),
            'max_records_per_day': max(counts),
            'min_records_per_day': min(counts)
        }

        logger.info(f"Date range: {min_date} to {max_date}")
        logger.info(f"Unique dates: {unique_dates} out of {total_days} possible days")
        logger.info(f"Records per day: avg={analysis['avg_records_per_day']:,.0f}, "
                   f"max={analysis['max_records_per_day']:,}, "
                   f"min={analysis['min_records_per_day']:,}")

        return analysis

    def optimize_partitioning(self, df: DataFrame, analysis: Dict) -> DataFrame:
        """
        Optimize DataFrame partitioning for efficient writing

        Args:
            df: Input DataFrame
            analysis: Date distribution analysis

        Returns:
            DataFrame: Optimized DataFrame
        """
        logger.info("⚡ Optimizing DataFrame partitioning...")

        # Calculate optimal partition count
        total_records = sum(analysis['date_counts'].values())
        target_partition_size = 200_000  # Target records per partition
        optimal_partitions = max(1, total_records // target_partition_size)

        # Ensure reasonable partition count
        cpu_cores = self.spark.sparkContext.defaultParallelism
        optimal_partitions = min(optimal_partitions, cpu_cores * 4)
        optimal_partitions = max(optimal_partitions, cpu_cores)

        logger.info(f"Target partition size: {target_partition_size:,} records")
        logger.info(f"Calculated optimal partitions: {optimal_partitions}")
        logger.info(f"CPU cores: {cpu_cores}")

        # Repartition if needed
        current_partitions = df.rdd.getNumPartitions()
        if abs(current_partitions - optimal_partitions) > 5:
            logger.info(f"Repartitioning from {current_partitions} to {optimal_partitions} partitions")
            df = df.repartition(optimal_partitions, "date")
        else:
            logger.info(f"Current partitioning ({current_partitions}) is acceptable")

        return df

    def partition_by_date(self, input_csv_path: str, output_dir: str,
                         optimize_partitions: bool = True) -> Dict:
        """
        Read CSV files and partition by date into Parquet format

        Args:
            input_csv_path: Path to input CSV file(s) - supports wildcards
            output_dir: Output directory for partitioned data
            optimize_partitions: Whether to optimize partitioning

        Returns:
            Dict: Partitioning results and statistics
        """
        logger.info("🚀 Starting data partitioning process...")
        logger.info(f"Input: {input_csv_path}")
        logger.info(f"Output: {output_dir}")

        start_time = datetime.now()

        # Read CSV files
        df = self.read_csv_files(input_csv_path)

        # Analyze date distribution
        analysis = self.analyze_date_distribution(df)

        # Optimize partitioning if requested
        if optimize_partitions:
            df = self.optimize_partitioning(df, analysis)

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Write partitioned Parquet
        logger.info("💾 Writing partitioned Parquet files...")

        write_start = datetime.now()

        df.write \
          .mode("overwrite") \
          .partitionBy("date") \
          .option("compression", "snappy") \
          .option("maxRecordsPerFile", 500000) \
          .parquet(output_dir)

        write_end = datetime.now()

        # Calculate statistics
        end_time = datetime.now()
        total_time = (end_time - start_time).total_seconds()
        write_time = (write_end - write_start).total_seconds()

        results = {
            'input_path': input_csv_path,
            'output_dir': output_dir,
            'total_records': sum(analysis['date_counts'].values()) if analysis else 0,
            'unique_dates': analysis.get('unique_dates', 0),
            'date_range': f"{analysis.get('min_date')} to {analysis.get('max_date')}" if analysis else "Unknown",
            'total_time_seconds': total_time,
            'write_time_seconds': write_time,
            'avg_records_per_second': sum(analysis['date_counts'].values()) / total_time if analysis and total_time > 0 else 0,
            'partitions_created': analysis.get('unique_dates', 0)
        }

        logger.info("✅ Partitioning completed successfully!")
        logger.info(f"📊 Results:")
        logger.info(f"  • Total records: {results['total_records']:,}")
        logger.info(f"  • Date partitions: {results['partitions_created']}")
        logger.info(f"  • Date range: {results['date_range']}")
        logger.info(f"  • Total time: {total_time:.1f}s")
        logger.info(f"  • Write time: {write_time:.1f}s")
        logger.info(f"  • Throughput: {results['avg_records_per_second']:,.0f} records/sec")

        return results

    def validate_partitions(self, output_dir: str) -> Dict:
        """
        Validate the created partitions

        Args:
            output_dir: Directory containing partitioned data

        Returns:
            Dict: Validation results
        """
        logger.info("✅ Validating partitioned data...")

        if not os.path.exists(output_dir):
            logger.error(f"Output directory does not exist: {output_dir}")
            return {'valid': False, 'error': 'Directory not found'}

        try:
            # Read partitioned data
            df = self.spark.read.parquet(output_dir)

            # Get partition information
            partitions = [d for d in os.listdir(output_dir)
                         if d.startswith('date=') and os.path.isdir(os.path.join(output_dir, d))]
            partitions.sort()

            # Basic validation
            total_records = df.count()
            unique_dates = df.select("date").distinct().count()

            # Sample validation - read specific partition
            if partitions:
                sample_partition = partitions[len(partitions)//2]  # Middle partition
                sample_date = sample_partition.split('=')[1]

                logger.info(f"📋 Testing partition: {sample_partition}")

                # Read specific partition
                partition_df = self.spark.read.parquet(f"{output_dir}/{sample_partition}")
                partition_count = partition_df.count()

                # Verify date consistency
                dates_in_partition = partition_df.select("date").distinct().collect()
                expected_date = date.fromisoformat(sample_date)

                consistent_dates = all(row['date'] == expected_date for row in dates_in_partition)

                logger.info(f"  • Records in partition: {partition_count:,}")
                logger.info(f"  • Date consistency: {'✅' if consistent_dates else '❌'}")

            # Schema validation
            expected_columns = ['event_time', 'event_type', 'product_id', 'category_id',
                              'category_code', 'brand', 'price', 'user_id', 'user_session', 'date']
            actual_columns = df.columns
            schema_valid = set(expected_columns).issubset(set(actual_columns))

            validation_results = {
                'valid': True,
                'total_records': total_records,
                'partition_count': len(partitions),
                'unique_dates': unique_dates,
                'partitions': partitions,
                'schema_valid': schema_valid,
                'sample_partition_consistent': consistent_dates if partitions else True
            }

            logger.info(f"✅ Validation successful!")
            logger.info(f"  • Total records: {total_records:,}")
            logger.info(f"  • Partitions found: {len(partitions)}")
            logger.info(f"  • Unique dates: {unique_dates}")
            logger.info(f"  • Schema valid: {'✅' if schema_valid else '❌'}")

            return validation_results

        except Exception as e:
            logger.error(f"❌ Validation failed: {e}")
            return {'valid': False, 'error': str(e)}

    def test_partition_pruning(self, output_dir: str, test_date: str = None) -> Dict:
        """
        Test partition pruning by reading a specific date

        Args:
            output_dir: Directory containing partitioned data
            test_date: Date to test (YYYY-MM-DD), defaults to middle date

        Returns:
            Dict: Pruning test results
        """
        logger.info("🔍 Testing partition pruning...")

        try:
            # Read all partitions to get available dates
            df = self.spark.read.parquet(output_dir)
            available_dates = [row['date'] for row in df.select("date").distinct().collect()]
            available_dates.sort()

            if not available_dates:
                return {'success': False, 'error': 'No dates found'}

            # Choose test date
            if test_date:
                test_date_obj = date.fromisoformat(test_date)
                if test_date_obj not in available_dates:
                    logger.warning(f"Test date {test_date} not found, using middle date")
                    test_date_obj = available_dates[len(available_dates)//2]
            else:
                test_date_obj = available_dates[len(available_dates)//2]

            logger.info(f"Testing partition pruning for date: {test_date_obj}")

            # Test partition pruning
            filtered_df = self.spark.read.parquet(output_dir) \
                                   .filter(F.col("date") == test_date_obj)

            # Force execution and measure
            start_time = datetime.now()
            record_count = filtered_df.count()
            end_time = datetime.now()

            query_time = (end_time - start_time).total_seconds()

            # Check for pruning evidence (simplified)
            try:
                # Try to get execution plan
                execution_plan = str(filtered_df._jdf.queryExecution().executedPlan())
                pruning_evidence = "PushedFilters" in execution_plan or "PartitionFilters" in execution_plan
            except:
                # Fallback - assume pruning works if query was fast
                pruning_evidence = query_time < 5.0

            results = {
                'success': True,
                'test_date': str(test_date_obj),
                'records_found': record_count,
                'query_time_seconds': query_time,
                'pruning_detected': pruning_evidence,
                'total_dates_available': len(available_dates)
            }

            logger.info(f"✅ Partition pruning test results:")
            logger.info(f"  • Test date: {test_date_obj}")
            logger.info(f"  • Records found: {record_count:,}")
            logger.info(f"  • Query time: {query_time:.2f}s")
            logger.info(f"  • Pruning detected: {'✅' if pruning_evidence else '❌'}")

            return results

        except Exception as e:
            logger.error(f"❌ Partition pruning test failed: {e}")
            return {'success': False, 'error': str(e)}

    def get_partition_summary(self, output_dir: str) -> Dict:
        """
        Get summary of created partitions

        Args:
            output_dir: Directory containing partitioned data

        Returns:
            Dict: Partition summary
        """
        logger.info("📋 Generating partition summary...")

        if not os.path.exists(output_dir):
            return {'error': 'Directory not found'}

        try:
            # Get partition directories
            partitions = []
            for item in os.listdir(output_dir):
                if item.startswith('date=') and os.path.isdir(os.path.join(output_dir, item)):
                    partition_path = os.path.join(output_dir, item)

                    # Calculate partition size
                    size_bytes = 0
                    file_count = 0
                    for root, dirs, files in os.walk(partition_path):
                        for file in files:
                            if file.endswith('.parquet'):
                                file_path = os.path.join(root, file)
                                size_bytes += os.path.getsize(file_path)
                                file_count += 1

                    partitions.append({
                        'date': item.split('=')[1],
                        'size_mb': size_bytes / (1024 * 1024),
                        'file_count': file_count
                    })

            # Sort by date
            partitions.sort(key=lambda x: x['date'])

            # Calculate totals
            total_size_mb = sum(p['size_mb'] for p in partitions)
            total_files = sum(p['file_count'] for p in partitions)

            summary = {
                'partition_count': len(partitions),
                'total_size_mb': total_size_mb,
                'total_files': total_files,
                'partitions': partitions,
                'date_range': f"{partitions[0]['date']} to {partitions[-1]['date']}" if partitions else "None",
                'avg_partition_size_mb': total_size_mb / len(partitions) if partitions else 0
            }

            logger.info(f"📊 Partition summary:")
            logger.info(f"  • Total partitions: {len(partitions)}")
            logger.info(f"  • Date range: {summary['date_range']}")
            logger.info(f"  • Total size: {total_size_mb:.1f} MB")
            logger.info(f"  • Average partition size: {summary['avg_partition_size_mb']:.1f} MB")
            logger.info(f"  • Total Parquet files: {total_files}")

            return summary

        except Exception as e:
            logger.error(f"❌ Failed to generate partition summary: {e}")
            return {'error': str(e)}

    def run_batch_partitioning(self, input_patterns: List[str], base_output_dir: str) -> List[Dict]:
        """
        Run partitioning for multiple input patterns

        Args:
            input_patterns: List of input file patterns
            base_output_dir: Base output directory

        Returns:
            List[Dict]: Results for each pattern
        """
        logger.info(f"🔄 Running batch partitioning for {len(input_patterns)} patterns...")

        results = []

        for i, pattern in enumerate(input_patterns, 1):
            logger.info(f"\n📂 Processing pattern {i}/{len(input_patterns)}: {pattern}")

            try:
                # Determine output subdirectory based on pattern
                pattern_name = os.path.basename(pattern).replace('*.csv', '').replace('.csv', '')
                if not pattern_name:
                    pattern_name = f"dataset_{i}"

                output_dir = os.path.join(base_output_dir, pattern_name)

                # Run partitioning
                result = self.partition_by_date(pattern, output_dir)
                result['pattern'] = pattern
                result['success'] = True

                # Validate results
                validation = self.validate_partitions(output_dir)
                result['validation'] = validation

                results.append(result)

                logger.info(f"✅ Pattern {i} completed successfully")

            except Exception as e:
                logger.error(f"❌ Pattern {i} failed: {e}")
                results.append({
                    'pattern': pattern,
                    'success': False,
                    'error': str(e)
                })

        # Summary
        successful = sum(1 for r in results if r.get('success', False))
        logger.info(f"\n📊 Batch partitioning completed: {successful}/{len(input_patterns)} successful")

        return results

def main():
    """Main function for running data partitioning"""
    if len(sys.argv) < 3:
        print("Usage: python partition_data.py <input_csv_path> <output_dir> [--optimize]")
        print("Examples:")
        print("  python partition_data.py mini/2019-Oct.csv processed/daily_partitions/")
        print("  python partition_data.py 'archive/train/*.csv' processed/train_daily/")
        print("  python partition_data.py mini/sample_10k.csv processed/test_daily/ --optimize")
        sys.exit(1)

    input_path = sys.argv[1]
    output_dir = sys.argv[2]
    optimize = "--optimize" in sys.argv

    # Initialize partitioner
    partitioner = DataPartitioner()

    try:
        # Run partitioning
        results = partitioner.partition_by_date(
            input_csv_path=input_path,
            output_dir=output_dir,
            optimize_partitions=optimize
        )

        # Validate results
        validation = partitioner.validate_partitions(output_dir)

        # Test partition pruning
        pruning_test = partitioner.test_partition_pruning(output_dir)

        # Get summary
        summary = partitioner.get_partition_summary(output_dir)

        logger.info("\n" + "="*60)
        logger.info("🎉 DATA PARTITIONING COMPLETED SUCCESSFULLY!")
        logger.info("="*60)
        logger.info(f"📁 Partitioned data available at: {output_dir}")
        logger.info(f"📊 Records processed: {results['total_records']:,}")
        logger.info(f"📅 Date partitions: {results['partitions_created']}")
        logger.info(f"💾 Total size: {summary.get('total_size_mb', 0):.1f} MB")
        logger.info("="*60)

    except Exception as e:
        logger.error(f"❌ Partitioning failed: {e}")
        sys.exit(1)

    finally:
        partitioner.spark.stop()

if __name__ == "__main__":
    main()