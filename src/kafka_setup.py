#!/usr/bin/env python3

import os
import sys
import json
import time
from datetime import datetime
from typing import List, Dict, Optional
from kafka import KafkaProducer, KafkaConsumer, KafkaAdminClient
from kafka.admin import ConfigResource, ConfigResourceType, NewTopic
from kafka.errors import TopicAlreadyExistsError, KafkaError
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class KafkaTopicManager:
    def __init__(self, bootstrap_servers: str = "localhost:9092"):
        """
        Initialize Kafka Topic Manager

        Args:
            bootstrap_servers: Kafka broker addresses
        """
        self.bootstrap_servers = bootstrap_servers
        self.admin_client = None
        self.producer = None
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Initialize admin client
        try:
            self.admin_client = KafkaAdminClient(
                bootstrap_servers=self.bootstrap_servers,
                client_id='kafka_setup_admin',
                request_timeout_ms=10000,
                api_version=(2, 0, 0)
            )
            logger.info(f"✅ Connected to Kafka cluster at {self.bootstrap_servers}")
        except Exception as e:
            logger.error(f"❌ Failed to connect to Kafka: {e}")
            raise

    def get_topic_configurations(self) -> List[Dict]:
        """
        Define all Kafka topics needed for BDA project

        Returns:
            List of topic configurations
        """
        topics = [
            {
                'name': 'user-events',
                'partitions': 10,
                'replication_factor': 1,
                'description': 'Raw user interaction events streamed from historical or live sources',
                'config': {
                    'retention.ms': '604800000',  # 7 days
                    'segment.ms': '86400000',     # 1 day
                    'cleanup.policy': 'delete',
                    'compression.type': 'snappy',
                    'max.message.bytes': '1048576'  # 1MB
                }
            },
            {
                'name': 'purchase-predictions',
                'partitions': 5,
                'replication_factor': 1,
                'description': 'Model prediction outputs with purchase probabilities',
                'config': {
                    'retention.ms': '259200000',  # 3 days
                    'segment.ms': '43200000',     # 12 hours
                    'cleanup.policy': 'delete',
                    'compression.type': 'lz4',
                    'max.message.bytes': '524288'  # 512KB
                }
            },
            {
                'name': 'campaign-triggers',
                'partitions': 3,
                'replication_factor': 1,
                'description': 'High-confidence predictions triggering marketing actions',
                'config': {
                    'retention.ms': '2592000000',  # 30 days
                    'segment.ms': '86400000',      # 1 day
                    'cleanup.policy': 'delete',
                    'compression.type': 'lz4',
                    'max.message.bytes': '262144'  # 256KB
                }
            },
            {
                'name': 'monitoring-metrics',
                'partitions': 1,
                'replication_factor': 1,
                'description': 'Latency, throughput and system health metrics',
                'config': {
                    'retention.ms': '86400000',   # 1 day
                    'segment.ms': '3600000',      # 1 hour
                    'cleanup.policy': 'delete',
                    'compression.type': 'gzip',
                    'max.message.bytes': '131072'  # 128KB
                }
            },
            {
                'name': 'dead-letter-queue',
                'partitions': 1,
                'replication_factor': 1,
                'description': 'Failed or invalid messages for debugging and monitoring',
                'config': {
                    'retention.ms': '1209600000',  # 14 days
                    'segment.ms': '86400000',      # 1 day
                    'cleanup.policy': 'delete',
                    'compression.type': 'gzip',
                    'max.message.bytes': '1048576'  # 1MB
                }
            },
            {
                'name': 'model-training-events',
                'partitions': 3,
                'replication_factor': 1,
                'description': 'Training data updates and model retraining triggers',
                'config': {
                    'retention.ms': '604800000',  # 7 days
                    'segment.ms': '86400000',     # 1 day
                    'cleanup.policy': 'delete',
                    'compression.type': 'snappy',
                    'max.message.bytes': '524288'  # 512KB
                }
            }
        ]

        return topics

    def check_topic_exists(self, topic_name: str) -> bool:
        """
        Check if a topic already exists

        Args:
            topic_name: Name of the topic to check

        Returns:
            True if topic exists, False otherwise
        """
        try:
            metadata = self.admin_client.describe_topics([topic_name])
            return topic_name in metadata
        except Exception:
            return False

    def create_topics(self, topics: List[Dict], timeout_ms: int = 30000) -> Dict[str, bool]:
        """
        Create Kafka topics with idempotent behavior

        Args:
            topics: List of topic configurations
            timeout_ms: Timeout for topic creation

        Returns:
            Dictionary with topic creation results
        """
        logger.info("🔨 Creating Kafka topics for BDA project...")

        results = {}
        new_topics = []

        for topic_config in topics:
            topic_name = topic_config['name']

            # Check if topic already exists
            if self.check_topic_exists(topic_name):
                logger.info(f"📋 Topic '{topic_name}' already exists - skipping")
                results[topic_name] = True
                continue

            # Prepare new topic
            new_topic = NewTopic(
                name=topic_name,
                num_partitions=topic_config['partitions'],
                replication_factor=topic_config['replication_factor'],
                topic_configs=topic_config.get('config', {})
            )
            new_topics.append(new_topic)
            logger.info(f"📝 Prepared topic '{topic_name}' for creation")

        # Create topics if any are new
        if new_topics:
            try:
                logger.info(f"🚀 Creating {len(new_topics)} new topics...")
                create_result = self.admin_client.create_topics(
                    new_topics=new_topics,
                    timeout_ms=timeout_ms,
                    validate_only=False
                )

                # Wait for creation and check results
                for topic_name, future in create_result.items():
                    try:
                        future.result()  # Block until topic is created
                        logger.info(f"✅ Topic '{topic_name}' created successfully")
                        results[topic_name] = True
                    except TopicAlreadyExistsError:
                        logger.info(f"📋 Topic '{topic_name}' already exists")
                        results[topic_name] = True
                    except Exception as e:
                        logger.error(f"❌ Failed to create topic '{topic_name}': {e}")
                        results[topic_name] = False

            except Exception as e:
                logger.error(f"❌ Failed to create topics: {e}")
                for new_topic in new_topics:
                    results[new_topic.name] = False

        return results

    def validate_topics(self, topics: List[Dict]) -> Dict[str, Dict]:
        """
        Validate that topics exist with correct configuration

        Args:
            topics: List of topic configurations to validate

        Returns:
            Validation results for each topic
        """
        logger.info("✅ Validating topic configurations...")

        validation_results = {}

        try:
            # Get existing topics
            existing_topics = self.admin_client.list_topics().topics

            for topic_config in topics:
                topic_name = topic_config['name']
                result = {
                    'exists': topic_name in existing_topics,
                    'partitions_match': False,
                    'config_validated': False
                }

                if result['exists']:
                    # Get topic metadata
                    try:
                        metadata = self.admin_client.describe_topics([topic_name])
                        topic_metadata = metadata[topic_name]

                        # Check partition count
                        actual_partitions = len(topic_metadata.partitions)
                        expected_partitions = topic_config['partitions']
                        result['partitions_match'] = actual_partitions == expected_partitions
                        result['actual_partitions'] = actual_partitions
                        result['expected_partitions'] = expected_partitions

                        # Log validation results
                        if result['partitions_match']:
                            logger.info(f"✅ Topic '{topic_name}': {actual_partitions} partitions ✓")
                        else:
                            logger.warning(f"⚠️  Topic '{topic_name}': Expected {expected_partitions} partitions, found {actual_partitions}")

                        result['config_validated'] = True

                    except Exception as e:
                        logger.error(f"❌ Failed to validate topic '{topic_name}': {e}")
                        result['error'] = str(e)
                else:
                    logger.error(f"❌ Topic '{topic_name}' does not exist")

                validation_results[topic_name] = result

        except Exception as e:
            logger.error(f"❌ Failed to validate topics: {e}")

        return validation_results

    def get_topic_info(self) -> Dict:
        """
        Get detailed information about all topics

        Returns:
            Topic information dictionary
        """
        try:
            topics = self.admin_client.list_topics().topics
            topic_info = {}

            for topic_name in topics:
                metadata = self.admin_client.describe_topics([topic_name])
                if topic_name in metadata:
                    topic_metadata = metadata[topic_name]
                    topic_info[topic_name] = {
                        'partitions': len(topic_metadata.partitions),
                        'partition_details': []
                    }

                    for partition in topic_metadata.partitions:
                        partition_info = {
                            'id': partition.partition,
                            'leader': partition.leader,
                            'replicas': partition.replicas,
                            'isr': partition.isr
                        }
                        topic_info[topic_name]['partition_details'].append(partition_info)

            return topic_info

        except Exception as e:
            logger.error(f"❌ Failed to get topic info: {e}")
            return {}

    def send_test_messages(self, topics: List[Dict]) -> Dict[str, bool]:
        """
        Send test messages to verify topics are working

        Args:
            topics: List of topic configurations

        Returns:
            Test results for each topic
        """
        logger.info("📤 Sending test messages to topics...")

        test_results = {}

        try:
            # Initialize producer
            producer = KafkaProducer(
                bootstrap_servers=self.bootstrap_servers,
                value_serializer=lambda x: json.dumps(x).encode('utf-8'),
                key_serializer=lambda x: str(x).encode('utf-8') if x else None,
                retries=3,
                request_timeout_ms=10000
            )

            for topic_config in topics:
                topic_name = topic_config['name']

                # Prepare test message based on topic type
                test_message = self._generate_test_message(topic_name)

                try:
                    # Send test message
                    future = producer.send(
                        topic_name,
                        key=f"test-{self.timestamp}",
                        value=test_message
                    )

                    # Wait for send to complete
                    record_metadata = future.get(timeout=10)

                    logger.info(f"✅ Test message sent to '{topic_name}' "
                              f"(partition: {record_metadata.partition}, "
                              f"offset: {record_metadata.offset})")
                    test_results[topic_name] = True

                except Exception as e:
                    logger.error(f"❌ Failed to send test message to '{topic_name}': {e}")
                    test_results[topic_name] = False

            producer.flush()
            producer.close()

        except Exception as e:
            logger.error(f"❌ Failed to initialize producer: {e}")
            for topic_config in topics:
                test_results[topic_config['name']] = False

        return test_results

    def _generate_test_message(self, topic_name: str) -> Dict:
        """
        Generate appropriate test message for each topic type

        Args:
            topic_name: Name of the topic

        Returns:
            Test message dictionary
        """
        base_message = {
            'timestamp': datetime.now().isoformat(),
            'test_id': f"test-{self.timestamp}",
            'topic': topic_name
        }

        if topic_name == 'user-events':
            return {
                **base_message,
                'event_time': datetime.now().isoformat(),
                'event_type': 'view',
                'user_id': 12345,
                'user_session': f"test-session-{self.timestamp}",
                'product_id': 67890,
                'category_id': 123,
                'price': 29.99,
                'brand': 'test-brand'
            }
        elif topic_name == 'purchase-predictions':
            return {
                **base_message,
                'user_id': 12345,
                'user_session': f"test-session-{self.timestamp}",
                'prediction_probability': 0.75,
                'confidence_score': 0.82,
                'model_version': '1.0.0',
                'features_used': ['session_length', 'cart_count', 'price_total']
            }
        elif topic_name == 'campaign-triggers':
            return {
                **base_message,
                'user_id': 12345,
                'trigger_type': 'high_probability_purchase',
                'prediction_score': 0.89,
                'recommended_action': 'send_discount_offer',
                'campaign_id': 'test-campaign-001'
            }
        elif topic_name == 'monitoring-metrics':
            return {
                **base_message,
                'metric_name': 'prediction_latency',
                'metric_value': 45.2,
                'metric_unit': 'milliseconds',
                'service_name': 'purchase-prediction-service',
                'host': 'test-host'
            }
        elif topic_name == 'dead-letter-queue':
            return {
                **base_message,
                'original_topic': 'user-events',
                'error_message': 'Test error message',
                'error_code': 'VALIDATION_ERROR',
                'retry_count': 1
            }
        elif topic_name == 'model-training-events':
            return {
                **base_message,
                'event_type': 'training_trigger',
                'model_name': 'purchase_prediction_v2',
                'data_range_start': '2024-01-01',
                'data_range_end': '2024-01-31',
                'trigger_reason': 'scheduled_retrain'
            }
        else:
            return {
                **base_message,
                'message': f'Test message for {topic_name}'
            }

    def consume_test_messages(self, topics: List[Dict], timeout_seconds: int = 30) -> Dict[str, List]:
        """
        Consume test messages to verify topics are readable

        Args:
            topics: List of topic configurations
            timeout_seconds: Timeout for consumption

        Returns:
            Consumed messages for each topic
        """
        logger.info("📥 Consuming test messages from topics...")

        consumed_messages = {}

        for topic_config in topics:
            topic_name = topic_config['name']

            try:
                consumer = KafkaConsumer(
                    topic_name,
                    bootstrap_servers=self.bootstrap_servers,
                    value_deserializer=lambda m: json.loads(m.decode('utf-8')),
                    key_deserializer=lambda m: m.decode('utf-8') if m else None,
                    consumer_timeout_ms=timeout_seconds * 1000,
                    auto_offset_reset='latest'
                )

                messages = []
                start_time = time.time()

                for message in consumer:
                    # Only collect our test messages
                    if (message.value and
                        isinstance(message.value, dict) and
                        message.value.get('test_id', '').startswith(f'test-{self.timestamp}')):

                        messages.append({
                            'key': message.key,
                            'value': message.value,
                            'partition': message.partition,
                            'offset': message.offset
                        })
                        break  # Got our test message

                    # Timeout check
                    if time.time() - start_time > timeout_seconds:
                        break

                consumer.close()
                consumed_messages[topic_name] = messages

                if messages:
                    logger.info(f"✅ Consumed {len(messages)} test message(s) from '{topic_name}'")
                else:
                    logger.warning(f"⚠️  No test messages found in '{topic_name}'")

            except Exception as e:
                logger.error(f"❌ Failed to consume from '{topic_name}': {e}")
                consumed_messages[topic_name] = []

        return consumed_messages

    def generate_topic_report(self, topics: List[Dict], creation_results: Dict,
                            validation_results: Dict, test_results: Dict) -> str:
        """
        Generate comprehensive topic setup report

        Args:
            topics: Topic configurations
            creation_results: Topic creation results
            validation_results: Topic validation results
            test_results: Test message results

        Returns:
            Formatted report string
        """
        report = []
        report.append("="*80)
        report.append("🎯 BIG DATA ANALYTICS - KAFKA TOPICS SETUP REPORT")
        report.append("="*80)
        report.append(f"Timestamp: {self.timestamp}")
        report.append(f"Kafka Cluster: {self.bootstrap_servers}")
        report.append("")

        # Summary
        total_topics = len(topics)
        created_count = sum(1 for result in creation_results.values() if result)
        validated_count = sum(1 for result in validation_results.values()
                            if result.get('exists', False))
        tested_count = sum(1 for result in test_results.values() if result)

        report.append("📊 SUMMARY:")
        report.append(f"   Total Topics: {total_topics}")
        report.append(f"   Created/Existing: {created_count}")
        report.append(f"   Validated: {validated_count}")
        report.append(f"   Test Messages: {tested_count}")
        report.append("")

        # Topic details
        report.append("📋 TOPIC DETAILS:")
        report.append("-" * 80)

        for topic_config in topics:
            topic_name = topic_config['name']
            report.append(f"🏷️  {topic_name}")
            report.append(f"   Description: {topic_config['description']}")
            report.append(f"   Partitions: {topic_config['partitions']}")
            report.append(f"   Replication Factor: {topic_config['replication_factor']}")

            # Creation status
            created = creation_results.get(topic_name, False)
            report.append(f"   Created: {'✅ Yes' if created else '❌ No'}")

            # Validation status
            validation = validation_results.get(topic_name, {})
            exists = validation.get('exists', False)
            report.append(f"   Exists: {'✅ Yes' if exists else '❌ No'}")

            if exists and validation.get('partitions_match', False):
                report.append(f"   Partitions Valid: ✅ Yes")
            elif exists:
                actual = validation.get('actual_partitions', 'unknown')
                expected = validation.get('expected_partitions', 'unknown')
                report.append(f"   Partitions Valid: ❌ No (got {actual}, expected {expected})")

            # Test status
            tested = test_results.get(topic_name, False)
            report.append(f"   Test Messages: {'✅ Sent' if tested else '❌ Failed'}")

            report.append("")

        # Partitioning rationale
        report.append("🎯 PARTITIONING RATIONALE:")
        report.append("-" * 40)
        report.append("• user-events (10p): High-throughput user interactions")
        report.append("• purchase-predictions (5p): Medium-throughput ML outputs")
        report.append("• campaign-triggers (3p): Low-volume critical actions")
        report.append("• monitoring-metrics (1p): Sequential system metrics")
        report.append("• dead-letter-queue (1p): Error handling and debugging")
        report.append("• model-training-events (3p): Model lifecycle management")
        report.append("")

        # Next steps
        report.append("🚀 NEXT STEPS:")
        report.append("-" * 20)
        report.append("1. Verify topics in Kafka UI: http://localhost:8083")
        report.append("2. Start streaming data producers")
        report.append("3. Configure consumer applications")
        report.append("4. Monitor throughput and lag")
        report.append("")

        report.append("="*80)
        report.append("✅ KAFKA TOPICS SETUP COMPLETED")
        report.append("="*80)

        return "\n".join(report)

    def run_full_setup(self, include_tests: bool = True) -> str:
        """
        Run complete Kafka topics setup and validation

        Args:
            include_tests: Whether to run test message send/consume

        Returns:
            Setup report
        """
        logger.info("🚀 Starting Kafka topics setup for BDA project...")

        # Get topic configurations
        topics = self.get_topic_configurations()

        # Create topics
        creation_results = self.create_topics(topics)

        # Wait for topics to be ready
        time.sleep(5)

        # Validate topics
        validation_results = self.validate_topics(topics)

        # Test topics if requested
        test_results = {}
        if include_tests:
            test_results = self.send_test_messages(topics)
            # Could also test consumption here if needed
            # consumed_results = self.consume_test_messages(topics)

        # Generate and print report
        report = self.generate_topic_report(topics, creation_results, validation_results, test_results)
        print(report)

        # Save report to file
        report_file = f"kafka_topics_report_{self.timestamp}.txt"
        with open(report_file, 'w') as f:
            f.write(report)
        logger.info(f"📄 Report saved to {report_file}")

        return report

def main():
    """Main function for running Kafka setup"""
    # Configuration
    kafka_servers = os.getenv('KAFKA_BOOTSTRAP_SERVERS', 'localhost:9092')
    include_tests = os.getenv('KAFKA_INCLUDE_TESTS', 'true').lower() == 'true'

    try:
        # Initialize Kafka topic manager
        topic_manager = KafkaTopicManager(bootstrap_servers=kafka_servers)

        # Run full setup
        report = topic_manager.run_full_setup(include_tests=include_tests)

        logger.info("✅ Kafka topics setup completed successfully!")

    except Exception as e:
        logger.error(f"❌ Kafka setup failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()