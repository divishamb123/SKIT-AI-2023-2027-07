import json
from typing import Any

import aio_pika
import structlog

from .config import settings

logger = structlog.get_logger()


class QueueService:
    def __init__(self):
        self.connection = None
        self.channel = None
        self._audio_topology_ready = False

    async def connect(self):
        """Establish connection to RabbitMQ."""
        try:
            self.connection = await aio_pika.connect_robust(settings.RABBITMQ_URL)
            self.channel = await self.connection.channel()
            self._audio_topology_ready = False
            # RabbitMQ drops a message sent to a queue that does not exist yet, so an
            # upload arriving before the consumer's first start would be lost.
            await self.channel.declare_queue(
                settings.QUEUE_IMAGE_DETECTION, durable=True
            )
            logger.info("rabbitmq_connected")
        except Exception as e:
            logger.error("rabbitmq_connection_error", error=str(e))
            raise

    async def ensure_audio_queue(self):
        """Declare audio DLX + DLQ + audio queue matching QueueConsumer.start() args.

        Kept separate from connect() so neither startup order triggers
        PRECONDITION_FAILED on RabbitMQ while preserving connect()'s contract.
        """
        if not self.channel:
            await self.connect()

        dlx = await self.channel.declare_exchange(
            settings.AUDIO_WORKER_DLX_EXCHANGE,
            aio_pika.ExchangeType.DIRECT,
            durable=True,
        )
        dlq = await self.channel.declare_queue(
            settings.AUDIO_WORKER_DLX_QUEUE, durable=True
        )
        await dlq.bind(dlx, routing_key=settings.AUDIO_WORKER_DLX_ROUTING_KEY)
        await self.channel.declare_queue(
            settings.QUEUE_AUDIO_DETECTION,
            durable=True,
            arguments={
                "x-dead-letter-exchange": settings.AUDIO_WORKER_DLX_EXCHANGE,
                "x-dead-letter-routing-key": settings.AUDIO_WORKER_DLX_ROUTING_KEY,
            },
        )
        self._audio_topology_ready = True

    async def publish_message(self, routing_key: str, message_body: dict[str, Any]):
        """Publish a JSON message to a specific routing key/queue."""
        if not self.channel:
            await self.connect()

        if (
            routing_key == settings.QUEUE_AUDIO_DETECTION
            and not self._audio_topology_ready
        ):
            await self.ensure_audio_queue()

        try:
            message = aio_pika.Message(
                body=json.dumps(message_body).encode("utf-8"),
                delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                content_type="application/json",
            )
            await self.channel.default_exchange.publish(
                message, routing_key=routing_key
            )
            logger.info("rabbitmq_message_published", routing_key=routing_key)
        except Exception as e:
            logger.error(
                "rabbitmq_publish_error", routing_key=routing_key, error=str(e)
            )
            raise

    async def close(self):
        """Close connection."""
        if self.connection:
            await self.connection.close()
            self._audio_topology_ready = False
            logger.info("rabbitmq_connection_closed")


queue_service = QueueService()
