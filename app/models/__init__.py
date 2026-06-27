"""ORM model registry – import all models here so Alembic can detect them."""

from app.models.base_model import TimestampMixin, UUIDPrimaryKeyMixin
from app.models.conversation import Conversation, Message, MessageRole, Query
from app.models.document import Chunk, Document, DocumentStatus, DocumentType
from app.models.evaluation import (
    AuditLog,
    Evaluation,
    Experiment,
    ExperimentStatus,
    Feedback,
    FeedbackRating,
)
from app.models.user import User

__all__ = [
    "TimestampMixin",
    "UUIDPrimaryKeyMixin",
    "User",
    "Document",
    "DocumentStatus",
    "DocumentType",
    "Chunk",
    "Conversation",
    "Message",
    "MessageRole",
    "Query",
    "Experiment",
    "ExperimentStatus",
    "Evaluation",
    "Feedback",
    "FeedbackRating",
    "AuditLog",
]
