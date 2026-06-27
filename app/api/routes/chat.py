"""
Chat and RAG query API routes.

POST /chat/query        – Single-turn RAG query
POST /chat/conversation – Multi-turn conversation
GET  /chat/history      – Retrieve conversation history
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_evaluator, get_mlflow_service, get_rag_pipeline
from app.core.logging import get_logger
from app.database.base import get_db
from app.models.conversation import Conversation, Message, MessageRole
from app.schemas.chat import (
    ConversationHistoryResponse,
    ConversationRequest,
    ConversationResponse,
    MessageResponse,
    QueryRequest,
    QueryResponse,
    SourceCitation,
    TelemetryInfo,
)
from app.services.generation.rag_pipeline import RAGResponse

router = APIRouter(prefix="/chat", tags=["Chat"])
logger = get_logger(__name__)


def _build_query_response(rag_response: RAGResponse) -> QueryResponse:
    return QueryResponse(
        query_id=rag_response.query_id,
        answer=rag_response.answer,
        sources=[
            SourceCitation(
                document_id=s.document_id,
                filename=s.filename,
                chunk_id=s.chunk_id,
                chunk_index=s.chunk_index,
                page_number=s.page_number,
                relevance_score=s.relevance_score,
                content_preview=s.content_preview,
            )
            for s in rag_response.sources
        ],
        question=rag_response.question,
        model_used=rag_response.model_used,
        embedding_model=rag_response.embedding_model,
        retrieval_method=rag_response.retrieval_method,
        telemetry=TelemetryInfo(
            retrieval_latency_ms=rag_response.retrieval_latency_ms,
            reranking_latency_ms=rag_response.reranking_latency_ms,
            generation_latency_ms=rag_response.generation_latency_ms,
            total_latency_ms=rag_response.total_latency_ms,
            prompt_tokens=rag_response.prompt_tokens,
            completion_tokens=rag_response.completion_tokens,
            top_k_retrieved=rag_response.top_k_retrieved,
            top_k_reranked=rag_response.top_k_reranked,
        ),
    )


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Single-turn RAG query",
)
async def query(
    request: QueryRequest,
    db: AsyncSession = Depends(get_db),
    rag_pipeline=Depends(get_rag_pipeline),
    evaluator=Depends(get_evaluator),
    mlflow_service=Depends(get_mlflow_service),
) -> QueryResponse:
    """
    Execute a single-turn question against the knowledge base.

    Retrieves relevant context, reranks, generates grounded answer,
    and returns source citations.
    """
    logger.info("Single-turn query received", question=request.question[:80])

    rag_response = await rag_pipeline.query(
        question=request.question,
        use_hybrid=request.use_hybrid,
        metadata_filter=request.metadata_filter,
        conversation_id=str(request.conversation_id) if request.conversation_id else None,
        db=db,
    )

    # Background evaluation + MLflow logging (best-effort)
    try:
        eval_result = evaluator.evaluate(rag_response)
        with mlflow_service.start_run(run_name=f"query-{rag_response.query_id[:8]}"):
            mlflow_service.log_retrieval_metrics(
                context_precision=eval_result.context_precision,
                context_recall=eval_result.context_recall,
                retrieval_latency_ms=eval_result.retrieval_latency_ms,
                reranking_latency_ms=eval_result.reranking_latency_ms,
                top_k_retrieved=eval_result.top_k_retrieved,
                top_k_reranked=eval_result.top_k_reranked,
            )
            mlflow_service.log_generation_metrics(
                answer_relevance=eval_result.answer_relevance,
                faithfulness=eval_result.faithfulness,
                groundedness=eval_result.groundedness,
                hallucination_rate=eval_result.hallucination_rate,
                response_quality=eval_result.response_quality,
                generation_latency_ms=eval_result.generation_latency_ms,
                total_latency_ms=eval_result.total_latency_ms,
                prompt_tokens=eval_result.prompt_tokens,
                completion_tokens=eval_result.completion_tokens,
            )
    except Exception as exc:
        logger.warning("Evaluation/MLflow logging failed", error=str(exc))

    return _build_query_response(rag_response)


@router.post(
    "/conversation",
    response_model=ConversationResponse,
    summary="Multi-turn conversation",
)
async def conversation(
    request: ConversationRequest,
    db: AsyncSession = Depends(get_db),
    rag_pipeline=Depends(get_rag_pipeline),
) -> ConversationResponse:
    """
    Continue or start a multi-turn conversation.

    Pass conversation_id to continue an existing session.
    Omit it to start a new conversation.
    """
    # Retrieve or create conversation
    if request.conversation_id:
        result = await db.execute(
            select(Conversation).where(Conversation.id == request.conversation_id)
        )
        conv = result.scalar_one_or_none()
        if conv is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Conversation {request.conversation_id} not found",
            )
    else:
        conv = Conversation(
            user_id=uuid.UUID("00000000-0000-0000-0000-000000000001"),
            title=request.title or request.question[:50],
            message_count=0,
        )
        db.add(conv)
        await db.flush()

    # Build conversation history from prior messages
    history_result = await db.execute(
        select(Message)
        .where(Message.conversation_id == conv.id)
        .order_by(Message.created_at)
        .limit(20)
    )
    prior_messages = history_result.scalars().all()
    conversation_history = [
        {"role": msg.role.value, "content": msg.content}
        for msg in prior_messages
    ]

    # Run RAG pipeline
    rag_response = await rag_pipeline.query(
        question=request.question,
        conversation_history=conversation_history,
        use_hybrid=request.use_hybrid,
        db=db,
        conversation_id=str(conv.id),
    )

    # Persist user message
    user_msg = Message(
        conversation_id=conv.id,
        role=MessageRole.USER,
        content=request.question,
    )
    db.add(user_msg)

    # Persist assistant message
    assistant_msg = Message(
        conversation_id=conv.id,
        role=MessageRole.ASSISTANT,
        content=rag_response.answer,
        sources=[s.to_dict() for s in rag_response.sources],
        token_count=rag_response.completion_tokens,
    )
    db.add(assistant_msg)

    # Update conversation count
    conv.message_count += 2
    await db.flush()

    logger.info(
        "Conversation turn complete",
        conversation_id=str(conv.id),
        messages=conv.message_count,
    )

    query_resp = _build_query_response(rag_response)
    return ConversationResponse(
        conversation_id=conv.id,
        query_id=rag_response.query_id,
        answer=rag_response.answer,
        sources=query_resp.sources,
        question=request.question,
        message_count=conv.message_count,
        model_used=rag_response.model_used,
        telemetry=query_resp.telemetry,
    )


@router.get(
    "/history",
    response_model=list[ConversationHistoryResponse],
    summary="List all conversations",
)
async def list_conversations(
    page: int = 1,
    page_size: int = 10,
    db: AsyncSession = Depends(get_db),
) -> list[ConversationHistoryResponse]:
    """Return a paginated list of conversations with their messages."""
    result = await db.execute(
        select(Conversation)
        .order_by(Conversation.updated_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    conversations = result.scalars().all()

    responses: list[ConversationHistoryResponse] = []
    for conv in conversations:
        msgs_result = await db.execute(
            select(Message)
            .where(Message.conversation_id == conv.id)
            .order_by(Message.created_at)
        )
        messages = msgs_result.scalars().all()
        responses.append(
            ConversationHistoryResponse(
                conversation_id=conv.id,
                title=conv.title,
                messages=[MessageResponse.model_validate(m) for m in messages],
                message_count=conv.message_count,
                created_at=conv.created_at,
            )
        )

    return responses
