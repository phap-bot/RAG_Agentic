from io import BytesIO
import json

from PIL import Image
import pytest

from rag_agentic.application.model_debug_service import (
    ModelDebugChatInput,
    execute_model_debug_chat,
    execute_model_debug,
    execute_model_debug_embedding,
    execute_model_debug_embedding_similarity,
    execute_model_debug_rerank,
    execute_model_debug_vlm,
    execute_model_debug_asr,
    MODEL_DEBUG_MAX_DOCUMENTS,
    MODEL_DEBUG_MAX_INPUT_BYTES,
    parse_model_debug_request,
)
from rag_agentic.models.api import TokenUsage
from rag_agentic.models.embedding_context import current_embed_input_type
from rag_agentic.models.rerank_contracts import DocumentInfo, RankResult
from rag_agentic.models.model_debug import ModelDebugOptions
from rag_agentic.models.stream import ResponseType, StreamResponse
from rag_agentic.models.transcription_contracts import (
    TranscriptionResult,
    TranscriptionSegment,
)


def model_row(**parameter_updates):
    parameters = {
        "provider": "openai",
        "api_key": "private-provider-key",
        "base_url": "https://api.openai.com/v1",
        "supports_vision": True,
    }
    parameters.update(parameter_updates)
    return {
        "id": "chat-model",
        "name": "gpt-4o",
        "type": "KnowledgeQA",
        "source": "remote",
        "status": "active",
        "parameters": parameters,
    }


def test_parse_model_debug_request_validates_and_normalizes_form_fields():
    request = parse_model_debug_request(
        tenant_id=5,
        model_id="model-1",
        input_text="question 🌱",
        options_json='{"temperature":0,"thinking":false}',
        documents_json='["first", "second"]',
        file_bytes=b"payload",
        file_name="sample.png",
        system_admin=True,
        max_file_bytes=7,
    )

    assert request.tenant_id == 5
    assert request.model_id == "model-1"
    assert request.query == "question 🌱"
    assert request.options.temperature == 0
    assert request.options.thinking is False
    assert request.documents == ("first", "second")
    assert request.file_bytes == b"payload"
    assert request.file_name == "sample.png"
    assert request.system_admin is True


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        (
            {"input_text": "é" * (MODEL_DEBUG_MAX_INPUT_BYTES // 2 + 1)},
            "input is too long",
        ),
        ({"documents_json": '{"text":"not an array"}'}, "JSON string array"),
        ({"documents_json": '["ok", 1]'}, "JSON string array"),
        (
            {
                "documents_json": json.dumps(
                    [str(i) for i in range(MODEL_DEBUG_MAX_DOCUMENTS + 1)]
                )
            },
            "cannot exceed 100",
        ),
        (
            {
                "file_bytes": b"x" * ((1024 * 1024) + 1),
                "max_file_bytes": 1024 * 1024,
            },
            "file cannot exceed 1 MB",
        ),
    ],
)
def test_parse_model_debug_request_rejects_invalid_or_oversized_fields(fields, message):
    with pytest.raises(ValueError, match=message):
        parse_model_debug_request(tenant_id=1, model_id="model-1", **fields)


def test_model_debug_dispatcher_routes_embedding_similarity():
    service = FakeEmbeddingService(FakeEmbedder())
    request = ModelDebugChatInput(
        tenant_id=1,
        model_id="embedding-model",
        query="dog",
        documents=("puppy",),
        options=ModelDebugOptions(similarity=True),
    )
    result = execute_model_debug(service, request)
    assert result["data"]["raw_response"]["results"][0]["kind"] == "text"
    assert service.lookups == [
        ("model", 1, "embedding-model"),
        ("embedding", 1, "embedding-model"),
    ]


def test_model_debug_dispatcher_rejects_unknown_model_type():
    with pytest.raises(ValueError, match="unsupported model type"):
        execute_model_debug(
            FakeModelService(
                {"id": "unsupported", "type": "Other", "parameters": {}}, FakeChat()
            ),
            ModelDebugChatInput(tenant_id=1, model_id="unsupported", query="x"),
        )


def test_model_debug_dispatcher_routes_chat_and_rerank_services():
    chat_service = FakeModelService(
        model_row(),
        FakeChat([StreamResponse(response_type=ResponseType.ANSWER, content="ok")]),
    )
    chat_result = execute_model_debug(
        chat_service,
        ModelDebugChatInput(tenant_id=2, model_id="chat-model", query="hello"),
    )
    assert chat_result["data"]["raw_response"]["content"] == "ok"
    assert chat_service.lookups == [
        ("model", 2, "chat-model"),
        ("chat", 2, "chat-model"),
    ]

    rerank_service = FakeRerankService(FakeReranker())
    rerank_result = execute_model_debug(
        rerank_service,
        ModelDebugChatInput(
            tenant_id=3,
            model_id="rerank-model",
            query="query",
            documents=("first", "second"),
        ),
    )
    assert rerank_result["data"]["observations"]["result_count"] == 2
    assert rerank_service.lookups == [
        ("model", 3, "rerank-model"),
        ("rerank", 3, "rerank-model"),
    ]

    vlm_service = FakeVLMService(FakeVLM(answer="vision"))
    vlm_result = execute_model_debug(
        vlm_service,
        ModelDebugChatInput(
            tenant_id=4,
            model_id="vlm-model",
            query="describe",
            file_bytes=b"image",
        ),
    )
    assert vlm_result["data"]["raw_response"] == "vision"

    asr_service = FakeASRService(
        FakeTranscriber(TranscriptionResult(text="transcript", duration=1.2))
    )
    asr_result = execute_model_debug(
        asr_service,
        ModelDebugChatInput(
            tenant_id=5,
            model_id="asr-model",
            query="",
            file_bytes=b"audio",
            file_name="speech.wav",
        ),
    )
    assert asr_result["data"]["raw_response"] == {
        "text": "transcript",
        "duration": 1.2,
    }


class FakeChat:
    def __init__(self, events=(), error=None):
        self.events = events
        self.error = error
        self.messages = None
        self.options = None

    def chat_stream(self, messages, options):
        self.messages = messages
        self.options = options
        if self.error:
            raise self.error
        return iter(self.events)


class FakeModelService:
    def __init__(self, model, chat):
        self.model = model
        self.chat = chat
        self.lookups = []

    def get_model_by_id(self, tenant_id, model_id):
        self.lookups.append(("model", tenant_id, model_id))
        return self.model

    def get_chat_model(self, tenant_id, model_id):
        self.lookups.append(("chat", tenant_id, model_id))
        return self.chat


def test_execute_model_debug_chat_builds_request_and_aggregates_stream():
    chat = FakeChat(
        [
            StreamResponse(response_type=ResponseType.THINKING, content="Let me "),
            StreamResponse(response_type=ResponseType.THINKING, content="think."),
            StreamResponse(response_type=ResponseType.ANSWER, content="Xin chào 🌱"),
            StreamResponse(
                response_type=ResponseType.ANSWER,
                done=True,
                finish_reason="stop",
                usage=TokenUsage(prompt_tokens=3, completion_tokens=4, total_tokens=7),
            ),
        ]
    )
    service = FakeModelService(model_row(), chat)
    result = execute_model_debug_chat(
        service,
        ModelDebugChatInput(
            tenant_id=12,
            model_id="chat-model",
            query="question",
            options=ModelDebugOptions(
                system_prompt="system", temperature=0.0, thinking=False
            ),
        ),
    )

    data = result["data"]
    assert result["success"] is True
    assert data["ok"] is True
    assert data["raw_response"]["content"] == "Xin chào 🌱"
    assert data["raw_response"]["reasoning_content"] == "Let me think."
    assert data["raw_response"]["usage"]["total_tokens"] == 7
    assert data["observations"]["reasoning_characters"] == len("Let me think.")
    assert data["observations"]["answer_characters"] == len("Xin chào 🌱")
    assert data["observations"]["api"] == "openai-responses"
    assert data["observations"]["thinking_control"] == "reasoning.effort"
    assert data["observations"]["requested_thinking"] is False
    assert data["observations"]["thinking_parameter_sent"] is True
    assert [message.role for message in chat.messages] == ["system", "user"]
    assert chat.messages[1].content == "question"
    assert chat.options.temperature == 0
    assert chat.options.thinking is False
    assert "private-provider-key" not in str(data)
    assert service.lookups == [
        ("model", 12, "chat-model"),
        ("chat", 12, "chat-model"),
    ]


def test_execute_model_debug_chat_accepts_image_only_query():
    output = BytesIO()
    Image.new("RGB", (2, 2), "red").save(output, format="PNG")
    chat = FakeChat([StreamResponse(response_type=ResponseType.ANSWER, content="seen")])
    result = execute_model_debug_chat(
        FakeModelService(model_row(), chat),
        ModelDebugChatInput(
            tenant_id=1,
            model_id="chat-model",
            query="",
            file_bytes=output.getvalue(),
            file_name="tiny.png",
        ),
    )

    message = chat.messages[-1]
    assert message.content == ""
    assert len(message.multi_content) == 1
    assert message.multi_content[0].type == "image_url"
    assert message.multi_content[0].image_url.url.startswith("data:image/png;base64,")
    assert result["data"]["ok"] is True


def test_execute_model_debug_chat_rejects_unsupported_images_and_empty_input():
    unknown_model = model_row(supports_vision=False)
    unknown_model["name"] = "unlisted-chat-model"
    service = FakeModelService(unknown_model, FakeChat())
    with pytest.raises(ValueError, match="does not accept images"):
        execute_model_debug_chat(
            service,
            ModelDebugChatInput(
                tenant_id=1,
                model_id="chat-model",
                query="question",
                file_bytes=b"image",
            ),
        )

    with pytest.raises(ValueError, match="query cannot be empty"):
        execute_model_debug_chat(
            FakeModelService(model_row(), FakeChat()),
            ModelDebugChatInput(tenant_id=1, model_id="chat-model", query="  "),
        )


def test_execute_model_debug_chat_returns_model_initialization_error():
    result = execute_model_debug_chat(
        FakeModelService(model_row(), FakeChat(error=RuntimeError("provider down"))),
        ModelDebugChatInput(tenant_id=1, model_id="chat-model", query="question"),
    )

    assert result["data"]["ok"] is False
    assert result["data"]["raw_response"] is None
    assert result["data"]["error"] == "provider down"


def test_execute_model_debug_chat_rejects_invalid_image_before_execution():
    with pytest.raises(ValueError, match="not an image"):
        execute_model_debug_chat(
            FakeModelService(model_row(), FakeChat()),
            ModelDebugChatInput(
                tenant_id=1,
                model_id="chat-model",
                query="question",
                file_bytes=b"not-image",
            ),
        )


class FakeEmbedder:
    vectors = {
        "dog": [1.0, 0.0, 0.0],
        "puppy": [0.9, 0.1, 0.0],
        "car": [0.0, 1.0, 0.0],
    }

    def __init__(self, *, image_vector=None, image_width=0, fail=False):
        self.image_vector = image_vector or [0.6, 0.8, 0.0]
        self.image_width = image_width
        self.fail = fail
        self.calls = []
        self.accepts = True

    def embed(self, text):
        self.calls.append(("query", current_embed_input_type(), text))
        if self.fail:
            raise RuntimeError("query embedding failed")
        return self.vectors[text]

    def batch_embed(self, documents):
        self.calls.append(("documents", current_embed_input_type(), list(documents)))
        return [self.vectors[document] for document in documents]

    def accepts_images(self):
        return self.accepts

    def image_limits(self):
        from rag_agentic.models.embedding_contracts import ImageInputLimits

        return ImageInputLimits()

    def batch_embed_images(self, images):
        self.calls.append(("images", current_embed_input_type(), len(images)))
        if self.image_width:
            return [[0.0] * self.image_width]
        return [self.image_vector]


class FakeEmbeddingService(FakeModelService):
    def __init__(self, embedder, model=None):
        super().__init__(
            model
            or {
                "id": "embedding-model",
                "name": "embedding",
                "type": "Embedding",
                "source": "remote",
                "status": "active",
                "parameters": {},
            },
            None,
        )
        self.embedder = embedder

    def get_embedding_model(self, tenant_id, model_id):
        self.lookups.append(("embedding", tenant_id, model_id))
        return self.embedder


def _png_image():
    output = BytesIO()
    Image.new("RGB", (2, 2), "red").save(output, format="PNG")
    return output.getvalue()


def test_embedding_similarity_uses_query_and_document_contexts_and_sorts_results():
    embedder = FakeEmbedder()
    result = execute_model_debug_embedding_similarity(
        FakeEmbeddingService(embedder),
        ModelDebugChatInput(
            tenant_id=4,
            model_id="embedding-model",
            query="dog",
            documents=("car", "puppy"),
            file_bytes=_png_image(),
            file_name="candidate.png",
            options=ModelDebugOptions(similarity=True),
        ),
    )

    data = result["data"]
    assert data["ok"] is True
    assert data["observations"] == {"dimension": 3, "result_count": 3}
    candidates = data["raw_response"]["results"]
    assert [(row["kind"], row.get("content")) for row in candidates] == [
        ("text", "puppy"),
        ("image", None),
        ("text", "car"),
    ]
    assert candidates[1]["index"] == 2
    assert candidates[1]["similarity"] == pytest.approx(0.6)
    assert [call[1] for call in embedder.calls] == ["query", "document", "document"]


def test_embedding_similarity_reports_incompatible_vector_dimensions():
    result = execute_model_debug_embedding_similarity(
        FakeEmbeddingService(FakeEmbedder(image_width=5)),
        ModelDebugChatInput(
            tenant_id=4,
            model_id="embedding-model",
            query="dog",
            file_bytes=_png_image(),
        ),
    )

    assert result["data"]["ok"] is False
    assert result["data"]["raw_response"] is None
    assert "image candidate 0 has 5 dimensions, the query 3" in result["data"]["error"]


def test_embedding_similarity_validates_candidates_and_preserves_provider_errors():
    service = FakeEmbeddingService(FakeEmbedder())
    with pytest.raises(ValueError, match="at least one candidate"):
        execute_model_debug_embedding_similarity(
            service,
            ModelDebugChatInput(tenant_id=4, model_id="embedding-model", query="dog"),
        )

    result = execute_model_debug_embedding_similarity(
        FakeEmbeddingService(FakeEmbedder(fail=True)),
        ModelDebugChatInput(
            tenant_id=4,
            model_id="embedding-model",
            query="dog",
            documents=("car",),
        ),
    )
    assert result["data"]["ok"] is False
    assert result["data"]["raw_response"] is None
    assert result["data"]["error"] == "query embedding failed"


def test_regular_embedding_debug_embeds_text_or_image_and_records_dimensions():
    embedder = FakeEmbedder()
    service = FakeEmbeddingService(embedder)
    text_result = execute_model_debug_embedding(
        service,
        ModelDebugChatInput(tenant_id=4, model_id="embedding-model", query="dog"),
    )
    assert text_result["data"]["raw_response"] == [1.0, 0.0, 0.0]
    assert text_result["data"]["observations"]["dimension"] == 3

    image_result = execute_model_debug_embedding(
        service,
        ModelDebugChatInput(
            tenant_id=4,
            model_id="embedding-model",
            query="",
            file_bytes=_png_image(),
        ),
    )
    assert image_result["data"]["raw_response"] == [[0.6, 0.8, 0.0]]
    assert image_result["data"]["observations"] == {
        "result_count": 1,
        "dimension": 3,
    }


def test_regular_embedding_debug_rejects_text_and_image_together():
    with pytest.raises(ValueError, match="either text or an image"):
        execute_model_debug_embedding(
            FakeEmbeddingService(FakeEmbedder()),
            ModelDebugChatInput(
                tenant_id=4,
                model_id="embedding-model",
                query="dog",
                file_bytes=_png_image(),
            ),
        )


class FakeReranker:
    def __init__(self, *, accepts=True, fail=False):
        self.accepts = accepts
        self.fail = fail
        self.calls = []

    def accepts_images(self):
        return self.accepts

    def image_limits(self):
        from rag_agentic.models.embedding_contracts import ImageInputLimits

        return ImageInputLimits()

    def rerank(self, query, documents):
        self.calls.append((query, documents))
        if self.fail:
            raise RuntimeError("rerank provider failed")
        return [
            RankResult(1, DocumentInfo(documents[1]), 0.91),
            RankResult(0, DocumentInfo(documents[0]), 0.2),
        ]

    def rerank_images(self, query, images):
        self.calls.append((query, len(images)))
        return [RankResult(0, DocumentInfo(""), 0.73)]


class FakeRerankService(FakeModelService):
    def __init__(self, reranker, model=None):
        super().__init__(
            model
            or {
                "id": "rerank-model",
                "name": "reranker",
                "type": "Rerank",
                "source": "remote",
                "status": "active",
                "parameters": {},
            },
            None,
        )
        self.reranker = reranker

    def get_rerank_model(self, tenant_id, model_id):
        self.lookups.append(("rerank", tenant_id, model_id))
        return self.reranker


def test_model_debug_rerank_scores_text_documents_and_preserves_rank_order():
    reranker = FakeReranker()
    result = execute_model_debug_rerank(
        FakeRerankService(reranker),
        ModelDebugChatInput(
            tenant_id=7,
            model_id="rerank-model",
            query="question",
            documents=("first", "second"),
        ),
    )

    assert result["data"]["ok"] is True
    assert result["data"]["observations"] == {"result_count": 2}
    assert reranker.calls == [("question", ["first", "second"])]
    assert result["data"]["raw_response"] == [
        {
            "index": 1,
            "document": {"text": "second"},
            "relevance_score": 0.91,
        },
        {
            "index": 0,
            "document": {"text": "first"},
            "relevance_score": 0.2,
        },
    ]


def test_model_debug_rerank_handles_image_candidate_and_refusals():
    reranker = FakeReranker()
    result = execute_model_debug_rerank(
        FakeRerankService(reranker),
        ModelDebugChatInput(
            tenant_id=7,
            model_id="rerank-model",
            query="question",
            file_bytes=_png_image(),
        ),
    )
    assert result["data"]["ok"] is True
    assert reranker.calls == [("question", 1)]
    assert result["data"]["raw_response"][0]["relevance_score"] == 0.73

    with pytest.raises(ValueError, match="either text documents or an image"):
        execute_model_debug_rerank(
            FakeRerankService(FakeReranker()),
            ModelDebugChatInput(
                tenant_id=7,
                model_id="rerank-model",
                query="question",
                documents=("document",),
                file_bytes=_png_image(),
            ),
        )

    with pytest.raises(ValueError, match="does not accept images"):
        execute_model_debug_rerank(
            FakeRerankService(FakeReranker(accepts=False)),
            ModelDebugChatInput(
                tenant_id=7,
                model_id="rerank-model",
                query="question",
                file_bytes=_png_image(),
            ),
        )


def test_model_debug_rerank_returns_provider_errors_in_result_envelope():
    result = execute_model_debug_rerank(
        FakeRerankService(FakeReranker(fail=True)),
        ModelDebugChatInput(
            tenant_id=7,
            model_id="rerank-model",
            query="question",
            documents=("document",),
        ),
    )
    assert result["data"]["ok"] is False
    assert result["data"]["raw_response"] is None
    assert result["data"]["error"] == "rerank provider failed"


class FakeVLM:
    def __init__(self, answer="图像清晰 🌱", error=None):
        self.answer = answer
        self.error = error
        self.calls = []

    def predict(self, images, prompt):
        self.calls.append((images, prompt))
        if self.error:
            raise self.error
        return self.answer


class FakeVLMService(FakeModelService):
    def __init__(self, vlm, model=None):
        super().__init__(
            model
            or {
                "id": "vlm-model",
                "name": "vision-model",
                "type": "VLLM",
                "source": "remote",
                "status": "active",
                "parameters": {},
            },
            None,
        )
        self.vlm = vlm

    def get_vlm_model(self, tenant_id, model_id):
        self.lookups.append(("vlm", tenant_id, model_id))
        return self.vlm


def test_model_debug_vlm_passes_image_and_prompt_and_counts_answer_characters():
    vlm = FakeVLM()
    image = _png_image()
    result = execute_model_debug_vlm(
        FakeVLMService(vlm),
        ModelDebugChatInput(
            tenant_id=9,
            model_id="vlm-model",
            query="describe this",
            file_bytes=image,
            file_name="sample.png",
        ),
    )

    assert result["data"]["ok"] is True
    assert result["data"]["raw_response"] == "图像清晰 🌱"
    assert result["data"]["observations"]["answer_characters"] == len("图像清晰 🌱")
    assert vlm.calls == [([image], "describe this")]


def test_model_debug_vlm_requires_image_and_returns_provider_failure():
    with pytest.raises(ValueError, match="image file is required"):
        execute_model_debug_vlm(
            FakeVLMService(FakeVLM()),
            ModelDebugChatInput(tenant_id=9, model_id="vlm-model", query="describe"),
        )

    result = execute_model_debug_vlm(
        FakeVLMService(FakeVLM(error=RuntimeError("vision provider failed"))),
        ModelDebugChatInput(
            tenant_id=9,
            model_id="vlm-model",
            query="describe",
            file_bytes=_png_image(),
        ),
    )
    assert result["data"]["ok"] is False
    assert result["data"]["raw_response"] is None
    assert result["data"]["error"] == "vision provider failed"


class FakeTranscriber:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def transcribe(self, audio, file_name):
        self.calls.append((audio, file_name))
        if self.error:
            raise self.error
        return self.result


class FakeASRService(FakeModelService):
    def __init__(self, transcriber, model=None):
        super().__init__(
            model
            or {
                "id": "asr-model",
                "name": "speech-model",
                "type": "ASR",
                "source": "remote",
                "status": "active",
                "parameters": {},
            },
            None,
        )
        self.transcriber = transcriber

    def get_asr_model(self, tenant_id, model_id):
        self.lookups.append(("asr", tenant_id, model_id))
        return self.transcriber


def test_model_debug_asr_preserves_timed_segments_and_duration():
    transcriber = FakeTranscriber(
        TranscriptionResult(
            text="Hello world 🌱",
            segments=[
                TranscriptionSegment(start=0.1, end=0.8, text="Hello"),
                TranscriptionSegment(start=0.9, end=1.6, text="world 🌱"),
            ],
            duration=1.7,
        )
    )
    audio = b"audio-bytes"
    result = execute_model_debug_asr(
        FakeASRService(transcriber),
        ModelDebugChatInput(
            tenant_id=11,
            model_id="asr-model",
            query="",
            file_bytes=audio,
            file_name="speech.wav",
        ),
    )

    assert result["data"]["ok"] is True
    assert result["data"]["raw_response"] == {
        "text": "Hello world 🌱",
        "segments": [
            {"start": 0.1, "end": 0.8, "text": "Hello"},
            {"start": 0.9, "end": 1.6, "text": "world 🌱"},
        ],
        "duration": 1.7,
    }
    assert result["data"]["observations"] == {
        "text_characters": len("Hello world 🌱"),
        "segment_count": 2,
    }
    assert transcriber.calls == [(audio, "speech.wav")]


def test_model_debug_asr_requires_audio_and_returns_transcriber_error():
    with pytest.raises(ValueError, match="audio file is required"):
        execute_model_debug_asr(
            FakeASRService(FakeTranscriber()),
            ModelDebugChatInput(tenant_id=11, model_id="asr-model", query=""),
        )

    result = execute_model_debug_asr(
        FakeASRService(FakeTranscriber(error=RuntimeError("transcription failed"))),
        ModelDebugChatInput(
            tenant_id=11,
            model_id="asr-model",
            query="",
            file_bytes=b"audio-bytes",
        ),
    )
    assert result["data"]["ok"] is False
    assert result["data"]["error"] == "transcription failed"
