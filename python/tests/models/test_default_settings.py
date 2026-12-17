import pytest

from rag_agentic.models.default_settings import (
    ASR,
    EMBEDDING,
    KNOWLEDGE_QA,
    RERANK,
    UTILITY,
    VLLM,
    DefaultSettings,
    pick_chat_model,
    pick_default_model,
    pick_utility_model,
)


def model(model_id, model_type, *, status="active", is_default=False, vision=False):
    return {
        "id": model_id,
        "type": model_type,
        "status": status,
        "is_default": is_default,
        "parameters": {"supports_vision": vision},
    }


def base_models():
    return [
        model("chat-a", KNOWLEDGE_QA),
        model("chat-deployment", KNOWLEDGE_QA, is_default=True),
        model("chat-down", KNOWLEDGE_QA, status="downloading"),
        model("embed", EMBEDDING),
        model("rerank", RERANK),
        model("vlm", VLLM),
        model("asr", ASR),
    ]


def test_workspace_slots_override_native_defaults_and_mark_purposes():
    models = base_models()
    DefaultSettings(
        chat_model_id="chat-a",
        utility_model_id="chat-a",
        embedding_model_id="embed",
        rerank_model_id="rerank",
        vlm_model_id="vlm",
        asr_model_id="asr",
    ).apply_model_defaults(models)

    assert models[0]["is_default"] is True
    assert models[0]["default_for"] == [KNOWLEDGE_QA, UTILITY]
    assert models[1]["is_default"] is False
    assert models[3]["is_default"] is True
    assert models[4]["is_default"] is True
    assert models[5]["is_default"] is True
    assert models[6]["is_default"] is True
    assert pick_chat_model(models)["id"] == "chat-a"
    assert pick_utility_model(models)["id"] == "chat-a"


@pytest.mark.parametrize("selected", ["gone", "chat-down", "embed", ""])
def test_unusable_workspace_choice_keeps_deployment_default(selected):
    models = base_models()
    DefaultSettings(chat_model_id=selected).apply_model_defaults(models)

    assert models[1]["is_default"] is True
    assert models[0]["is_default"] is False
    assert pick_default_model(models, KNOWLEDGE_QA)["id"] == "chat-deployment"


def test_workspace_vision_default_can_select_vision_chat_without_changing_chat_slot():
    models = [
        model("chat", KNOWLEDGE_QA, is_default=True, vision=True),
        model("vision", KNOWLEDGE_QA, vision=True),
        model("vlm-native", VLLM, is_default=True),
    ]
    DefaultSettings(chat_model_id="chat", vlm_model_id="vision").apply_model_defaults(models)

    assert pick_default_model(models, KNOWLEDGE_QA)["id"] == "chat"
    assert pick_default_model(models, VLLM)["id"] == "vision"
    assert models[1]["default_for"] == [VLLM]
    assert models[1]["is_default"] is False
    assert models[2]["is_default"] is False


def test_invalid_vision_choice_preserves_native_vision_default():
    models = [
        model("vision-chat", KNOWLEDGE_QA, is_default=True, vision=True),
        model("vision-native", VLLM, is_default=True),
    ]
    DefaultSettings(vlm_model_id="missing").apply_model_defaults(models)

    assert pick_default_model(models, VLLM)["id"] == "vision-native"


def test_default_picker_skips_inactive_and_uses_type_default_then_first_active():
    models = [
        model("inactive", RERANK, status="download_failed", is_default=True),
        model("deployment", RERANK, is_default=True),
        model("later-purpose", RERANK),
    ]
    models[2]["default_for"] = [RERANK]
    assert pick_default_model(models, RERANK)["id"] == "later-purpose"

    models[2]["default_for"] = []
    assert pick_default_model(models, RERANK)["id"] == "deployment"
    assert pick_default_model(models, EMBEDDING) is None


def test_chat_and_utility_selection_fall_back_when_preferred_is_unusable():
    models = base_models()
    assert pick_chat_model(models, "chat-down")["id"] == "chat-deployment"
    assert pick_chat_model(models, "rerank")["id"] == "chat-deployment"
    assert pick_utility_model(models)["id"] == "chat-deployment"


def test_from_value_trims_ids_and_rejects_non_string_slot():
    settings = DefaultSettings.from_value({"chat_model_id": "  chat  "})
    assert settings == DefaultSettings(chat_model_id="chat")
    assert DefaultSettings.from_value(None) is None

    with pytest.raises(ValueError, match="chat_model_id must be a string"):
        DefaultSettings.from_value({"chat_model_id": 4})
