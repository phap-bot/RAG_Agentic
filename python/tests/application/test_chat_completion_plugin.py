from rag_agentic.application.chat_completion_plugin import ChatCompletionPlugin
from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_pipeline import ERR_MODEL_CALL, EventManager
from rag_agentic.models.api import ChatResponse


def test_completion_plugin_stores_response_and_continues_pipeline():
    response = ChatResponse(content="answer", finish_reason="stop")
    manager = EventManager()
    ChatCompletionPlugin(manager, lambda chat: response)
    chat = ChatManage(session_id="s1", chat_model_id="model")
    called = []
    assert manager.trigger(None, "chat_completion", chat) is None
    assert chat.chat_response is response

    plugin = ChatCompletionPlugin(None, lambda state: response)
    assert plugin.on_event(None, "chat_completion", chat, lambda: called.append(True)) is None
    assert called == [True]


def test_completion_errors_and_empty_response_map_to_model_call_error():
    plugin = ChatCompletionPlugin(None, lambda state: (_ for _ in ()).throw(OSError("offline")))
    error = plugin.on_event(None, "chat_completion", ChatManage(), lambda: None)
    assert error.error_type == ERR_MODEL_CALL.error_type
    assert str(error.err) == "offline"

    plugin = ChatCompletionPlugin(None, lambda state: None)
    error = plugin.on_event(None, "chat_completion", ChatManage(), lambda: None)
    assert error.error_type == ERR_MODEL_CALL.error_type
    assert "no response" in str(error.err)
