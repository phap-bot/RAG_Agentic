from rag_agentic.application.chat_pipeline import (
    ERR_MODEL_CALL,
    ERR_SEARCH,
    EventManager,
    PluginError,
)


class Plugin:
    def __init__(self, name, events, trace, *, result=None, continue_chain=True):
        self.name = name
        self.events = events
        self.trace = trace
        self.result = result
        self.continue_chain = continue_chain

    def activation_events(self):
        return self.events

    def on_event(self, context, event_type, chat_manage, next_plugin):
        self.trace.append((self.name, "before", context, event_type, chat_manage))
        downstream = next_plugin() if self.continue_chain else None
        self.trace.append((self.name, "after", downstream))
        return self.result if self.result is not None else downstream


def test_trigger_without_registered_plugin_is_a_noop():
    manager = EventManager()
    assert manager.trigger(object(), "missing", object()) is None


def test_registration_order_builds_outer_to_inner_middleware_chain():
    manager = EventManager()
    trace = []
    context, chat_manage = object(), object()
    manager.register(Plugin("first", ["search"], trace))
    manager.register(Plugin("second", ["search"], trace))

    assert manager.trigger(context, "search", chat_manage) is None
    assert [entry[:2] for entry in trace] == [
        ("first", "before"),
        ("second", "before"),
        ("second", "after"),
        ("first", "after"),
    ]
    assert trace[0][2:] == (context, "search", chat_manage)


def test_plugin_error_propagates_through_the_chain_by_identity():
    manager = EventManager()
    trace = []
    error = PluginError("backend failed", "search_failed", RuntimeError("offline"))
    manager.register(Plugin("outer", ["search"], trace))
    manager.register(Plugin("failure", ["search"], trace, result=error))
    manager.register(Plugin("unreached", ["search"], trace, continue_chain=False))

    assert manager.trigger(None, "search", None) is error
    assert [entry[0] for entry in trace if entry[1] == "before"] == [
        "outer",
        "failure",
        "unreached",
    ]


def test_plugin_can_stop_the_chain_without_invoking_next():
    manager = EventManager()
    trace = []
    marker = PluginError("stop", "short_circuit")
    manager.register(Plugin("stop", ["search"], trace, result=marker, continue_chain=False))
    manager.register(Plugin("later", ["search"], trace))

    assert manager.trigger(None, "search", None) is marker
    assert [entry[0] for entry in trace] == ["stop", "stop"]


def test_plugin_registers_for_multiple_events_and_later_registration_rebuilds_chain():
    manager = EventManager()
    trace = []
    first = Plugin("first", ["search", "rerank"], trace)
    manager.register(first)
    manager.register(Plugin("second", ["search"], trace))

    assert manager.trigger(None, "rerank", None) is None
    assert [entry[0] for entry in trace if entry[1] == "before"] == ["first"]
    trace.clear()
    assert manager.trigger(None, "search", None) is None
    assert [entry[0] for entry in trace if entry[1] == "before"] == ["first", "second"]


def test_plugin_error_templates_return_fresh_error_values():
    cause = RuntimeError("provider unavailable")
    error = ERR_SEARCH.with_error(cause)
    assert error is not ERR_SEARCH
    assert (error.description, error.error_type, error.err) == (
        "Failed to search knowledge base",
        "search_failed",
        cause,
    )
    assert ERR_SEARCH.err is None
    assert ERR_MODEL_CALL.error_type == "model_call_failed"
