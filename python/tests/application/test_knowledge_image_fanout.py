from types import SimpleNamespace

from rag_agentic.application.knowledge_image_fanout import (
    enqueue_knowledge_image_tasks,
    image_chunk_owner,
)
from rag_agentic.application.multimodal_pending import (
    MultimodalPendingCounter,
    multimodal_pending_key,
)


def _image(ref, url, locators=()):
    return SimpleNamespace(
        original_ref=ref, serving_url=url, source_locators=locators
    )


def _chunk(chunk_id, content, chunk_type="text"):
    return SimpleNamespace(id=chunk_id, content=content, chunk_type=chunk_type)


class Enqueuer:
    def __init__(self, failed_urls=()):
        self.failed_urls = set(failed_urls)
        self.tasks = []

    def enqueue(self, task):
        if task.get("kind") == "image" and task["payload"]["image_url"] in self.failed_urls:
            raise ConnectionError("queue unavailable")
        self.tasks.append(task)


def _run(**overrides):
    args = {
        "tenant_id": 7,
        "knowledge_id": "k-fanout-test",
        "knowledge_base_id": "kb",
        "images": [_image("source-1", "https://cdn/image-1.png", ({"page": 2},))],
        "chunks": [_chunk("chunk-1", "before ![figure](https://cdn/image-1.png) after")],
        "metadata": {"image_source_type": "document", "image_source_types": '{"source-1":"pdf_page"}'},
        "process_config": {
            "image_pipeline_id": "vlm-custom",
            "image_pipeline_params": {"prompt": "extract"},
            "image_attrs_enabled": True,
            "image_actions": {"caption": True},
            "image_vector_enabled": True,
        },
        "language": "vi-VN",
        "attempt": 4,
        "counter": MultimodalPendingCounter(),
        "enqueuer": Enqueuer(),
        "image_task_factory": lambda payload: {"kind": "image", "payload": payload},
        "post_process_task_factory": lambda payload: {"kind": "post-process", "payload": payload},
        "batch_factory": lambda: "batch-image-fanout-test",
        "retry_backoff_seconds": 0,
        "sleeper": lambda _delay: None,
    }
    args.update(overrides)
    return enqueue_knowledge_image_tasks(**args)


def test_owner_requires_exact_unique_markdown_or_html_reference():
    chunks = [
        _chunk("markdown", "![image](https://cdn/image.png?size=1)"),
        _chunk("html", '<img alt="graph" src="https://cdn/html.png">'),
    ]
    assert image_chunk_owner("https://cdn/image.png", chunks) == ""
    assert image_chunk_owner("https://cdn/image.png?size=1", chunks) == "markdown"
    assert image_chunk_owner("https://cdn/html.png", chunks) == "html"
    assert image_chunk_owner("https://cdn/missing.png", chunks) == ""
    assert image_chunk_owner(
        "https://cdn/image.png?size=1",
        chunks + [_chunk("duplicate", "![image](https://cdn/image.png?size=1)")],
    ) == ""
    assert image_chunk_owner(
        "https://cdn/image.png?size=1",
        chunks + [_chunk("parent", "![image](https://cdn/image.png?size=1)", "parent_text")],
    ) == "markdown"


def test_fanout_seeds_first_and_emits_complete_image_task_payload():
    counter = MultimodalPendingCounter()
    queue = Enqueuer()
    result = _run(counter=counter, enqueuer=queue)

    assert result.planned == result.enqueued == 1
    assert result.counter_batch == "batch-image-fanout-test"
    assert not result.post_process_enqueued
    payload = queue.tasks[0]["payload"]
    assert payload == {
        "tenant_id": 7,
        "knowledge_id": "k-fanout-test",
        "knowledge_base_id": "kb",
        "chunk_id": "chunk-1",
        "image_url": "https://cdn/image-1.png",
        "image_pipeline": "vlm-custom",
        "image_pipeline_params": {"prompt": "extract"},
        "image_attrs_enabled": True,
        "image_actions": {"caption": True},
        "language": "vi-VN",
        "image_source_type": "pdf_page",
        "attempt": 4,
        "image_index": 0,
        "counter_batch": result.counter_batch,
        "source_locators": [{"page": 2}],
        "image_vector_enabled": True,
    }
    assert counter.decrement(multimodal_pending_key("k-fanout-test"), result.counter_batch) == (0, True)


def test_shortfall_releases_unowned_slots_and_finalizes_when_all_tasks_failed():
    counter = MultimodalPendingCounter()
    queue = Enqueuer(failed_urls={"https://cdn/image-1.png"})
    result = _run(counter=counter, enqueuer=queue)

    assert result.enqueued == 0
    assert result.post_process_enqueued
    assert [task["kind"] for task in queue.tasks] == ["post-process"]
    assert counter.decrement(
        multimodal_pending_key("k-fanout-test"), result.counter_batch, 0
    ) == (0, False)


def test_partial_enqueue_releases_only_failed_slots():
    images = [
        _image("one", "https://cdn/one.png"),
        _image("two", "https://cdn/two.png"),
    ]
    counter = MultimodalPendingCounter()
    queue = Enqueuer(failed_urls={"https://cdn/two.png"})
    result = _run(images=images, counter=counter, enqueuer=queue)

    assert result.enqueued == 1
    assert not result.post_process_enqueued
    assert counter.decrement(multimodal_pending_key("k-fanout-test"), result.counter_batch) == (0, True)


def test_empty_image_list_enqueues_post_process_without_seeding_counter():
    counter = MultimodalPendingCounter()
    queue = Enqueuer()
    result = _run(images=(), counter=counter, enqueuer=queue)

    assert result.post_process_enqueued
    assert result.counter_batch == ""
    assert queue.tasks == [{
        "kind": "post-process",
        "payload": {
            "tenant_id": 7,
            "knowledge_id": "k-fanout-test",
            "knowledge_base_id": "kb",
            "language": "vi-VN",
            "attempt": 4,
        },
    }]

