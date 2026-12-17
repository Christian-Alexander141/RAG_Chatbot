from langchain.tools import ToolRuntime

from Agents import tools


def call(name: str, args: dict, context=None) -> dict:
    """Tool-Aufruf in der Form, in der der Agent die Runtime injiziert (context=None = kein Kontext)."""
    runtime = ToolRuntime(state={}, context=context, config={}, stream_writer=None, tool_call_id="1", store=None)
    return {"type": "tool_call", "name": name, "args": {**args, "runtime": runtime}, "id": "1"}


def text(result) -> str:
    """Text eines Tool-Ergebnisses: ToolMessage.content bei der Tool-Call-Form, sonst der String selbst."""
    return getattr(result, "content", result)


def image_call(prompt: str, context=None) -> dict:
    return call("generate_image", {"prompt": prompt}, context)


def test_filesystem_tools_roundtrip(workspace):
    assert "geschrieben" in text(tools.write_file.invoke(call("write_file", {"path": "notizen/a.txt", "content": "hallo"})))
    assert text(tools.read_file.invoke(call("read_file", {"path": "notizen/a.txt"}))) == "hallo"
    assert "a.txt" in text(tools.list_files.invoke(call("list_files", {"path": "notizen"})))
    assert "notizen/a.txt" in text(tools.search_files.invoke(call("search_files", {"pattern": "**/*.txt"})))


def test_write_does_not_overwrite_without_flag(workspace):
    tools.write_file.invoke(call("write_file", {"path": "a.txt", "content": "alt"}))
    assert "existiert bereits" in text(tools.write_file.invoke(call("write_file", {"path": "a.txt", "content": "neu"})))
    assert text(tools.read_file.invoke(call("read_file", {"path": "a.txt"}))) == "alt"
    tools.write_file.invoke(call("write_file", {"path": "a.txt", "content": "neu", "overwrite": True}))
    assert text(tools.read_file.invoke(call("read_file", {"path": "a.txt"}))) == "neu"


def test_paths_outside_workspace_are_rejected(workspace, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("geheim")
    (workspace / "link").symlink_to(secret)

    assert "außerhalb" in text(tools.read_file.invoke(call("read_file", {"path": "../secret.txt"})))
    assert "außerhalb" in text(tools.read_file.invoke(call("read_file", {"path": str(secret)})))
    assert "außerhalb" in text(tools.read_file.invoke(call("read_file", {"path": "link"})))
    assert "außerhalb" in text(tools.write_file.invoke(call("write_file", {"path": "../x.txt", "content": "x"})))
    assert not (tmp_path / "x.txt").exists()
    assert "geheim" not in text(tools.search_files.invoke(call("search_files", {"pattern": "../*"})))
    assert "secret" not in text(tools.search_files.invoke(call("search_files", {"pattern": "../*"})))


def test_generate_image_mock_returns_artifact(workspace, monkeypatch):
    from rag_chatpipline import config

    monkeypatch.setattr(config, "IMAGE_BACKEND", "mock")
    result = tools.generate_image.invoke(image_call("a cat"))
    assert (config.IMAGES_DIR / result.artifact["name"]).read_bytes().startswith(b"\x89PNG")


def test_generate_image_reports_errors_to_the_agent(workspace, monkeypatch):
    from rag_chatpipline import config

    monkeypatch.setattr(config, "IMAGE_BACKEND", "gibtsnicht")
    result = tools.generate_image.invoke(image_call("a cat"))
    assert "fehlgeschlagen" in result.content and result.artifact == {}


def test_agent_never_overwrites_knowledge_base_documents(workspace):
    from rag_chatpipline import config

    (config.DOCUMENTS_DIR / "richtlinie.txt").write_text("Original")
    reply = text(tools.write_file.invoke(call("write_file", {"path": "Dateien/richtlinie.txt", "content": "weg",
                                                             "overwrite": True})))
    assert "Wissensbasis" in reply
    assert (config.DOCUMENTS_DIR / "richtlinie.txt").read_text() == "Original"
    assert "geschrieben" in text(tools.write_file.invoke(call("write_file", {"path": "Dateien/neu.txt",
                                                                       "content": "neu"})))
