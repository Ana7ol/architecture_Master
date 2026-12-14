"""Use the wire protocol to catch differences between Python and MCP serialization."""

import asyncio
import json
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image


def test_stdio_roundtrip(tmp_path):
    (tmp_path / "model.py").write_text("nn.Sequential(nn.Linear(4,8), nn.ReLU())")
    Image.new("RGB", (81, 32)).save(tmp_path / "input.png")
    (tmp_path / "escape.txt").symlink_to(tmp_path.parent / "outside.txt")
    (tmp_path / ".hidden.txt").write_text("hidden")

    async def exercise():
        config = StdioServerParameters(
            command=sys.executable,
            args=["-m", "architecture_master.server", "--root", str(tmp_path)],
        )
        async with stdio_client(config) as (read, write), ClientSession(read, write) as client:
            await client.initialize()
            tools = {t.name for t in (await client.list_tools()).tools}
            assert {
                "graph_guide",
                "render_architecture",
                "inspect_source",
                "import_sequential",
                "save_architecture",
                "validate_architecture",
            } <= tools
            result = await client.get_prompt("reconstruct", {"source": "paper.pdf"})
            assert "paper.pdf" in result.messages[0].content.text

            async def call(tool, **kwargs):
                response = await client.call_tool(tool, kwargs)
                assert not response.isError, response.content
                return response

            scan = await call("scan_project")
            assert "candidates" in scan.structuredContent
            repo = await call("build_project", name="repo", entry="model.py", input_shape=["B", 4])
            assert repo.structuredContent["directory"] == "outputs/repo"
            assert (tmp_path / "outputs/repo/pipeline.svg").exists()
            error = await client.call_tool(
                "build_project", {"name": "other", "entry": "../model.py"}
            )
            assert error.isError
            guide = (await call("graph_guide")).structuredContent
            await call("validate_architecture", graph=guide["example"])
            source = guide["arch"]["example"]
            inline = (await call("compile_architecture", source=source)).structuredContent
            await call("validate_architecture", graph=inline)
            stored = (
                await call("compile_architecture", source=source, filename="text.arch")
            ).structuredContent
            assert stored["report"]["shapes"]["y"] == ["B", 64]
            await call("validate_architecture", graph=stored["path"])
            await call("build_model", graph=stored["path"], name="from_text")
            assert (tmp_path / "outputs/from_text/model.json").exists()
            assert (
                await client.call_tool(
                    "compile_architecture", {"source": source, "filename": "../bad.arch"}
                )
            ).isError
            image = await call("inspect_source", path="input.png")
            assert image.content[1].mimeType == "image/png"
            assert "81" in image.content[0].text
            result = await call("import_sequential", path="model.py", input_shape=["B", 4])
            graph = result.structuredContent
            await call("save_architecture", graph=graph, filename="model.json")
            saved = json.loads((tmp_path / "outputs/model.json").read_text())
            assert saved["name"] == "model"
            bundle = await call("build_model", graph="model.py", name="demo", input_shape=["B", 4])
            assert bundle.structuredContent["directory"] == "outputs/demo"
            assert (tmp_path / "outputs/demo/index.html").exists()
            for name in ("demo", "..", "/abs", "../bad", ".hidden"):
                error = await client.call_tool("build_model", {"graph": graph, "name": name})
                assert error.isError
            result = await call(
                "render_architecture", graph=graph, filename="interactive.html", preview=False
            )
            assert result.content[0].text == "outputs/interactive.html"
            assert len(result.content) == 1
            report = (
                await call("validate_architecture", graph="outputs/model.json")
            ).structuredContent
            assert report["shapes"]["relu_2"] == ["B", 8]
            rendered = await call(
                "render_architecture", graph="outputs/model.json", filename="model.svg", depth="all"
            )
            assert rendered.content[1].mimeType == "image/png"
            assert "B × 8" in (tmp_path / "outputs/model.svg").read_text()
            for path in ["../outside.txt", "escape.txt", ".hidden.txt"]:
                error = await client.call_tool("inspect_source", {"path": path})
                assert error.isError and "configured root" in error.content[0].text
            for name in ["model.svg", "../escape.svg", ".hidden.svg", "bad.py"]:
                error = await client.call_tool(
                    "render_architecture", {"graph": graph, "filename": name, "preview": False}
                )
                assert error.isError
            assert not (tmp_path / "escape.svg").exists()
            error = await client.call_tool(
                "import_sequential", {"path": "model.py", "input_shape": [1, 2]}
            )
            assert error.isError and "expected 4" in error.content[0].text

    asyncio.run(exercise())
