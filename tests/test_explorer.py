import json
import os
from pathlib import Path

import pytest

from architecture_master import render, render_html


def test_user_labels_never_become_html():
    name = '</script><img src=x onerror="bad()">'
    doc = render_html(
        {"name": name, "nodes": [{"id": "x", "op": "input", "shape": ["B"], "label": name}]}
    )
    assert name not in doc
    assert doc.count("</script>") == 2
    assert "default-src 'none'" in doc
    assert "__PAYLOAD__" not in doc


def test_drill_down_shapes_and_svg(tmp_path):
    playwright = pytest.importorskip("playwright.sync_api")
    out = render(json.loads(Path("examples/transformer.json").read_text()), tmp_path / "model.html")
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(channel=os.getenv("ARCHMASTER_BROWSER"), headless=True)
        page = browser.new_page(viewport={"width": 1430, "height": 920}, reduced_motion="reduce")
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.set_default_timeout(6000)
        page.goto(out.as_uri())
        assert page.locator("#stage [data-node]").count() == 7
        page.locator('[data-node="block:decoder"]').dblclick()
        page.get_by_role("button", name="Cross-attention", exact=True).click()
        page.locator("#inspect .primary").click()
        for name, value in [("B", "3"), ("S", "13"), ("T", "17")]:
            page.get_by_label("Dimension " + name, exact=True).fill(value)
        assert page.locator("#inspect .shape").inner_text() == "3 × 8 × 17 × 13"
        assert "5,304 elements" in page.locator("#inspect .memory").inner_text()
        assert "3 × 8 × 17 × 13" in page.locator('#stage [data-node="cross_scores"]').text_content()
        page.locator("#play").click()
        page.get_by_text("Pause", exact=True).click()
        page.locator("#crumbs button").first.click()
        page.select_option("#level", "2")
        assert page.locator("#stage [data-node]").count() == 80
        with page.expect_download() as downloaded:
            page.locator("#download").click()
        document = Path(downloaded.value.path()).read_text()
        assert "cross_scores" in document and "3 × 8 × 17 × 13" in document
        page.get_by_role("button", name="Reset", exact=True).click()
        page.set_viewport_size({"width": 390, "height": 840})
        page.select_option("#level", "0")
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        assert not errors
        browser.close()
