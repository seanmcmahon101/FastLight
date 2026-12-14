"""UI regression checks on the embedded, local experiment report."""

from pathlib import Path

from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    browser = pw.chromium.launch(
        channel="chrome", headless=True, args=["--disable-gpu"]
    )
    for width, height in [(1360, 920), (390, 844)]:
        page = browser.new_page(viewport=dict(width=width, height=height))
        errors = []
        page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
        page.on("requestfailed", lambda r, errors=errors: errors.append(r.url))
        page.goto(Path("outputs/research/index.html").resolve().as_uri())
        page.screenshot(path=f"outputs/research/viewer-{width}.png", full_page=True)
        assert page.locator("#methods tr").count() == 4
        assert page.locator("#timebody tr").count() == 6
        page.select_option("#right", "average")
        assert page.locator("#truth").get_attribute("src") == "progressive/glossy.png"
        page.wait_for_load_state("networkidle")
        page.select_option("#right", "weights")
        assert page.locator("#truth").get_attribute("src").endswith("-weight.png")
        page.wait_for_load_state("networkidle")
        page.select_option("#group", "comparison")
        page.locator("nav button").last.click()
        page.select_option("#spp", "4")
        page.get_by_role("button", name="Standard cache").click()
        page.locator("input").press("ArrowRight")
        assert page.locator("input").input_value() == "51"
        assert (
            page.locator("#render").get_attribute("src")
            == "comparison/hidden/nrc-4/last.png"
        )
        page.get_by_role("button", name="Error map").click()
        page.select_option("#right", "original")
        assert page.locator("#render").get_attribute("src").endswith("error.png")
        page.select_option("#group", "grid")
        page.select_option("#spp", "64")
        page.wait_for_load_state("networkidle")
        assert page.evaluate(
            "Array.from(document.images).every(im=>im.complete && im.naturalWidth>0)"
        )
        assert page.evaluate("document.body.scrollWidth <= innerWidth")
        assert not errors, errors
        page.close()
    browser.close()
