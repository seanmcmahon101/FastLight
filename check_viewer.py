"""Optional offline smoke test using an isolated headless Chrome context."""

from pathlib import Path

from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="chrome", headless=True)
    for width, height in [(1240, 860), (390, 844)]:
        page = browser.new_page(viewport=dict(width=width, height=height))
        errors = []
        page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
        page.goto(Path("outputs/bench/index.html").resolve().as_uri())
        page.screenshot(path=f"outputs/viewer-{width}.png", full_page=True)
        assert page.locator("tbody tr").count() == 4
        page.locator("nav button").last.click()
        page.select_option("#spp", "4")
        page.get_by_role("button", name="Standard cache").click()
        page.locator("input").press("ArrowRight")
        assert page.locator("input").input_value() == "51"
        assert (
            page.locator("#render").get_attribute("src")
            == "hidden/nrc-4/run-0/last.png"
        )
        assert page.evaluate("document.body.scrollWidth <= innerWidth")
        assert not errors, errors
        page.close()
    browser.close()
