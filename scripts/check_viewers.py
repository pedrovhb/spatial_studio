# /// script
# dependencies = ["playwright", "pillow"]
# ///
"""Exercise an already running Studio and its standalone export in Chrome."""

import argparse
import shutil
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageChops, ImageStat
from playwright.sync_api import sync_playwright


def check_viewer(page, url, *, standalone):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda msg: errors.append(msg.text) if "WGSL" in msg.text else None)
    page.goto(url)
    if not standalone:
        page.wait_for_function("document.querySelector('#hudTiming').textContent.includes('ms')")
    canvas = page.locator("#gl" if standalone else "#viewport")
    cdp = page.context.new_cdp_session(page)

    def snapshot():
        # Ignore overlaid controls, hints and changing frame timings.
        image = Image.open(BytesIO(canvas.screenshot())).convert("RGB")
        w, h = image.size
        return image.crop((w // 4, h // 4, 3 * w // 4, 3 * h // 4))

    def gesture(start, finish):
        box = canvas.bounding_box()
        for event, offsets in [("touchStart", start), ("touchMove", finish), ("touchEnd", [])]:
            points = [
                {"id": i, "x": box["x"] + box["width"] / 2 + x, "y": box["y"] + box["height"] / 2 + y}
                for i, (x, y) in enumerate(offsets)
            ]
            cdp.send("Input.dispatchTouchEvent", {"type": event, "touchPoints": points})
        assert page.evaluate("visualViewport.scale") == 1, "Gesture zoomed the document"

    def expect_view(original, *, changed):
        for _ in range(20):
            difference = ImageChops.difference(original, snapshot())
            if (max(ImageStat.Stat(difference).mean) > 2) == changed:
                return
            page.wait_for_timeout(100)
        raise AssertionError(f"Unexpected camera result for {url}, expected change={changed}, {errors}")

    for w, h in [(390, 844), (844, 390)]:
        page.set_viewport_size({"width": w, "height": h})
        if not standalone:
            page.locator("#toolsBtn").tap()
            assert page.locator("#passSelect").is_visible()
            page.locator("#toolsBtn").tap()
            page.locator("#focusBtn").tap()
            assert not page.locator(".mobile-tabbar").is_visible()
            page.locator("#focusBtn").tap()
        for _ in range(30):
            original = snapshot()
            if max(ImageStat.Stat(original).stddev) > 5:
                break
            page.wait_for_timeout(100)
        else:
            raise AssertionError(f"Blank canvas for {url} at {w}x{h}, {errors}")
        gesture([(0, 0)], [(80, 30)])
        expect_view(original, changed=True)
        rotated = snapshot()
        gesture([(-40, 0), (40, 0)], [(-60, 15), (115, 15)])
        expect_view(rotated, changed=True)
        page.locator("#resetBtn" if standalone else "#mobileResetBtn").tap()
        expect_view(original, changed=False)
        assert not errors, errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("html", type=Path)
    parser.add_argument("--chrome", default="google-chrome")
    parser.add_argument("--flag", action="append", default=[])
    args = parser.parse_args()
    chrome = shutil.which(args.chrome)
    if not chrome:
        parser.error(f"Chrome executable not found: {args.chrome}")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=False, executable_path=chrome, args=args.flag)
        for url, standalone in [(args.url, False), (args.html.resolve().as_uri(), True)]:
            page = browser.new_page(viewport={"width": 390, "height": 844}, has_touch=True, is_mobile=True)
            check_viewer(page, url, standalone=standalone)
            page.close()
        browser.close()
