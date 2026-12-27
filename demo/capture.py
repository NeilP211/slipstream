"""Open demo/index.html in headless Chrome: check that it runs offline, or capture docs/hero.gif.

    uv run --with playwright python demo/capture.py --check [--shot FILE.png]
    uv run --with playwright python demo/capture.py --gif docs/hero.gif

`--check` plays the page for a few seconds, clicks every control, and fails on a console
message, a page error, or any request other than the page file itself. `--gif` steps the page
through its two replays at 1x speed and needs ffmpeg and gifsicle. Both use the installed
Google Chrome.
"""

from __future__ import annotations

import argparse
import math
import subprocess
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "demo" / "index.html").as_uri()
WIDTH = 1144
FPS = 10


def open_page(p, height: int, log: list[str]):
    browser = p.chromium.launch(channel="chrome", args=["--mute-audio"])
    page = browser.new_page(viewport={"width": WIDTH, "height": height})
    page.on("request", lambda r: log.append(f"request {r.url}"))
    page.on("console", lambda m: log.append(f"console {m.type}: {m.text}"))
    page.on("pageerror", lambda e: log.append(f"page error: {e}"))
    page.goto(PAGE)
    return browser, page


def check(shot: Path | None) -> int:
    log: list[str] = []
    with sync_playwright() as p:
        browser, page = open_page(p, 900, log)
        page.wait_for_timeout(3000)
        moved = page.locator("#step").inner_text()
        buttons = page.locator("button")
        for i in range(buttons.count()):
            buttons.nth(i).click()
        page.locator(".pool .other").first.click()
        page.evaluate("demo.show(8)")
        page.wait_for_timeout(200)
        blocks = page.locator(".pool .mine").count()
        lanes = page.locator(".lanes .r").all_inner_texts()
        if shot:
            page.screenshot(path=shot)
        browser.close()
    requests = [x for x in log if x.startswith("request ")]
    other = [x for x in log if not x.startswith("request ")]
    print(f"after 3 s of play: {moved}; {blocks} blocks of the followed chat; race: {lanes}")
    print(f"requests: {len(requests)} (only the page file: {requests == [f'request {PAGE}']})")
    print(f"console messages and page errors: {len(other)}")
    for x in other:
        print("  " + x)
    offline = requests == [f"request {PAGE}"]
    return 0 if offline and not other and blocks and not moved.startswith("step 1 ") else 1


def gif(out: Path) -> int:
    with sync_playwright() as p, tempfile.TemporaryDirectory() as tmp:
        browser, page = open_page(p, 900, [])
        # down to the race, the last panel that moves, and the gap below it
        race = page.locator("section[aria-label=Race]").bounding_box()
        clip = {"x": 0, "y": 0, "width": WIDTH, "height": round(race["y"] + race["height"] + 16)}
        seconds = max(page.evaluate("demo.duration"), page.evaluate("demo.raceEnd()"))
        frames = math.ceil(seconds * FPS) + 1
        for i in range(frames):
            page.evaluate(f"demo.show({i / FPS})")
            page.screenshot(path=f"{tmp}/{i:04d}.png", clip=clip)
        browser.close()
        raw = f"{tmp}/raw.gif"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", f"{tmp}/%04d.png",
             "-vf", "split[a][b];[a]palettegen=max_colors=48:stats_mode=full[p];"
             "[b][p]paletteuse=dither=none", raw], check=True)  # fmt: skip
        # Hold the last frame before the loop starts again.
        subprocess.run(
            ["gifsicle", "-O3", raw, "-d10", f"#0-{frames - 2}", "-d250", "#-1", "-o", str(out)],
            check=True)  # fmt: skip
    print(f"wrote {out}: {frames} frames, {out.stat().st_size / 1e6:.2f} MB")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--shot", type=Path)
    ap.add_argument("--gif", type=Path)
    a = ap.parse_args()
    return gif(a.gif) if a.gif else check(a.shot)


if __name__ == "__main__":
    raise SystemExit(main())
