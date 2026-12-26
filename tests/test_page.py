"""Mở trang thật trên Chrome với mô hình thật: màn hình đầu không đè chữ, ảnh lạ thì không gọi tên bệnh.

Cần Playwright và Chrome (``python -m pip install playwright``); thiếu thì bỏ qua. Tập kiểm thử không gọi ra mạng: thời
tiết được thay bằng lỗi "không lấy được", trang vẫn phải dùng được.
"""

from __future__ import annotations

import shutil
import socket
import threading
import time
from pathlib import Path

import pytest
import sklearn.datasets

from durian_leaf.env import weather
from durian_leaf.serve import api, plain

sync_api = pytest.importorskip("playwright.sync_api")
CHROME = next(filter(None, map(shutil.which, ("google-chrome", "chrome", "chromium", "msedge"))), None)
WINDOWS_CHROME = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
if CHROME is None and WINDOWS_CHROME.exists():
    CHROME = str(WINDOWS_CHROME)
pytestmark = pytest.mark.skipif(CHROME is None, reason="máy này không có Chrome")

SIZES = ((1280, 720), (1366, 768), (1440, 900), (1536, 864), (1600, 900), (1920, 1080), (2560, 1440), (1024, 768),
         (820, 1180), (768, 1024), (390, 844), (360, 640))
TEMPLE = Path(sklearn.datasets.__file__).parent / "images" / "china.jpg"

# Mọi cặp chữ và ảnh trong khung công cụ ở màn hình đầu: hai ô không được chồng lên nhau, không ô nào lọt ra ngoài khung.
OVERLAPS = """() => {
  const shown = [...document.querySelectorAll('.tw .fld, .tw__samples, .tw__photo, .vc > *, .tw__hint')]
    .filter(e => e.offsetParent && e.textContent.trim() + e.querySelectorAll('img').length !== '0');
  const box = e => e.getBoundingClientRect(), frame = box(document.querySelector('.tw')), bad = [];
  shown.forEach((a, i) => {
    const p = box(a);
    if (p.bottom > frame.bottom + 1) bad.push(`${a.className} ra ngoài khung ${Math.round(p.bottom - frame.bottom)} px`);
    shown.slice(i + 1).forEach(b => {
      const q = box(b);
      if (Math.min(p.right, q.right) - Math.max(p.left, q.left) > 1 && Math.min(p.bottom, q.bottom) - Math.max(p.top, q.top) > 1)
        bad.push(`${a.className} đè ${b.className}`);
    });
  });
  if (document.documentElement.scrollWidth > innerWidth) bad.push('trang tràn ngang');
  return bad;
}"""


@pytest.fixture(scope="module")
def address():
    import uvicorn

    patch = pytest.MonkeyPatch()

    def no_network(*args, **kwargs):
        raise weather.WeatherError("Không lấy được thời tiết.")

    patch.setattr(weather, "fetch_daily", no_network)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(api.app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}/"
    server.should_exit = True
    thread.join(timeout=10)
    patch.undo()


@pytest.fixture()
def page(address):
    with sync_api.sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=CHROME, args=["--no-sandbox"])
        page = browser.new_context(locale="vi-VN").new_page()
        problems: list[str] = []
        page.on("pageerror", lambda error: problems.append(str(error)))
        page.goto(address)
        page.wait_for_function("document.querySelector('#vc [data-v=chip]').textContent !== 'Đang tải'")
        yield page
        browser.close()
        assert problems == []


def test_first_screen_holds_together_at_common_sizes(page):
    found = {}
    for width, height in SIZES:
        page.set_viewport_size({"width": width, "height": height})
        page.reload()
        page.wait_for_function("document.querySelector('#vc [data-v=chip]').textContent !== 'Đang tải'")
        page.wait_for_timeout(300)
        if bad := page.evaluate(OVERLAPS):
            found[f"{width}x{height}"] = bad
    assert found == {}


def test_a_photo_without_a_plant_names_no_disease_until_the_grower_insists(page):
    page.set_input_files("#file-input", str(TEMPLE))
    verdict = page.locator("#verdict")
    page.wait_for_function(f"document.querySelector('#verdict').innerText.includes('{plain.STRANGE_NAME}')")
    diseases = [item.name for item in plain.PLAIN.values()]
    assert not [name for name in diseases if name in verdict.inner_text()] and "%" not in verdict.inner_text()
    assert page.locator("#view-attn").is_disabled()
    assert page.locator("#flow .flow__s.is-no").count() == 5

    page.get_by_role("button", name="Đúng là sầu riêng, vẫn xem").click()
    page.wait_for_function(f"!document.querySelector('#verdict').innerText.includes('{plain.STRANGE_NAME}')")
    assert [name for name in diseases if name in verdict.inner_text()] and "Chỉ để tham khảo" in verdict.inner_text()
    assert page.get_by_role("button", name="Đúng là sầu riêng, vẫn xem").count() == 0

    page.locator("#samples .thumb").first.click()                         # ảnh sau thì lời khẳng định hết hiệu lực
    page.wait_for_function("document.querySelector('#verdict').innerText.includes('Khá chắc')")
