"""Phone remote for `python main.py --phone`: a small web page that works without looking.

The wearer swipes or taps anywhere on the screen: left, right, up = repeat,
down = mute, tap = confirm. Screen readers (TalkBack, VoiceOver) keep swipes for
themselves, so a second page, <address>/buttons, has normal big buttons. A web
page cannot read the phone's volume buttons.

The phone is only a remote control. The camera, detection and speech stay on the
laptop, and the wearer still hears everything through the laptop's earphones.
Nothing is installed on the phone: it opens the page in its browser, on the same
Wi-Fi as the laptop.

A swipe or press is only put in a queue here. The main loop takes it out and
handles it like a key press, so this web thread never touches the route or voice.
The address contains a random code, new for every run, so other people on the
Wi-Fi cannot press the buttons unless they are given the address.
"""
from __future__ import annotations

import json
import queue
import secrets
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

import cv2
import numpy as np

from src import config

BUTTONS = {"confirm": "Confirm", "left": "Left", "right": "Right", "repeat": "Repeat", "mute": "Mute or unmute"}
SAME_BUTTON_GAP_S = 0.7  # a second press of the same button this soon is an accidental double tap

_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GuideSync remote</title>
<style>
html,body{height:100%;margin:0;overflow:hidden;overscroll-behavior:none}
body{background:#16191f;color:#f1f4f8;font-family:system-ui,sans-serif;display:flex;flex-direction:column;
gap:12px;padding:12px;box-sizing:border-box;user-select:none;-webkit-user-select:none;-webkit-touch-callout:none}
button{flex:1;border:0;border-radius:16px;font-size:2rem;font-weight:700;background:#2dd4bf;color:#16191f;
touch-action:manipulation}
button:active{background:#fff}
button:focus-visible{outline:5px solid #ffd43b}
.row{flex:1;display:flex;gap:12px}
.other{background:#c3cad5}
#status{margin:0;min-height:1.5em;font-size:1.2rem;text-align:center}
#pad{flex:1;display:grid;grid-template:1fr 1fr 1fr/1fr 1fr 1fr;place-items:center;text-align:center;
border:2px solid #3a4250;border-radius:16px;font-size:1.4rem;font-weight:700;touch-action:none}
#pad .up{grid-area:1/2}#pad .left{grid-area:2/1}#pad .tap{grid-area:2/2;color:#2dd4bf}
#pad .right{grid-area:2/3}#pad .down{grid-area:3/2}
a{color:#9aa4b2;text-align:center;padding:12px}
.reader{position:absolute;width:1px;height:1px;padding:0;overflow:hidden;clip-path:inset(50%)}
</style></head><body>
BODY_HERE
<p id="status" role="alert"></p>
<script>
const names = NAMES_HERE, address = "ADDRESS_HERE", status = document.getElementById("status");
const vibrate = pattern => navigator.vibrate && navigator.vibrate(pattern);
async function send(button) {
  if (!names[button]) return;
  try {
    const reply = await fetch(address + "/" + button, {method: "POST", signal: AbortSignal.timeout(3000)});
    if (!reply.ok) throw new Error();
    status.textContent = "";
    vibrate(60);
  } catch (e) {
    status.textContent = "";
    status.textContent = "Not connected to the laptop. " + names[button] + " was not sent.";
    vibrate([60, 80, 60, 80, 60]);
  }
}
SCRIPT_HERE
</script></body></html>"""

_BUTTON_SCRIPT = """
document.querySelectorAll("button").forEach(b => b.addEventListener("click", () => send(b.dataset.button)));
"""

# A finger that moves less than 15 px is a tap; 50 px or more, clearly in one
# direction, is a swipe; anything between is ignored.
_SWIPE_SCRIPT = """
const pad = document.getElementById("pad");
let start = null, fingers = 0;
addEventListener("pointerdown", e => {
  fingers += 1;
  start = fingers === 1 ? {x: e.clientX, y: e.clientY, time: e.timeStamp, id: e.pointerId} : null;
});
addEventListener("pointercancel", () => { fingers = Math.max(0, fingers - 1); start = null; });
addEventListener("pointerup", e => {
  fingers = Math.max(0, fingers - 1);
  if (!start || e.pointerId !== start.id) return;
  const dx = e.clientX - start.x, dy = e.clientY - start.y, time = e.timeStamp - start.time;
  const along = Math.max(Math.abs(dx), Math.abs(dy)), across = Math.min(Math.abs(dx), Math.abs(dy));
  start = null;
  if (along < 15 && time < 700) send("confirm");
  else if (along >= 50 && along >= 1.5 * across)
    send(Math.abs(dx) > Math.abs(dy) ? (dx < 0 ? "left" : "right") : (dy < 0 ? "repeat" : "mute"));
  // A swipe from the edge of the screen can mean "back". Stay on this page instead.
  if (!history.state) history.pushState("stay", "");
});
addEventListener("popstate", () => history.pushState("stay", ""));
addEventListener("contextmenu", e => e.preventDefault());
"""


def buttons_for_route(route_mode: str) -> tuple[str, ...]:
    """Return the buttons that do something in this route mode."""
    return {
        "none": ("repeat", "mute"),
        "basic": ("confirm", "repeat", "mute"),
    }.get(route_mode, tuple(BUTTONS))


def _fill(body: str, script: str, buttons: tuple[str, ...], address: str) -> bytes:
    """Put the changing parts into the page."""
    names = json.dumps({name: BUTTONS[name] for name in buttons})
    page = _PAGE.replace("BODY_HERE", body).replace("SCRIPT_HERE", script)
    return page.replace("NAMES_HERE", names).replace("ADDRESS_HERE", address).encode("utf-8")


def _swipe_page(buttons: tuple[str, ...], address: str) -> bytes:
    """Build the main page: the whole screen takes swipes and taps."""
    guide = {"repeat": ("up", "\u2191<br>Repeat"), "left": ("left", "\u2190<br>Left"), "confirm": ("tap", "Tap<br>Confirm"),
             "right": ("right", "\u2192<br>Right"), "mute": ("down", "Mute<br>\u2193")}
    words = "".join(f'<div class="{guide[n][0]}">{guide[n][1]}</div>' for n in guide if n in buttons)
    link = f'<a class="reader" href="{address}/buttons">Screen reader users: open the page with buttons</a>'
    return _fill(f'{link}\n<div id="pad">{words}</div>', _SWIPE_SCRIPT, buttons, address)


def _button_page(buttons: tuple[str, ...], address: str) -> bytes:
    """Build the page with normal buttons; left and right share one row."""
    def button(name: str) -> str:
        other = ' class="other"' if name in ("repeat", "mute") else ""
        return f'<button type="button"{other} data-button="{name}">{BUTTONS[name]}</button>'

    rows = [button(n) for n in buttons if n not in ("left", "right")]
    if "left" in buttons:
        rows.insert(1, f'<div class="row">{button("left")}{button("right")}</div>')
    return _fill("\n".join(rows), _BUTTON_SCRIPT, buttons, address)


def local_address() -> str:
    """Return this laptop's address on the Wi-Fi (no data is sent to find it)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("192.0.2.1", 9))  # an address reserved for examples
            return probe.getsockname()[0]
        except OSError:
            return socket.gethostbyname(socket.gethostname())


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # on Windows, True would let two programs share the port


class PhoneRemote:
    """Serves the two pages and hands the presses to the main loop."""

    def __init__(self, route_mode: str, port: int = config.PHONE_PORT, host: str = "0.0.0.0") -> None:
        self._buttons = buttons_for_route(route_mode)
        self._code = secrets.token_hex(4)
        self._pages = {
            self.path: _swipe_page(self._buttons, self.path),
            f"{self.path}/buttons": _button_page(self._buttons, self.path),
        }
        self._presses: queue.Queue[str] = queue.Queue(maxsize=5)
        self._last: tuple[str, float] = ("", 0.0)
        self._lock = threading.Lock()
        self._server = _Server((host, port), self._handler())
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def path(self) -> str:
        return f"/{self._code}"

    @property
    def url(self) -> str:
        return f"http://{local_address()}:{self.port}{self.path}"

    def start(self) -> "PhoneRemote":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def press(self, button: str) -> None:
        """Queue one press; ignore an accidental double tap and presses that pile up."""
        with self._lock:
            now = time.monotonic()
            last_button, last_time = self._last
            if button == last_button and now - last_time < SAME_BUTTON_GAP_S:
                return
            self._last = (button, now)
        try:
            self._presses.put_nowait(button)
        except queue.Full:
            pass

    def next_press(self) -> Optional[str]:
        """Return the oldest waiting press, or None. Called by the main loop."""
        try:
            return self._presses.get_nowait()
        except queue.Empty:
            return None

    def qr_picture(self, size: int = 420) -> np.ndarray:
        """Return the address as a QR code that the phone camera can open."""
        code = cv2.QRCodeEncoder.create().encode(self.url)
        code = cv2.copyMakeBorder(code, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
        return cv2.resize(code, (size, size), interpolation=cv2.INTER_NEAREST)

    def _handler(remote) -> type[BaseHTTPRequestHandler]:  # noqa: N805  ("self" is the request below)
        class Handler(BaseHTTPRequestHandler):
            timeout = 5  # drop a phone that connects but sends nothing

            def _reply(self, code: int, body: bytes = b"") -> None:
                self.send_response(code)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                page = remote._pages.get(self.path)
                self._reply(200 if page else 404, page or b"")

            def do_POST(self) -> None:
                code, _, button = self.path.rpartition("/")
                if code == remote.path and button in remote._buttons:
                    remote.press(button)
                    self._reply(204)
                else:
                    self._reply(404)

            def log_message(self, *args) -> None:
                """Keep the console quiet."""

        return Handler
