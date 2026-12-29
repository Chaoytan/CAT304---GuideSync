"""Small line icons for the buttons, drawn from short SVG shapes, so no picture files are needed."""
from __future__ import annotations

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

SCALE = 4  # drawn larger than shown, so that it stays sharp on every screen
SHOWN = QSize(20, 16)  # wider than high: the extra part is the gap to the text
_SPEAKER = '<path d="M11 5 6 9H3v6h3l5 4z"/>'
SHAPES = {  # on a 24 x 24 square
    "add": '<path d="M12 5v14M5 12h14"/>',
    "back": '<path d="M20 12H4M10 6l-6 6 6 6"/>',
    "check": '<path d="M4 12.5 9.5 18 20 6.5"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3.5 2"/>',
    "close": '<path d="M6 6l12 12M18 6 6 18"/>',
    "down": '<path d="M12 4v16M6 14l6 6 6-6"/>',
    "edit": '<path d="M4 20l1-4L16 5l3 3L8 19zM13.5 7.5l3 3"/>',
    "export": '<path d="M12 3v12M7 10l5 5 5-5M4 20h16"/>',
    "folder": '<path d="M3 6h6l2 3h10v10H3z"/>',
    "left": '<path d="M20 12H4M10 6l-6 6 6 6"/>',
    "list": '<path d="M9 6h11M9 12h11M9 18h11M4 6h.01M4 12h.01M4 18h.01"/>',
    "mute": _SPEAKER + '<path d="M16 9.5l5 5M21 9.5l-5 5"/>',
    "phone": '<rect x="6.5" y="2.5" width="11" height="19" rx="2"/><path d="M11 18h2"/>',
    "play": '<path d="M7 4.5v15l12-7.5z" fill="{colour}"/>',
    "repeat": '<path d="M20 12a8 8 0 1 1-2.5-5.8L20 8.5M20 3.5v5h-5"/>',
    "restart": '<path d="M5 5v14M19 5.5v13L9 12z"/>',
    "right": '<path d="M4 12h16M14 6l6 6-6 6"/>',
    "stop": '<rect x="6" y="6" width="12" height="12" rx="1" fill="{colour}"/>',
    "up": '<path d="M12 20V4M6 10l6-6 6 6"/>',
    "unmute": _SPEAKER + '<path d="M15 9a4.2 4.2 0 0 1 0 6M18 6a8.5 8.5 0 0 1 0 12"/>',
}


def _picture(name: str, colour: str) -> QPixmap:
    left = -6 if name == "right" else 0  # this icon stands after the text, so its gap is on the other side
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{left} 0 30 24" fill="none" stroke="{colour}" '
           f'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">{SHAPES[name].replace("{colour}", colour)}</svg>')
    picture = QPixmap(SHOWN * SCALE)
    picture.fill(Qt.GlobalColor.transparent)
    painter = QPainter(picture)
    QSvgRenderer(QByteArray(svg.encode())).render(painter)
    painter.end()
    return picture


def icon(name: str, colour: str, disabled: str) -> QIcon:
    """Return a named icon, with another colour for a button that cannot be used now."""
    result = QIcon(_picture(name, colour))
    result.addPixmap(_picture(name, disabled), QIcon.Mode.Disabled)
    return result
