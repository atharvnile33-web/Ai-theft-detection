"""Labels drawn on the video, the alert photo and the alert clip.

Text is drawn with Pillow (smooth fonts). Small labels are rendered once and reused, so drawing them on
every live frame costs almost nothing.
"""
import os, datetime as dt
from collections import OrderedDict

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

RED, RED_DARK = (196, 64, 64), (150, 44, 44)          # RGB
INK, MUTED, WHITE = (24, 29, 36), (178, 188, 199), (255, 255, 255)
_fonts, _chips = {}, OrderedDict()
_FONT_FILES = {
    False: ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"],
    True: ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"],
}
_FONT_DIRS = [os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts"), "/usr/share/fonts/truetype/dejavu",
              "/usr/share/fonts/truetype/liberation", "/Library/Fonts", "/System/Library/Fonts/Supplemental"]


def font(size, bold=False):
    key = (int(size), bold)
    if key not in _fonts:
        f = None
        for name in _FONT_FILES[bold]:
            for d in _FONT_DIRS:
                p = os.path.join(d, name)
                if os.path.exists(p):
                    try:
                        f = ImageFont.truetype(p, key[0])
                        break
                    except OSError:
                        pass
            if f:
                break
        if f is None:
            try:
                f = ImageFont.load_default(key[0])
            except TypeError:
                f = ImageFont.load_default()
        _fonts[key] = f
    return _fonts[key]


def _tw(draw, text, f):
    l, t, r, b = draw.textbbox((0, 0), text, font=f)
    return r - l, b - t


def when_text(when):
    """('12:07:45 PM', 'Fri, 23 Oct 2026')"""
    return when.strftime("%I:%M:%S %p").lstrip("0"), when.strftime("%a, %d %b %Y")


def _blend(img, rgba, x, y):
    """Alpha-blend an RGBA numpy image onto a BGR frame at (x, y), clipped to the frame."""
    h, w = rgba.shape[:2]
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    part = rgba[y0 - y:y1 - y, x0 - x:x1 - x]
    a = part[:, :, 3:4].astype(np.float32) / 255.0
    roi = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = (roi * (1 - a) + part[:, :, 2::-1].astype(np.float32) * a).astype(np.uint8)


def chip(text, size, bg=(0, 0, 0, 165), fg=WHITE, dot=None, bold=False):
    """Rounded label as an RGBA numpy image (cached)."""
    key = (text, int(size), bg, fg, dot, bold)
    if key in _chips:
        _chips.move_to_end(key)
        return _chips[key]
    f = font(size, bold)
    tmp = ImageDraw.Draw(Image.new("RGBA", (4, 4)))
    w, h = _tw(tmp, text, f)
    pad, dd = int(size * .55), (int(size * .55) if dot else 0)
    W, H = w + 2 * pad + (dd + int(size * .45) if dot else 0), int(size * 1.75)
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, W - 1, H - 1), radius=int(H * .3), fill=bg)
    x = pad
    if dot:
        cy = H // 2
        d.ellipse((x, cy - dd // 2, x + dd, cy + dd // 2), fill=dot)
        x += dd + int(size * .45)
    d.text((x, (H - h) // 2 - d.textbbox((0, 0), text, font=f)[1]), text, font=f, fill=fg)
    arr = np.array(im)
    _chips[key] = arr
    if len(_chips) > 400:
        _chips.popitem(last=False)
    return arr


def put_chip(img, arr, x, y, anchor="tl"):
    h, w = arr.shape[:2]
    if "r" in anchor:
        x -= w
    if "b" in anchor:
        y -= h
    _blend(img, arr, int(x), int(y))
    return w, h


def scale(img):
    return max(0.75, img.shape[1] / 1280.0)


def corner_box(img, box, color_bgr, strong=False):
    """Thin box with bold corner brackets."""
    x1, y1, x2, y2 = map(int, box)
    s = scale(img)
    t = max(2, int((3 if strong else 2) * s))
    cv2.rectangle(img, (x1, y1), (x2, y2), color_bgr, 1, cv2.LINE_AA)
    L = int(min(x2 - x1, y2 - y1) * .22)
    for (px, py, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (px, py), (px + dx * L, py), color_bgr, t, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + dy * L), color_bgr, t, cv2.LINE_AA)


def person_label(img, box, text, color_bgr):
    s = scale(img)
    arr = chip(text, 15 * s, bg=(color_bgr[2], color_bgr[1], color_bgr[0], 235), bold=True)
    x1, y1 = int(box[0]), int(box[1])
    y = y1 - arr.shape[0] - 4 if y1 - arr.shape[0] - 4 >= 0 else y1 + 4
    put_chip(img, arr, x1, y)


def live_stamp(img, camera, when=None):
    """Small camera + clock label, bottom left (the web page shows its own label at the top)."""
    when = when or dt.datetime.now()
    t, d = when_text(when)
    s = scale(img)
    put_chip(img, chip("%s   %s   %s" % (camera, d, t), 13 * s), int(10 * s), img.shape[0] - int(10 * s), "bl")


def clip_stamp(img, camera, when, flagged):
    s = scale(img)
    t, d = when_text(when)
    put_chip(img, chip("ALERT CLIP   %s   %s   %s" % (camera, d, t), 14 * s, bg=(0, 0, 0, 175),
                       dot=RED if flagged else MUTED, bold=False), int(10 * s), img.shape[0] - int(10 * s), "bl")


def _overlap(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0, w) * max(0, h)


def alert_card(img, when, camera, location, conf, avoid=(), shop="", border=True):
    """The information card on the alert photo: date and time the photo was taken, camera, place and threat.
    It goes in the corner that covers the flagged people the least."""
    H, W = img.shape[:2]
    s = scale(img)
    t, d = when_text(when)
    f_tag, f_time, f_date = font(13 * s, True), font(34 * s, True), font(15 * s)
    f_cam, f_small = font(16 * s, True), font(13.5 * s)
    lines = [(camera or "Camera", f_cam, WHITE)]
    if location:
        lines.append((location, f_small, MUTED))
    lines.append(("Threat: High  (%d%% confidence)" % round(conf * 100), f_small, (255, 170, 170)))
    if shop:
        lines.append((shop, f_small, MUTED))
    tmp = ImageDraw.Draw(Image.new("RGB", (4, 4)))
    pad, gap = int(16 * s), int(6 * s)
    tag = "THEFT ALERT  \u2022  PHOTO TAKEN"
    tw_tag, th_tag = _tw(tmp, tag, f_tag)
    widths = [tw_tag + int(20 * s), _tw(tmp, t, f_time)[0], _tw(tmp, d, f_date)[0]] + [_tw(tmp, x, f)[0] for x, f, _ in lines]
    cw = min(int(W * .62), max(widths) + 2 * pad + int(6 * s))
    hts = [th_tag + int(12 * s), _tw(tmp, "8", f_time)[1], _tw(tmp, "Ag", f_date)[1]] + [_tw(tmp, "Ag", f)[1] for _, f, _ in lines]
    ch = sum(hts) + gap * (len(hts) + 2) + 2 * pad
    m = int(14 * s)
    spots = [(W - m - cw, m), (m, m), (W - m - cw, H - m - ch), (m, H - m - ch)]       # top right first
    x, y = min(spots, key=lambda p: sum(_overlap((p[0], p[1], p[0] + cw, p[1] + ch), b) for b in avoid))
    card = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    dr = ImageDraw.Draw(card)
    r = int(12 * s)
    dr.rounded_rectangle((0, 0, cw - 1, ch - 1), radius=r, fill=INK + (218,))
    dr.rounded_rectangle((0, 0, int(6 * s), ch - 1), radius=int(3 * s), fill=RED)
    cx, cy = pad + int(4 * s), pad
    dr.rounded_rectangle((cx, cy, cx + tw_tag + int(20 * s), cy + th_tag + int(12 * s)), radius=int(5 * s), fill=RED_DARK)
    dr.text((cx + int(10 * s), cy + int(6 * s) - dr.textbbox((0, 0), tag, font=f_tag)[1]), tag, font=f_tag, fill=WHITE)
    cy += th_tag + int(12 * s) + gap * 2
    for text, f, col in [(t, f_time, WHITE), (d, f_date, MUTED)]:
        dr.text((cx, cy - dr.textbbox((0, 0), text, font=f)[1]), text, font=f, fill=col)
        cy += _tw(tmp, "8" if f is f_time else "Ag", f)[1] + gap
    cy += gap
    dr.line((cx, cy, cw - pad, cy), fill=(70, 78, 88), width=max(1, int(s)))
    cy += gap * 2
    for text, f, col in lines:
        dr.text((cx, cy - dr.textbbox((0, 0), text, font=f)[1]), text, font=f, fill=col)
        cy += _tw(tmp, "Ag", f)[1] + gap
    _blend(img, np.array(card), x, y)
    if border:
        b = max(3, int(5 * s))
        cv2.rectangle(img, (b // 2, b // 2), (W - 1 - b // 2, H - 1 - b // 2), (64, 64, 196), b)
    return img
