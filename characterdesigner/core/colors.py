"""Named colours that fit together, and simple colour changes. All values are sRGB from 0 to 1."""

from __future__ import annotations

import colorsys

import numpy as np

NAMES = {
    # neutral
    "white": "#f4f1ea", "cream": "#efe3c8", "light_gray": "#c5c8cc", "gray": "#8b9097", "dark_gray": "#4c5058", "charcoal": "#33363d", "black": "#212228",
    # reds and pinks
    "red": "#c9403a", "dark_red": "#8c2b2f", "wine": "#6d2438", "coral": "#ee7d66", "salmon": "#f2a38c", "pink": "#ee9fb8", "hot_pink": "#e0568c", "rose": "#c9788a",
    # orange, yellow, brown
    "orange": "#e8803a", "rust": "#b0552f", "mustard": "#d3a138", "yellow": "#f2cc52", "straw": "#ecd796", "gold": "#d9ab4a", "tan": "#cfa878", "beige": "#dcc7a3", "camel": "#b98a58",
    "brown": "#7d5438", "dark_brown": "#4d3427", "leather": "#8f5a35",
    # greens
    "mint": "#8fe0a6", "green": "#4f9e58", "dark_green": "#2f5f43", "olive": "#77793f", "lime": "#a5cc4b", "sage": "#9db591", "teal": "#2f8f8c", "army": "#5d6446",
    # blues and purples
    "sky": "#8cc6ea", "blue": "#3f74c4", "royal": "#3350b8", "navy": "#28345c", "denim": "#4c6d9c", "light_denim": "#84a4c8", "dark_denim": "#2f4265", "turquoise": "#45bfc0",
    "purple": "#7b56ab", "lavender": "#b7a3dc", "plum": "#5c3560", "midnight": "#1f2140",
    # skin
    "skin_porcelain": "#fde3d2", "skin_fair": "#fdd6b6", "skin_light": "#f8c6a0", "skin_tan": "#e2a678", "skin_olive": "#c08a5c", "skin_brown": "#9a6642", "skin_dark": "#74492f", "skin_deep": "#4f3122",
    # hair
    "hair_black": "#2b2629", "hair_espresso": "#40291f", "hair_brown": "#6d4029", "hair_chestnut": "#8b4a2b", "hair_auburn": "#9c4426", "hair_ginger": "#d1692f", "hair_dark_blonde": "#ab8350",
    "hair_blonde": "#e5bf6e", "hair_platinum": "#f0e2bd", "hair_gray": "#9b9a9c", "hair_silver": "#cfd1d6", "hair_white": "#efece6",
    # metal and glass
    "silver": "#c3c8ce", "steel": "#8d949d", "brass": "#c49a4a", "glass": "#a9cfdf",
}


def color(value, where: str = "color") -> np.ndarray:
    """A name, "#rrggbb", or a name with a change: "blue dark", "red light", "mint pale", "pink vivid"."""
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, (list, tuple)) and len(value) == 3:
        return np.array([v / 255 if max(value) > 1 else v for v in value], float)

    from .registry import SettingError, suggest
    if not isinstance(value, str):
        raise SettingError(f'{where}: {value!r} is no colour. Write a name or "#rrggbb" in quotes')
    first, *changes = value.strip().split()
    if first.startswith("#"):
        code = first[1:]
        if len(code) == 3:
            code = "".join(c * 2 for c in code)
        try:
            result = np.array([int(code[i:i + 2], 16) for i in (0, 2, 4)]) / 255
        except ValueError:
            raise SettingError(f"{where}: {value!r} is no colour") from None
    elif first in NAMES:
        result = color(NAMES[first])
    else:
        raise SettingError(f"{where}: colour {first!r} does not exist{suggest(first, NAMES)}. All names: characterdesigner list colors")

    for change in changes:
        if change not in CHANGES:
            raise SettingError(f"{where}: {change!r} is no colour change. Possible: {', '.join(CHANGES)}")
        result = CHANGES[change](result)
    return result


def shift(rgb: np.ndarray, hue: float = 0, saturation: float = 1, value: float = 1) -> np.ndarray:
    h, s, v = colorsys.rgb_to_hsv(*np.clip(rgb, 0, 1))
    return np.array(colorsys.hsv_to_rgb((h + hue) % 1, min(s * saturation, 1), min(v * value, 1)))


def mix(a, b, amount: float) -> np.ndarray:
    return color(a) * (1 - amount) + color(b) * amount


CHANGES = {
    "dark": lambda c: shift(c, value=0.70), "darker": lambda c: shift(c, value=0.48), "light": lambda c: mix(c, "#ffffff", 0.28), "lighter": lambda c: mix(c, "#ffffff", 0.52),
    "pale": lambda c: mix(shift(c, saturation=0.6), "#ffffff", 0.22), "vivid": lambda c: shift(c, saturation=1.3, value=1.06), "muted": lambda c: shift(c, saturation=0.62, value=0.96),
    "warm": lambda c: np.clip(c * [1.06, 1.0, 0.90], 0, 1), "cool": lambda c: np.clip(c * [0.92, 1.0, 1.07], 0, 1),
}


def to_hex(rgb: np.ndarray) -> str:
    return "#" + "".join(f"{int(round(float(np.clip(c, 0, 1)) * 255)):02x}" for c in rgb)
