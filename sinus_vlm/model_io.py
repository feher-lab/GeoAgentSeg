"""Model-agnostic input/output helpers so any vision model can be used.

* ``extract_json_text`` recovers the JSON object from replies of models without a
  JSON mode: it drops <think>…</think> reasoning, markdown fences and prose around
  the object. The strict task validators still check every field afterwards.
* ``fit_images`` respects per-model limits (``max_images`` per request and
  ``max_image_side`` in pixels) by tiling consecutive images into labelled sheets
  and downscaling, instead of failing on models with small image budgets.
"""
import json
import re
from pathlib import Path

from PIL import Image, ImageDraw

_THINK = re.compile(r'<think>.*?</think>', re.S | re.I)


def _balanced_object(text, start):
    depth, quoted, escaped = 0, False, False
    for index in range(start, len(text)):
        char = text[index]
        if quoted:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if char == '"':
            quoted = True
        elif char == '{':
            depth += 1
        elif char == '}':
            depth -= 1
            if depth == 0:
                return text[start:index + 1]
    return None


def extract_json_text(text):
    """Return the first parseable top-level JSON object in ``text`` (or ``text``)."""
    if not isinstance(text, str):
        return text
    cleaned = _THINK.sub('', text)
    if '</think>' in cleaned.lower():            # reasoning without an opening tag
        cleaned = re.split(r'</think>', cleaned, flags=re.I)[-1]
    cleaned = cleaned.strip()
    try:
        json.loads(cleaned)
        return cleaned
    except ValueError:
        pass
    for match in re.finditer(r'\{', cleaned):
        candidate = _balanced_object(cleaned, match.start())
        if candidate is None:
            continue
        try:
            if isinstance(json.loads(candidate), dict):
                return candidate
        except ValueError:
            continue
    return text


def _shrink(image, max_side):
    if max_side and max(image.size) > max_side:
        factor = max_side / max(image.size)
        image = image.resize((max(1, int(image.width * factor)), max(1, int(image.height * factor))),
                             Image.Resampling.LANCZOS)
    return image


def fit_images(paths, max_images=None, max_side=None, out_dir=None):
    """Return image paths that respect the model's limits (originals if none apply)."""
    paths = [Path(p) for p in paths]
    if not paths or (not max_images or len(paths) <= max_images) and not max_side:
        return paths
    out_dir = Path(out_dir) if out_dir else paths[0].parent / '_model_inputs'
    out_dir.mkdir(parents=True, exist_ok=True)
    count = min(len(paths), max_images or len(paths))
    groups = [paths[round(i * len(paths) / count):round((i + 1) * len(paths) / count)] for i in range(count)]
    results = []
    for number, group in enumerate(groups, 1):
        if len(group) == 1 and max_side:
            with Image.open(group[0]) as source:
                if max(source.size) <= max_side:
                    results.append(group[0])
                    continue
                image = _shrink(source.convert('RGB'), max_side)
        else:
            tiles = []
            for path in group:
                with Image.open(path) as source:
                    tiles.append((path, source.convert('RGB')))
            width = max(tile.width for _, tile in tiles)
            height = sum(tile.height + 24 for _, tile in tiles)
            image = Image.new('RGB', (width, height), (15, 22, 32))
            draw = ImageDraw.Draw(image)
            y = 0
            for path, tile in tiles:
                draw.text((6, y + 5), f'[{paths.index(path) + 1}/{len(paths)}] {path.name}', fill='white')
                image.paste(tile, (0, y + 24))
                y += tile.height + 24
            image = _shrink(image, max_side)
        target = out_dir / f'model_input_{number:02d}.png'
        image.save(target)
        results.append(target)
    return results
