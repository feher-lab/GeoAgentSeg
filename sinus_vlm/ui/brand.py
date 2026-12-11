"""Logos and avatars: the workstation mark, and a personal avatar for every user.

- ``LOGO_SVG``: the letters SSA (SinusSegAgent); deliberately not a drawn symbol.
- ``user_avatar(username)``: the picture the user uploaded (``config/avatars/<name>.png``)
  or, by default, a badge with their initials in a colour derived from the name.
Everything is generated locally; nothing is fetched from the network.
"""
import base64
import hashlib
import io
from pathlib import Path

AVATAR_ROOT = Path(__file__).resolve().parents[2] / 'config' / 'avatars'

NAME = 'SinusSegAgent'
# The system logo is its letters, nothing drawn: "SSA" on the action colour.
LOGO_SVG = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><circle cx="32" cy="32" r="32" fill="#0E6F6A"/>'
            '<text x="32" y="33" text-anchor="middle" dominant-baseline="central" fill="#fff" '
            'font-family="IBM Plex Sans, Segoe UI, Arial, sans-serif" font-weight="600" font-size="21" '
            'letter-spacing=".5">SSA</text></svg>')
BADGE_COLOURS = ('#2F5D8A', '#7A4E9C', '#B4532A', '#2E7D5B', '#9B3D5E', '#5B6B7A', '#8A6D1F', '#3F6FA8')
AVATAR_SIZE = 160
MAX_UPLOAD = 4 * 1024 * 1024


def data_uri(svg):
    return 'data:image/svg+xml;base64,' + base64.b64encode(svg.encode('utf-8')).decode('ascii')


LOGO = data_uri(LOGO_SVG)


def initials(name):
    """Up to two letters: 'dr_a' -> 'DA', 'admin' -> 'AD', '王医生' -> '王医'."""
    parts = [p for p in str(name).replace('-', '_').replace('.', '_').split('_') if p]
    if len(parts) >= 2:
        return (parts[0][0] + parts[-1][0]).upper()
    return (parts[0][:2] if parts else '?').upper()


def badge_svg(name):
    colour = BADGE_COLOURS[int(hashlib.sha256(str(name).encode('utf-8')).hexdigest(), 16) % len(BADGE_COLOURS)]
    text = initials(name).replace('&', '').replace('<', '')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><circle cx="32" cy="32" r="32" fill="{colour}"/>'
            f'<text x="32" y="33" text-anchor="middle" dominant-baseline="central" fill="#fff" '
            f'font-family="IBM Plex Sans, Segoe UI, Arial, sans-serif" font-weight="600" font-size="25">{text}</text></svg>')


def avatar_path(username):
    return AVATAR_ROOT / f'{username}.png'


def user_avatar(username):
    """What to show for this user: their uploaded picture (as a data URI) or the initials badge."""
    path = avatar_path(username)
    try:
        if path.is_file() and path.stat().st_size <= MAX_UPLOAD:
            return 'data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode('ascii')
    except OSError:
        pass
    return data_uri(badge_svg(username))


def save_avatar(username, content):
    """Store an uploaded picture as a square PNG. Raises ValueError for anything that is not an image."""
    from PIL import Image, ImageOps
    if len(content) > MAX_UPLOAD:
        raise ValueError('The picture is larger than 4 MB.')
    try:
        image = Image.open(io.BytesIO(content)); image.load()
    except Exception as error:
        raise ValueError('That file is not a picture the workstation can read (use PNG or JPG).') from error
    image = ImageOps.fit(ImageOps.exif_transpose(image).convert('RGB'), (AVATAR_SIZE, AVATAR_SIZE))
    path = avatar_path(username)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, 'PNG')
    return path


def remove_avatar(username):
    avatar_path(username).unlink(missing_ok=True)
