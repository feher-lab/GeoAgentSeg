"""Logos and personal avatars."""
import io

import pytest
from PIL import Image

from sinus_vlm.ui import brand


def test_every_user_gets_an_initials_badge_and_can_replace_it_with_a_picture(tmp_path, monkeypatch):
    monkeypatch.setattr(brand, 'AVATAR_ROOT', tmp_path)
    assert brand.initials('dr_a') == 'DA' and brand.initials('admin') == 'AD' and brand.initials('dr.gao-yao') == 'DY'
    assert brand.user_avatar('dr_a').startswith('data:image/svg+xml;base64,') and brand.user_avatar('dr_a') != brand.user_avatar('dr_b')
    buffer = io.BytesIO(); Image.new('RGB', (300, 120), 'red').save(buffer, 'JPEG')
    path = brand.save_avatar('dr_a', buffer.getvalue())
    assert path == tmp_path / 'dr_a.png' and Image.open(path).size == (brand.AVATAR_SIZE, brand.AVATAR_SIZE)
    assert brand.user_avatar('dr_a').startswith('data:image/png;base64,')
    with pytest.raises(ValueError, match='not a picture'):
        brand.save_avatar('dr_a', b'not an image')
    brand.remove_avatar('dr_a')
    assert brand.user_avatar('dr_a').startswith('data:image/svg+xml')
    assert brand.LOGO.startswith('data:image/svg+xml;base64,') and '<script' not in brand.badge_svg('<script>')
