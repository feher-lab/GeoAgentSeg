"""Shared AppTest helpers."""


def pick_local_file(app,key,label,path):
    """Open the real in-page picker at the test folder, then select a real file."""
    from pathlib import Path
    from sinus_vlm.ui.file_picker import directory_key
    path=Path(path).resolve()
    app.session_state[directory_key(key)]=str(path.parent)
    next(w for w in app.button if w.label==label).click().run(timeout=45)
    assert not app.exception
    next(w for w in app.radio if w.label=='File').set_value(path.name).run(timeout=45)
    next(w for w in app.button if w.label=='Use this file').click().run(timeout=45)
    assert not app.exception
    return app


TEST_USER='dr_a'


def make_account(tmp_path,monkeypatch,name=TEST_USER,role='admin'):
    """No accounts any more: only keep avatars inside the test folder."""
    from sinus_vlm.ui import brand
    monkeypatch.setattr(brand,'AVATAR_ROOT',tmp_path/'avatars')


def sign_in(app,name=TEST_USER,password=None):
    """There is no sign-in; kept so existing tests read the same."""
    return app
