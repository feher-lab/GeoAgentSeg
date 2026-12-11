from pathlib import Path

from streamlit.testing.v1 import AppTest

from sinus_vlm.ui.file_picker import list_directory, initial_directory, directory_key


def test_listing_uses_only_metadata_and_filters_compound_extensions(tmp_path,monkeypatch):
    for name in ('secret.json','ct.NII.GZ','scan.nrrd','ordinary.txt','wrong.nii.gz.txt'):
        (tmp_path/name).write_text('synthetic-never-read',encoding='utf-8')
    (tmp_path/'folder').mkdir()
    def forbidden(*a,**kw):raise AssertionError('Browsing must not read files')
    monkeypatch.setattr(Path,'read_text',forbidden)
    monkeypatch.setattr(Path,'read_bytes',forbidden)
    assert list_directory(tmp_path,('.json',))==(['folder'],['secret.json'])
    assert list_directory(tmp_path,('.nii','.nii.gz','.nrrd'))==(['folder'],['ct.NII.GZ','scan.nrrd'])


def test_selected_original_file_opens_its_parent_and_missing_folder_falls_back(tmp_path):
    file=tmp_path/'api.json';file.write_text('{}',encoding='utf-8')
    assert initial_directory(file,tmp_path.parent)==tmp_path.resolve()
    assert initial_directory(None,tmp_path/'missing'/'child')==tmp_path.resolve()


def test_dialog_navigates_and_cancel_does_not_change_selected_path(tmp_path):
    folder=tmp_path/'nested';folder.mkdir()
    (folder/'valid.json').write_text('{"api_key":"fake-picker-never-read"}',encoding='utf-8')
    (folder/'wrong.txt').write_text('other',encoding='utf-8')
    source=('from sinus_vlm.ui.file_picker import select_local_file\n'
            f"select_local_file('选择测试文件',key='test_path',extensions=('.json',),initial_dir={str(tmp_path)!r})")
    app=AppTest.from_string(source).run(timeout=30)
    next(w for w in app.button if w.label=='选择测试文件').click().run(timeout=30)
    next(w for w in app.radio if w.label=='Folder').set_value('nested').run(timeout=30)
    next(w for w in app.button if w.label=='Open folder').click().run(timeout=30)
    assert not app.exception
    files=next(w for w in app.radio if w.label=='File')
    assert files.options==['valid.json']
    files.set_value('valid.json').run(timeout=30)
    next(w for w in app.button if w.label=='Cancel').click().run(timeout=30)
    assert not app.exception and app.session_state.test_path==''
    assert app.session_state[directory_key('test_path')]==str(folder)
    assert 'fake-picker-never-read' not in str(app)


def test_dialog_selection_retains_original_path_without_creating_copy(tmp_path):
    file=tmp_path/'model.json';file.write_text('{"api_key":"fake-picker-never-read"}',encoding='utf-8')
    source=('from sinus_vlm.ui.file_picker import select_local_file\n'
            f"select_local_file('选择测试文件',key='test_path',extensions=('.json',),initial_dir={str(tmp_path)!r})")
    app=AppTest.from_string(source).run(timeout=30)
    next(w for w in app.button if w.label=='选择测试文件').click().run(timeout=30)
    next(w for w in app.radio if w.label=='File').set_value('model.json').run(timeout=30)
    next(w for w in app.button if w.label=='Use this file').click().run(timeout=30)
    assert not app.exception
    assert app.session_state.test_path==str(file.resolve())
    assert list(tmp_path.iterdir())==[file]
    assert 'fake-picker-never-read' not in str(app)


def test_a_pasted_path_anywhere_on_the_computer_is_accepted_directly(tmp_path):
    """The CT can live anywhere: paste the file path (or a folder to browse from)."""
    from streamlit.testing.v1 import AppTest
    far = tmp_path / 'somewhere' / 'else'; far.mkdir(parents=True)
    ct = far / 'scan.nii.gz'; ct.write_bytes(b'x')
    script = ("import streamlit as st\nfrom sinus_vlm.ui.file_picker import select_local_file\n"
              "st.write('value=' + select_local_file('Choose CT', key='ct', extensions=('.nii.gz', '.nrrd'), initial_dir='.'))")
    app = AppTest.from_string(script).run(timeout=30)
    box = next(w for w in app.text_input if w.key == 'path_ct')
    box.set_value(f'"{ct}"').run(timeout=30)                       # quoted, as copied from Explorer
    assert not app.exception and app.session_state.ct == str(ct.resolve())
    next(w for w in app.text_input if w.key == 'path_ct').set_value(str(tmp_path / 'missing.nrrd')).run(timeout=30)
    assert app.error and app.session_state.ct == str(ct.resolve())  # a wrong path changes nothing
    next(w for w in app.text_input if w.key == 'path_ct').set_value(str(far)).run(timeout=30)
    assert app.session_state['_file_picker_open'] == 'ct'          # a folder opens the browser there
    assert next(w for w in app.radio if w.label == 'File').options == ['scan.nii.gz']


def test_every_ct_in_any_project_subfolder_is_found_but_not_labels_or_program_folders(tmp_path):
    from sinus_vlm.ui.file_picker import find_images
    for name in ('OA-CT/PhantomCT.nii', 'NasalSeg/images/P001_img.nrrd', 'NasalSeg/labels/P001_seg.nrrd',
                 'new data/deep/er/scan.nii.gz', 'results/job/result/maxillary_mask.nii.gz', '.venv/lib/x.nii',
                 'OA-CT/notes.txt', 'OA-CT/PhantomCT_seg.nii'):
        path = tmp_path / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b'x')
    found = [str(__import__('pathlib').Path(p).relative_to(tmp_path)).replace('\\', '/')
             for p in find_images(tmp_path, ('.nii', '.nii.gz', '.nrrd'))]
    assert found == ['NasalSeg/images/P001_img.nrrd', 'OA-CT/PhantomCT.nii', 'new data/deep/er/scan.nii.gz']
