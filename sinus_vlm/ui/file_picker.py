"""Browse original local paths without uploading or copying file contents."""
import os
from pathlib import Path
from hashlib import sha256

import streamlit as st


def directory_key(key):
    return '_file_picker_directory_' + key


def matching_file(path, extensions):
    return Path(path).name.lower().endswith(tuple(extensions)) and Path(path).is_file()


def list_directory(directory, extensions):
    """Only list names and paths; never open a config/CT to build the picker."""
    directories, files = [], []
    for path in Path(directory).iterdir():
        try:
            if path.is_dir():
                directories.append(path.name)
            elif matching_file(path, extensions):
                files.append(path.name)
        except OSError:
            continue
    return sorted(directories, key=str.casefold), sorted(files, key=str.casefold)


def local_roots():
    if os.name == 'nt':
        import ctypes
        bits = ctypes.windll.kernel32.GetLogicalDrives()
        return [f'{chr(65+i)}:\\' for i in range(26) if bits & (1 << i)]
    return ['/']


def initial_directory(selected, fallback):
    path = Path(selected).expanduser() if selected else Path(fallback)
    while not path.is_dir() and path != path.parent:
        path = path.parent
    return path.resolve()


def clean_path(text):
    """A pasted path: quotes and surrounding spaces removed, ~ expanded."""
    return Path(str(text).strip().strip('"').strip("'")).expanduser()


def shortcuts():
    """Common starting points; the project folder is only one of them."""
    project = Path(__file__).resolve().parents[2]
    home = Path.home()
    return [('Project', project), ('Data', project / 'NasalSeg' / 'images'), ('Desktop', home / 'Desktop'),
            ('Downloads', home / 'Downloads'), ('Home', home)]


def _navigate(key, directory):
    st.session_state[directory_key(key)] = str(directory)
    st.rerun()


def _dismiss():
    st.session_state.pop('_file_picker_open', None)


@st.dialog('Choose a local file', width='medium', on_dismiss=_dismiss)
def browse_file(key, extensions, start):
    state_key = directory_key(key)
    st.session_state.setdefault(state_key, str(start))
    directory = Path(st.session_state[state_key]).resolve()
    # Go anywhere: paste a folder or a file path, or jump to a common place.
    go_col, go_button = st.columns([4, 1], vertical_alignment='bottom')
    typed = go_col.text_input('Go to', key=f'goto_{key}', placeholder='Paste any folder or file path')
    if go_button.button('Go', key=f'go_{key}', width='stretch') and typed.strip():
        target = clean_path(typed)
        if matching_file(target, extensions):
            st.session_state['_file_picker_pending_'+key] = str(target.resolve())
            _dismiss()
            st.rerun()
        elif target.is_dir():
            _navigate(key, target.resolve())
        else:
            st.error('That path is not a folder or an accepted file on this computer.')
    places = [(name, path) for name, path in shortcuts() if path.is_dir()]
    for column, (name, path) in zip(st.columns(len(places)), places):
        if column.button(name, key=f'place_{key}_{name}', width='stretch'):
            _navigate(key, path.resolve())
    st.caption('Folder: ' + str(directory))
    roots = local_roots()
    if directory.anchor not in roots:
        roots.append(directory.anchor)
    root_col, switch_col, parent_col = st.columns([2, 1, 1], vertical_alignment='bottom')
    with root_col:
        root = st.selectbox('Drive', roots, index=roots.index(directory.anchor), key='root_'+key+'_'+directory.anchor)
    if switch_col.button('Switch drive', key='drive_'+key, disabled=root == directory.anchor):
        _navigate(key, root)
    if parent_col.button('Up one level', key='up_'+key, disabled=directory == directory.parent):
        _navigate(key, directory.parent)
    try:
        folders, files = list_directory(directory, extensions)
    except OSError:
        st.error('This folder cannot be opened. Switch drive or go up one level.')
        return
    version = sha256(str(directory).encode('utf-8')).hexdigest()[:12]
    # Everything in the folder is shown as a list; nothing is hidden inside a dropdown.
    folder = None
    if folders:
        with st.container(height=min(190, 44 + 30 * len(folders))):
            folder = st.radio('Folder', folders, index=None, key=f'folder_{key}_{version}')
    if st.button('Open folder', key='open_'+key, disabled=folder is None):
        if folder not in folders:
            st.error('The folder changed. Choose again.')
            return
        _navigate(key, directory / folder)
    filename = None
    if files:
        with st.container(height=min(230, 44 + 30 * len(files))):
            filename = st.radio('File', files, index=0 if len(files) == 1 else None, key=f'file_{key}_{version}')
    st.caption('Accepted: ' + ', '.join(extensions) + '. The original file is used in place.')
    if not files:
        st.info('No matching files here. Open another folder or go up one level.')
    use_col, cancel_col = st.columns([2, 1])
    if use_col.button('Use this file', type='primary', width='stretch', key='use_'+key, disabled=filename is None):
        path = directory / filename if isinstance(filename, str) else None
        if filename not in files or path is None or not matching_file(path, extensions):
            st.error('The file moved or cannot be read. Choose again.')
            return
        # Apply on the next full run, before dependent widgets are instantiated.
        st.session_state['_file_picker_pending_'+key] = str(path.resolve())
        _dismiss()
        st.rerun()
    if cancel_col.button('Cancel', width='stretch', key='cancel_'+key):
        _dismiss()
        st.rerun()


def select_local_file(label, *, key, extensions, initial_dir, default=None, on_change=None, clearable=False):
    st.session_state.setdefault(key, str(default) if default else '')
    pending = st.session_state.pop('_file_picker_pending_'+key, None)
    if pending is not None and pending != st.session_state[key]:
        try:
            if not matching_file(pending, extensions):
                raise ValueError('The selected file is no longer available. Choose again.')
            st.session_state[key] = pending
            if on_change:
                on_change()
        except (OSError, ValueError):
            st.error('The selected file is no longer available. Choose again.')
    def typed_path():
        text = st.session_state.get('path_'+key, '')
        if not text.strip():
            return
        target = clean_path(text)
        st.session_state.pop('_file_picker_error_'+key, None)
        if matching_file(target, extensions):
            st.session_state[key] = str(target.resolve())
            st.session_state['path_'+key] = ''
            if on_change:
                on_change()
        elif target.is_dir():                       # a folder: open the browser there
            st.session_state[directory_key(key)] = str(target.resolve())
            st.session_state['_file_picker_open'] = key
            st.session_state['path_'+key] = ''
        else:
            st.session_state['_file_picker_error_'+key] = 'Not found, or not an accepted file type (' + ', '.join(extensions) + ').'

    selected = st.session_state[key]
    st.caption('Selected: '+Path(selected).name if selected else 'No file selected', help=selected or None)
    st.text_input('Path', key='path_'+key, placeholder='Paste any file or folder path, then Enter',
                  label_visibility='collapsed', on_change=typed_path)
    if st.session_state.get('_file_picker_error_'+key):
        st.error(st.session_state['_file_picker_error_'+key])
    if st.button(label, key='browse_'+key):
        st.session_state['_file_picker_open'] = key
    if st.session_state.get('_file_picker_open') == key:
        start = initial_directory(st.session_state.get(directory_key(key)) or selected, initial_dir)
        browse_file(key, tuple(extensions), start)
    if clearable and selected and st.button('Clear', key='clear_'+key):
        st.session_state[key] = ''
        if on_change:
            on_change()
        st.rerun()
    return selected


SKIP_FOLDERS = {'.venv', 'venv', '.git', '__pycache__', '.pytest_cache', 'results', 'records', 'operation_records',
                'node_modules', 'labels', 'label', 'masks', 'claude outputs', 'keys', 'config', 'models', 'docs',
                'sinus_vlm', 'tests', '.streamlit'}
LABEL_WORDS = ('_seg.', '_label.', '_mask.', 'maxillary_mask')


def find_images(root, extensions, max_depth=6, limit=3000):
    """Every image file below ``root`` (any sub-folder), as sorted absolute paths.

    Only names are read. Program folders, result folders and label/mask files are skipped.
    """
    root = Path(root)
    found = []
    for folder, directories, files in os.walk(root):
        depth = len(Path(folder).relative_to(root).parts)
        directories[:] = [] if depth >= max_depth else sorted(
            d for d in directories if d.lower() not in SKIP_FOLDERS and not d.startswith('.'))
        for name in sorted(files, key=str.casefold):
            low = name.lower()
            if low.endswith(tuple(extensions)) and not any(word in low for word in LABEL_WORDS):
                found.append(str((Path(folder) / name).resolve()))
                if len(found) >= limit:
                    return found
    return found
