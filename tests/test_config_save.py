import json
import pytest
from sinus_vlm.config import save_api_config,load_api_config


def test_save_local_config_preserves_key_and_has_no_temp_files(tmp_path):
    path=tmp_path/'config'/'api.local.json'
    save_api_config(path,'test-local-key','https://example.invalid/v1','vision-model')
    save_api_config(path,'','https://example.invalid/v1','another-model')
    c=load_api_config(path)
    assert c.api_key=='test-local-key' and c.model=='another-model'
    assert list(path.parent.iterdir())==[path]


def test_invalid_new_key_does_not_write_config(tmp_path):
    path=tmp_path/'api.local.json'
    with pytest.raises(ValueError): save_api_config(path,'','https://example.invalid/v1','model')
    assert not path.exists()
