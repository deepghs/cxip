from pathlib import Path

from v3.train_cxip import load_cfg


def test_v4_base_is_literal():
    src = Path('v3/configs/csip_v4_base.py').read_text()
    assert 'runpy' not in src and '/data/neko/cxip/' not in src
    cfg = load_cfg('v3/configs/csip_v4_base.py', [])
    assert cfg['init_ckpt'] is None and cfg['optim']['ema'] is None
    assert cfg['loss']['time']['mode'] == 'none' and cfg['data']['time_sample'] is None
