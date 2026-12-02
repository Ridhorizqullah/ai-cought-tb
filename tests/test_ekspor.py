import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ekspor.ekspor_onnx import ekspor
from pelatihan.latih_audio import buat_model


@pytest.fixture(params=[("cnn", "mel"), ("bilstm", "mfcc")])
def pt_dummy(tmp_path, request):
    nama, jenis = request.param
    torch.manual_seed(0)
    path = tmp_path / "dummy.pt"
    torch.save(dict(state=buat_model(nama, jenis).state_dict(), mu=np.zeros((1, 1)), sd=np.ones((1, 1)),
                    jenis=jenis, nama=nama), path)
    return str(path)


def test_onnx_sama_dengan_pytorch_dan_int8_lebih_kecil(pt_dummy, tmp_path):
    info = ekspor(pt_dummy, str(tmp_path), "dummy", n_ulang=5)
    assert info["selisih_maks_onnx_vs_torch"] < 1e-4
    assert info["ukuran_kb_int8"] < info["ukuran_kb_float"]
    assert info["ms_per_klip_float"] > 0 and info["ms_per_klip_int8"] > 0
