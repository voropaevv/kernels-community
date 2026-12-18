import kernels
import pytest


fla = kernels.get_kernel("kernels-community/fla", version=3)


@pytest.mark.kernels_ci
@pytest.mark.parametrize(
    "is_nvidia, triton_ge_3_5, has_gluon, expected",
    [
        pytest.param(True, False, True, False, id="triton-3.4"),
        pytest.param(True, True, True, True, id="triton-3.5"),
        pytest.param(True, True, False, False, id="no-gluon"),
        pytest.param(False, True, True, False, id="non-nvidia"),
    ],
)
def test_gluon_available(monkeypatch, is_nvidia, triton_ge_3_5, has_gluon, expected):
    monkeypatch.setattr(fla.utils, "IS_NVIDIA", is_nvidia)
    monkeypatch.setattr(fla.backends, "TRITON_ABOVE_3_5_0", triton_ge_3_5)
    monkeypatch.setattr(fla.backends, "find_spec_cached", lambda name: object() if has_gluon else None)

    assert fla.backends.GluonBackend.is_available() is expected
