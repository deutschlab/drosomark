"""Clip readers: every format gives the same checked, demeaned (samples, channels) and rate."""
from __future__ import annotations

import importlib.util
import json
import sys

import numpy as np
import pytest
from scipy.io import wavfile

from drosomark import readers
from drosomark.readers import (
    ClipReader,
    Hdf5Reader,
    NpyReader,
    NpzReader,
    WavReader,
    finish_clip,
    load_clip,
    reader_for,
    register_reader,
    registered_extensions,
    reset_readers,
    unregister_reader,
)
from drosomark.readers.wav import to_unit_scale

FS = 10_000


@pytest.fixture(autouse=True)
def _fresh_registry():
    reset_readers()
    yield
    reset_readers()


def _npz(tmp_path, x, fs=FS, name="clip", **keys):
    p = tmp_path / f"{name}.npz"
    data_key = keys.get("data_key", "data")
    rate_key = keys.get("rate_key", "samplerate")
    np.savez(p, **{data_key: np.asarray(x), rate_key: np.asarray(fs)})
    return p


def _signal(n=2000, c=9, seed=0, pedestal=1.87):
    rng = np.random.default_rng(seed)
    return pedestal + 0.01 * rng.standard_normal((n, c))


# ---------------------------------------------------------------- shared checks (via .npz)

def test_a_clip_loads_with_each_channels_pedestal_removed_and_nothing_else_changed(tmp_path):
    """A loaded clip equals the stored samples minus each channel's mean."""
    x = _signal()
    got, fs = load_clip(_npz(tmp_path, x))
    assert fs == FS and isinstance(fs, int)
    assert got.dtype == np.float64 and got.shape == (2000, 9)
    np.testing.assert_array_equal(got, x - x.mean(axis=0))
    assert np.allclose(got.mean(axis=0), 0.0, atol=1e-12)


def test_the_channel_count_is_read_from_the_data(tmp_path):
    for c in (1, 4, 9, 16):
        got, _ = load_clip(_npz(tmp_path, _signal(c=c), name=f"c{c}"))
        assert got.shape[1] == c


def test_a_four_channel_clip_loads_when_four_are_expected(tmp_path):
    got, fs = load_clip(_npz(tmp_path, _signal(c=4)), expected_channels=4)
    assert got.shape == (2000, 4) and fs == FS


def test_a_channel_count_mismatch_is_refused_with_both_counts(tmp_path):
    p = _npz(tmp_path, _signal(c=8))
    with pytest.raises(ValueError, match=r"expected \(samples, 9\).*8 channel\(s\) where this "
                                         r"project records 9"):
        load_clip(p, expected_channels=9)
    assert load_clip(p)[0].shape[1] == 8      # without an expectation the same file loads


def test_a_clip_stored_channels_first_is_named_as_such(tmp_path):
    p = _npz(tmp_path, _signal(c=9).T)
    with pytest.raises(ValueError, match=r"stored as \(channels, samples\)"):
        load_clip(p, expected_channels=9)


@pytest.mark.parametrize("bad", [0, -1, 2.0, True, "9"])
def test_an_expected_count_that_is_not_a_positive_whole_number_is_refused(tmp_path, bad):
    with pytest.raises(ValueError, match="expected_channels"):
        load_clip(_npz(tmp_path, _signal(c=2)), expected_channels=bad)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_a_clip_with_a_non_finite_sample_is_refused(tmp_path, value):
    x = _signal()
    x[5, 3] = value
    with pytest.raises(ValueError, match="non-finite"):
        load_clip(_npz(tmp_path, x))


def test_a_one_dimensional_array_is_one_channel(tmp_path):
    x = np.arange(10.0)
    got, _ = load_clip(_npz(tmp_path, x))
    assert got.shape == (10, 1)
    np.testing.assert_array_equal(got[:, 0], x - 4.5)


@pytest.mark.parametrize("shape", [(10, 3, 2), (0, 4), (5, 0)])
def test_a_clip_with_no_samples_or_too_many_axes_is_refused(tmp_path, shape):
    with pytest.raises(ValueError, match="shape"):
        load_clip(_npz(tmp_path, np.zeros(shape)))


@pytest.mark.parametrize("fs", [10_000.5, 0, -10_000, np.nan, [10_000, 20_000]])
def test_a_rate_that_is_not_one_positive_whole_number_is_refused(tmp_path, fs):
    with pytest.raises(ValueError, match="sample rate"):
        load_clip(_npz(tmp_path, _signal(), fs=fs))


def test_a_whole_rate_stored_as_a_float_is_accepted_as_an_int(tmp_path):
    _, fs = load_clip(_npz(tmp_path, _signal(), fs=44_100.0))
    assert fs == 44_100 and isinstance(fs, int)


def test_non_numeric_or_complex_samples_are_refused():
    with pytest.raises(ValueError, match="not numbers"):
        finish_clip(np.array([["a", "b"]]), FS, "x")
    with pytest.raises(ValueError, match="complex"):
        finish_clip(np.ones((4, 2), dtype=complex), FS, "x")


# ---------------------------------------------------------------- .npz

def test_npz_names_the_missing_key_and_what_the_archive_holds(tmp_path):
    p = tmp_path / "c.npz"
    np.savez(p, audio=np.zeros((4, 2)), samplerate=FS)
    with pytest.raises(ValueError, match=r"no \['data'\].*\['audio', 'samplerate'\]"):
        load_clip(p)


def test_npz_keys_are_configurable(tmp_path):
    x = _signal(c=3)
    p = _npz(tmp_path, x, fs=8000, data_key="audio", rate_key="fs")
    got, fs = NpzReader(data_key="audio", rate_key="fs").read(p)
    assert fs == 8000
    np.testing.assert_array_equal(got, x - x.mean(axis=0))


def test_npz_float32_reads_back_as_the_same_values_in_float64(tmp_path):
    x = _signal(c=2).astype(np.float32)
    got, _ = load_clip(_npz(tmp_path, x))
    x64 = x.astype(np.float64)
    np.testing.assert_array_equal(got, x64 - x64.mean(axis=0))


def test_npz_refuses_a_pickled_object_array(tmp_path):
    p = tmp_path / "c.npz"
    np.savez(p, data=np.array([object()], dtype=object), samplerate=FS)
    with pytest.raises(ValueError, match="Object arrays cannot be loaded when allow_pickle=False"):
        load_clip(p)


# ---------------------------------------------------------------- .npy

def test_npy_takes_its_rate_from_the_json_sidecar(tmp_path):
    x = _signal(c=4)
    p = tmp_path / "clip.npy"
    np.save(p, x)
    (tmp_path / "clip.json").write_text(json.dumps({"samplerate": 12_000}))
    assert NpyReader.sidecar_path(p) == tmp_path / "clip.json"
    got, fs = load_clip(p)
    assert fs == 12_000
    np.testing.assert_array_equal(got, x - x.mean(axis=0))


def test_npy_takes_its_rate_from_the_reader_when_there_is_no_sidecar(tmp_path):
    p = tmp_path / "clip.npy"
    np.save(p, _signal(c=2))
    assert NpyReader(fs=8000).read(p)[1] == 8000


def test_npy_with_no_rate_anywhere_is_refused_and_says_how_to_give_one(tmp_path):
    p = tmp_path / "clip.npy"
    np.save(p, _signal(c=2))
    with pytest.raises(ValueError, match=r"holds no sample rate.*clip\.json.*fs=<Hz>"):
        load_clip(p)


def test_npy_refuses_a_reader_rate_that_disagrees_with_the_sidecar(tmp_path):
    p = tmp_path / "clip.npy"
    np.save(p, _signal(c=2))
    (tmp_path / "clip.json").write_text('{"samplerate": 10000}')
    assert NpyReader(fs=10_000).read(p)[1] == 10_000
    with pytest.raises(ValueError, match="8000 Hz but clip.json says 10000 Hz"):
        NpyReader(fs=8000).read(p)


@pytest.mark.parametrize("text, match", [("{not json", "not valid JSON"),
                                         ('{"fs": 10000}', "'samplerate' key"),
                                         ('[10000]', "'samplerate' key"),
                                         ('{"samplerate": 10000.5}', "whole number")])
def test_npy_refuses_a_bad_sidecar(tmp_path, text, match):
    p = tmp_path / "clip.npy"
    np.save(p, _signal(c=2))
    (tmp_path / "clip.json").write_text(text)
    with pytest.raises(ValueError, match=match):
        load_clip(p)


# ---------------------------------------------------------------- .wav

def test_int16_wav_is_scaled_so_full_scale_is_one(tmp_path):
    """int16 WAV maps -32768 to -1.0, 16384 to 0.5 and 32767 to 32767/32768."""
    raw = np.array([[-32768, 0], [0, 16384], [32767, -16384], [100, 1]], dtype=np.int16)
    p = tmp_path / "c.wav"
    wavfile.write(p, FS, raw)
    expect = np.array([[-1.0, 0.0], [0.0, 0.5], [32767 / 32768, -0.5], [100 / 32768, 1 / 32768]])
    np.testing.assert_array_equal(to_unit_scale(wavfile.read(p)[1]), expect)
    got, fs = load_clip(p)
    assert fs == FS and got.shape == (4, 2)
    np.testing.assert_allclose(got, expect - expect.mean(axis=0), rtol=0, atol=1e-15)


def test_int32_and_uint8_wav_scale_to_their_own_full_scale(tmp_path):
    i32 = np.array([[-2**31], [2**30], [0]], dtype=np.int32)
    np.testing.assert_array_equal(to_unit_scale(i32)[:, 0], [-1.0, 0.5, 0.0])
    u8 = np.array([0, 128, 192, 255], dtype=np.uint8)
    np.testing.assert_array_equal(to_unit_scale(u8), [-1.0, 0.0, 0.5, 127 / 128])
    p = tmp_path / "u8.wav"
    wavfile.write(p, 8000, u8)
    got, fs = load_clip(p)
    assert fs == 8000 and got.shape == (4, 1)
    expect = np.array([-1.0, 0.0, 0.5, 127 / 128])
    np.testing.assert_allclose(got[:, 0], expect - expect.mean(), rtol=0, atol=1e-15)


def test_float_wav_keeps_its_values_and_a_four_channel_wav_has_four_channels(tmp_path):
    x = (0.1 * np.random.default_rng(2).standard_normal((500, 4))).astype(np.float32)
    p = tmp_path / "f.wav"
    wavfile.write(p, FS, x)
    got, fs = WavReader().read(p, expected_channels=4)
    x64 = x.astype(np.float64)
    assert fs == FS
    np.testing.assert_array_equal(got, x64 - x64.mean(axis=0))
    with pytest.raises(ValueError, match="4 channel"):
        load_clip(p, expected_channels=9)


# ---------------------------------------------------------------- .h5 / .hdf5

needs_h5py = pytest.mark.skipif(importlib.util.find_spec("h5py") is None,
                                reason="h5py is an optional dependency")


def _h5(tmp_path, x, name="c.h5", dataset="data", ds_rate=None, file_rate=None, rate_ds=None):
    import h5py

    p = tmp_path / name
    with h5py.File(p, "w") as f:
        d = f.create_dataset(dataset, data=x)
        if ds_rate is not None:
            d.attrs["samplerate"] = ds_rate
        if file_rate is not None:
            f.attrs["samplerate"] = file_rate
        if rate_ds is not None:
            f.create_dataset("samplerate", data=rate_ds)
    return p


@needs_h5py
@pytest.mark.parametrize("where", ["ds_rate", "file_rate", "rate_ds"])
def test_hdf5_finds_the_rate_wherever_it_is_stored(tmp_path, where):
    x = _signal(c=4)
    got, fs = load_clip(_h5(tmp_path, x, **{where: 9_000}))
    assert fs == 9_000
    np.testing.assert_array_equal(got, x - x.mean(axis=0))


@needs_h5py
def test_hdf5_reads_both_suffixes_and_a_configured_dataset(tmp_path):
    x = _signal(c=3)
    p = _h5(tmp_path, x, name="c.hdf5", dataset="audio/mics", file_rate=FS)
    got, fs = Hdf5Reader(dataset="audio/mics").read(p)
    np.testing.assert_array_equal(got, x - x.mean(axis=0))
    assert isinstance(reader_for(p), Hdf5Reader) and isinstance(reader_for("x.H5"), Hdf5Reader)


@needs_h5py
def test_hdf5_names_the_datasets_it_holds_when_the_one_asked_for_is_missing(tmp_path):
    p = _h5(tmp_path, _signal(c=2), dataset="audio", file_rate=FS)
    with pytest.raises(ValueError, match=r"no dataset 'data' \(it holds \['audio'\]\)"):
        load_clip(p)


@needs_h5py
def test_hdf5_with_no_rate_is_refused_unless_the_reader_gives_one(tmp_path):
    p = _h5(tmp_path, _signal(c=2))
    with pytest.raises(ValueError, match="no sample rate"):
        load_clip(p)
    assert Hdf5Reader(fs=7_000).read(p)[1] == 7_000


@needs_h5py
def test_hdf5_refuses_a_rate_that_disagrees_with_itself(tmp_path):
    p = _h5(tmp_path, _signal(c=2), ds_rate=10_000, file_rate=20_000)
    with pytest.raises(ValueError, match="disagrees"):
        load_clip(p)
    assert load_clip(_h5(tmp_path, _signal(c=2), name="ok.h5", ds_rate=FS, file_rate=FS))[1] == FS


def test_hdf5_without_h5py_says_how_to_install_it(tmp_path, monkeypatch):
    p = tmp_path / "c.h5"
    p.write_bytes(b"not opened: the import fails first")
    monkeypatch.setitem(sys.modules, "h5py", None)
    with pytest.raises(ImportError,
                       match=r'python -m pip install "\.\[app,hdf5\]" in the drosomark folder'):
        load_clip(p)


# ---------------------------------------------------------------- the registry

def test_the_built_in_readers_cover_their_suffixes_case_insensitively():
    assert registered_extensions() == (".h5", ".hdf5", ".npy", ".npz", ".wav")
    assert isinstance(reader_for("a/b/CLIP.NPZ"), NpzReader)
    assert isinstance(reader_for("x.wav"), WavReader)
    assert isinstance(reader_for("x.npy"), NpyReader)


@pytest.mark.parametrize("name", ["clip.flac", "clip"])
def test_an_unknown_suffix_is_refused_with_the_known_ones(name):
    with pytest.raises(ValueError, match=r"no reader for .*known: \['.h5'"):
        reader_for(name)


def test_a_custom_function_reader_is_used_and_gets_the_shared_checks(tmp_path):
    calls = []

    def read_dat(path):
        calls.append(path)
        return np.full((6, 2), 3.0) + np.arange(6)[:, None], 5000

    register_reader("dat", read_dat)
    p = tmp_path / "c.DAT"
    p.write_bytes(b"")
    got, fs = load_clip(p, expected_channels=2)
    assert calls == [p] and fs == 5000
    np.testing.assert_array_equal(got[:, 0], np.arange(6) - 2.5)
    with pytest.raises(ValueError, match="2 channel"):
        load_clip(p, expected_channels=3)

    register_reader(".dat", lambda path: (np.array([[np.nan]]), 5000), replace=True)
    with pytest.raises(ValueError, match="non-finite"):
        load_clip(p)
    register_reader(".dat", lambda path: np.zeros(3), replace=True)
    with pytest.raises(TypeError, match=r"must return \(data, fs\)"):
        load_clip(p)


def test_a_custom_reader_class_is_used(tmp_path):
    class Const(ClipReader):
        extensions = (".const",)

        def read_raw(self, path):
            return np.ones((5, 3)), 100

    register_reader(".const", Const())
    got, fs = load_clip(tmp_path / "a.const")
    assert got.shape == (5, 3) and fs == 100 and not got.any()


def test_a_taken_suffix_is_refused_unless_replace_is_asked_for():
    with pytest.raises(ValueError, match=r"\.npz already has a reader \(NpzReader\)"):
        register_reader(".npz", lambda p: (np.zeros(2), 1))
    custom = NpzReader(data_key="audio")
    register_reader("NPZ", custom, replace=True)
    assert reader_for("x.npz") is custom
    reset_readers()
    assert reader_for("x.npz") is not custom


def test_unregistering_removes_a_reader_and_a_bad_extension_is_refused():
    unregister_reader(".wav")
    with pytest.raises(ValueError, match="no reader"):
        reader_for("x.wav")
    with pytest.raises(KeyError):
        unregister_reader(".wav")
    for bad in ("", ".", 3):
        with pytest.raises(ValueError, match="extension"):
            register_reader(bad, lambda p: (np.zeros(2), 1))
    with pytest.raises(TypeError, match="a reader must be"):
        register_reader(".x", 42)


def test_the_package_exports_what_the_docstring_promises():
    assert set(readers.__all__) <= set(dir(readers))


def test_a_channels_first_array_is_refused_with_no_count_set(tmp_path):
    p = _npz(tmp_path, _signal(n=200, c=9).T)              # (9, 200) on disk
    with pytest.raises(ValueError, match=r"more channels \(200\) than samples \(9\).*Transpose"):
        load_clip(p)
    assert load_clip(_npz(tmp_path, _signal(n=200, c=9), name="ok"))[0].shape == (200, 9)


def test_a_short_wide_clip_loads_when_the_count_says_so(tmp_path):
    p = _npz(tmp_path, _signal(n=4, c=9))
    assert load_clip(p, expected_channels=9)[0].shape == (4, 9)


@pytest.mark.parametrize("rate", [True, np.True_, np.array(True)])
def test_a_boolean_sample_rate_is_refused(tmp_path, rate):
    with pytest.raises(ValueError, match="sample rate must be one number"):
        finish_clip(_signal(c=2), rate, "x")
