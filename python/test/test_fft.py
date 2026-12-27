# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
#
# Copyright(C) 2020-2025 Max-Planck-Society


import ducc0
import ducc0.fft as fft
from ducc0.misc import l2error as l2error
# import pyfftw
import numpy as np
import pytest
from numpy.testing import assert_, assert_allclose
import platform

pmp = pytest.mark.parametrize


def test_c2c_unaligned_singleton_strides():
    source = np.lib.stride_tricks.as_strided(
        np.array([2.+3.j]), shape=(1,), strides=(1,))
    out = np.lib.stride_tricks.as_strided(
        np.zeros(1, dtype=np.complex128), shape=(1,), strides=(1,))

    result = fft.c2c(source, out=out)
    assert result is out
    np.testing.assert_array_equal(out, np.array([2.+3.j]))


@pmp("dtype,columns,order", [(np.complex128, 256, "C"), (np.complex64, 512, "F")])
@pmp("inplace", [False, True])
def test_c2c_dense_fourstep(dtype, columns, order, inplace):
    rng = np.random.default_rng(4096)
    shape, axis = ((4096, columns), 0) if order == "C" else ((columns, 4096), 1)
    axes = (1 - axis, axis)
    source = np.empty(shape, dtype=dtype, order=order)
    source.real = rng.standard_normal(shape)
    source.imag = rng.standard_normal(shape)
    reference = source.astype(np.complex128)
    if inplace:
        out = source
        expected = np.fft.ifftn(reference, axes=axes)
    else:
        source.flags.writeable = False
        out = np.empty_like(source)
        expected = np.fft.fftn(reference, axes=axes, norm="ortho")

    assert fft.c2c(source, axes=axes, out=out, forward=not inplace,
                   inorm=2 if inplace else 1, nthreads=4) is out
    _assert_close(out, expected, 10 * tol[out.real.dtype.type])
    if not inplace:
        np.testing.assert_array_equal(source, reference)


def test_r2c_rejects_zero_length_transform_axis():
    with pytest.raises(RuntimeError, match="no zero-sized FFTs"):
        fft.r2c(np.empty((0,), dtype=np.float64))
    with pytest.raises(RuntimeError, match="no zero-sized FFTs"):
        fft.c2c(np.empty((4, 0, 8), dtype=np.complex128), axes=(1, 2))
    with pytest.raises(RuntimeError, match="no zero-sized FFTs"):
        fft.r2c(np.empty((4, 0, 8)), axes=(1, 2))
    with pytest.raises(RuntimeError, match="no zero-sized FFTs"):
        fft.c2r(np.empty((4, 0, 5), dtype=np.complex128),
                axes=(1, 2), lastsize=8)


@pmp("func, inp", [
    (fft.c2c, np.array(2.)),
    (fft.r2c, np.array(2.)),
    (fft.c2r, np.array(2.+0.j)),
])
def test_fft_rejects_scalar_arrays(func, inp):
    with pytest.raises(RuntimeError, match="arrays must be at least 1D"):
		      func(inp)


def test_fft_empty_batches():
    real = np.empty((0, 4, 8), dtype=np.float64)
    spectrum = fft.r2c(real, axes=(1, 2))
    assert spectrum.shape == (0, 4, 5)
    assert fft.c2r(spectrum, axes=(1, 2), lastsize=8,
                   forward=False).shape == real.shape

    for shape, axes in [((0, 8), (1,)), ((8, 0), (0,))]:
        data = np.empty(shape, dtype=np.complex128)
        assert fft.c2c(data, axes=axes).shape == shape

    for transform in (fft.dct, fft.dst):
        assert transform(real, type=2, axes=(1, 2)).shape == real.shape


shapes1D = ((10,), (127,))
shapes2D = ((128, 128), (128, 129),
            (1, 129), (2, 127), (3, 127), (6, 127),
            (129, 1), (127, 2), (127, 3), (127, 6))
shapes3D = ((32, 17, 39),(32, 1, 39),(2, 3, 17),(2,8,17),(5,7,5))
shapes = shapes1D+shapes2D+shapes3D
len1D = list(range(1, 256)) + list(range(1700, 2048)) + [137*137]


def _assert_close(a, b, epsilon):
    assert_allclose(l2error(a, b), 0, atol=epsilon)


def fftn(a, axes=None, inorm=0, out=None, nthreads=1):
    return fft.c2c(a, axes=axes, forward=True, inorm=inorm,
                   out=out, nthreads=nthreads)


def ifftn(a, axes=None, inorm=0, out=None, nthreads=1):
    return fft.c2c(a, axes=axes, forward=False, inorm=inorm,
                   out=out, nthreads=nthreads)


def rfftn(a, axes=None, inorm=0, nthreads=1):
    return fft.r2c(a, axes=axes, forward=True, inorm=inorm,
                   nthreads=nthreads)


def irfftn(a, axes=None, lastsize=0, inorm=0, nthreads=1):
    return fft.c2r(a, axes=axes, lastsize=lastsize, forward=False,
                   inorm=inorm, nthreads=nthreads)


def hc2c_fftpack(inp, otype):
    n = inp.shape[0]
    n2 = (n-1)//2
    out = np.zeros_like(inp, dtype=otype)
    out[0] = inp[0]
    if n % 2 == 0:
        out[n//2] = inp[-1]
    out[1:n2+1] = inp[1:1+2*n2:2] + 1j*inp[2:2+2*n2:2]
    out[-1:-n2-1:-1] = inp[1:1+2*n2:2] - 1j*inp[2:2+2*n2:2]
    return out


def hc2c_fftw(inp, otype):
    n = inp.shape[0]
    n2 = (n-1)//2
    out = np.zeros_like(inp, dtype=otype)
    out[0] = inp[0]
    if n % 2 == 0:
        out[n//2] = inp[n//2]
    out[1:n2+1] = inp[1:n2+1] + 1j*inp[-1:-n2-1:-1]
    out[-1:-n2-1:-1] = inp[1:n2+1] - 1j*inp[-1:-n2-1:-1]
    return out


tol = {np.float32: 6e-7, np.float64: 2e-15, np.longdouble: 1e-18}
ctype = {np.float32: np.complex64,
         np.float64: np.complex128,
         np.longdouble: np.clongdouble}


on_windows = ("microsoft" in platform.uname()[3].lower() or
              platform.system() == "Windows")
on_arm = ("arm" in platform.machine().lower())
on_ppc64le = ("ppc64le" in platform.machine().lower())
true_long_double = (np.longdouble != np.float64 and not (on_windows or on_arm or on_ppc64le))
dtypes = [np.float32, np.float64]
if true_long_double and ducc0.__wrapper__ != "nanobind":
    dtypes += [np.longdouble]


@pmp("len", len1D)
@pmp("inorm", [0, 1, 2])
@pmp("dtype", dtypes)
def test1D(len, inorm, dtype):
    rng = np.random.default_rng(42)
    a = rng.random(len)-0.5 + 1j*rng.random(len)-0.5j
    a = a.astype(ctype[dtype])
    eps = tol[dtype]
    _assert_close(a, ifftn(fftn(a, inorm=inorm), inorm=2-inorm), eps)
    _assert_close(a.real, ifftn(fftn(a.real, inorm=inorm), inorm=2-inorm), eps)
    _assert_close(a.real, fftn(ifftn(a.real, inorm=inorm), inorm=2-inorm), eps)
    _assert_close(a.real, irfftn(rfftn(a.real, inorm=inorm),
                                 inorm=2-inorm, lastsize=len), eps)
    _assert_close(fftn(a.real.astype(ctype[dtype])), fftn(a.real), eps)
    tmp = a.copy()
    assert_(ifftn(fftn(tmp, out=tmp, inorm=inorm), out=tmp, inorm=2-inorm)
            is tmp)
    _assert_close(tmp, a, eps)
    tmp = fftn(a.real, inorm=inorm)
    ref = tmp.real-tmp.imag
    _assert_close(fft.separable_fht(a.real,inorm=inorm), ref, eps)
    ref = tmp.real+tmp.imag
    _assert_close(fft.separable_hartley(a.real,inorm=inorm), ref, eps)


@pmp("shp", shapes)
@pmp("nthreads", (0, 1, 2))
@pmp("inorm", [0, 1, 2])
def test_fftn(shp, nthreads, inorm):
    rng = np.random.default_rng(42)
    a = rng.random(shp)-0.5 + 1j*rng.random(shp)-0.5j
    _assert_close(a, ifftn(fftn(a, nthreads=nthreads, inorm=inorm),
                           nthreads=nthreads, inorm=2-inorm), 1e-15)
    a = a.astype(np.complex64)
    _assert_close(a, ifftn(fftn(a, nthreads=nthreads, inorm=inorm),
                           nthreads=nthreads, inorm=2-inorm), 5e-7)


@pmp("shp", shapes2D)
@pmp("axes", ((0,), (1,), (0, 1), (1, 0)))
@pmp("inorm", [0, 1, 2])
def test_fftn2D(shp, axes, inorm):
    rng = np.random.default_rng(42)
    a = rng.random(shp)-0.5 + 1j*rng.random(shp)-0.5j
    _assert_close(a, ifftn(fftn(a, axes=axes, inorm=inorm),
                           axes=axes, inorm=2-inorm), 1e-15)
    a = a.astype(np.complex64)
    _assert_close(a, ifftn(fftn(a, axes=axes, inorm=inorm),
                           axes=axes, inorm=2-inorm), 5e-7)


@pmp("shp", shapes)
def test_rfftn(shp):
    rng = np.random.default_rng(42)
    a = rng.random(shp)-0.5
    tmp1 = rfftn(a)
    tmp2 = fftn(a)
    part = tuple(slice(0, tmp1.shape[i]) for i in range(tmp1.ndim))
    _assert_close(tmp1, tmp2[part], 1e-15)
    a = a.astype(np.float32)
    tmp1 = rfftn(a)
    tmp2 = fftn(a)
    part = tuple(slice(0, tmp1.shape[i]) for i in range(tmp1.ndim))
    _assert_close(tmp1, tmp2[part], 5e-7)


@pmp("shp", shapes2D)
@pmp("axes", ((0,), (1,), (0, 1), (1, 0)))
def test_rfftn2D(shp, axes):
    rng = np.random.default_rng(42)
    a = rng.random(shp)-0.5
    tmp1 = rfftn(a, axes=axes)
    tmp2 = fftn(a, axes=axes)
    part = tuple(slice(0, tmp1.shape[i]) for i in range(tmp1.ndim))
    _assert_close(tmp1, tmp2[part], 1e-15)
    a = a.astype(np.float32)
    tmp1 = rfftn(a, axes=axes)
    tmp2 = fftn(a, axes=axes)
    part = tuple(slice(0, tmp1.shape[i]) for i in range(tmp1.ndim))
    _assert_close(tmp1, tmp2[part], 5e-7)


@pmp("shp", shapes)
def test_identity(shp):
    rng = np.random.default_rng(42)
    a = rng.random(shp)-0.5 + 1j*rng.random(shp)-0.5j
    _assert_close(ifftn(fftn(a), inorm=2), a, 1.5e-15)
    _assert_close(ifftn(fftn(a.real), inorm=2), a.real, 1.5e-15)
    _assert_close(fftn(ifftn(a.real), inorm=2), a.real, 1.5e-15)
    tmp = a.copy()
    assert_(ifftn(fftn(tmp, out=tmp), inorm=2, out=tmp) is tmp)
    _assert_close(tmp, a, 1.5e-15)
    a = a.astype(np.complex64)
    _assert_close(ifftn(fftn(a), inorm=2), a, 6e-7)


@pmp("shp", shapes)
def test_identity_r(shp):
    rng = np.random.default_rng(42)
    a = rng.random(shp)-0.5
    b = a.astype(np.float32)
    for ax in range(a.ndim):
        n = a.shape[ax]
        _assert_close(irfftn(rfftn(a, (ax,)), (ax,), lastsize=n, inorm=2),
                      a, 1e-15)
        _assert_close(irfftn(rfftn(b, (ax,)), (ax,), lastsize=n, inorm=2),
                      b, 5e-7)


@pmp("shp", shapes)
def test_identity_r2(shp):
    rng = np.random.default_rng(42)
    a = rng.random(shp)-0.5 + 1j*rng.random(shp)-0.5j
    a = rfftn(irfftn(a))
    _assert_close(rfftn(irfftn(a), inorm=2), a, 1e-15)


@pmp("shp", shapes2D+shapes3D)
@pmp("nthreads", [1,2,11])
def test_genuine_hartley(shp, nthreads):
    rng = np.random.default_rng(42)
    a = rng.random(shp)-0.5
    ref = fftn(a.astype(np.complex128))
    v1 = fft.genuine_fht(a, nthreads=nthreads)
    _assert_close(v1, ref.real-ref.imag, 1e-15)
    v1 = fft.genuine_hartley(a, nthreads=nthreads)
    _assert_close(v1, ref.real+ref.imag, 1e-15)


@pmp("shp", shapes)
def test_hartley_identity(shp):
    rng = np.random.default_rng(42)
    a = rng.random(shp)-0.5
    v1 = fft.separable_fht(fft.separable_fht(a))/a.size
    _assert_close(a, v1, 1e-15)
    v1 = fft.separable_hartley(fft.separable_hartley(a))/a.size
    _assert_close(a, v1, 1e-15)


@pmp("shp", shapes)
@pmp("nthreads", [1,2,11])
def test_genuine_hartley_identity(shp, nthreads):
    rng = np.random.default_rng(42)
    a = rng.random(shp)-0.5
    v1 = fft.genuine_fht(fft.genuine_fht(a), nthreads=nthreads)/a.size
    _assert_close(a, v1, 1e-15)
    v1 = fft.genuine_hartley(fft.genuine_hartley(a), nthreads=nthreads)/a.size
    _assert_close(a, v1, 1e-15)
    v1 = a.copy()
    assert_(fft.genuine_fht(
        fft.genuine_fht(v1, out=v1), inorm=2, out=v1, nthreads=nthreads) is v1)
    _assert_close(a, v1, 1e-15)
    v1 = a.copy()
    assert_(fft.genuine_hartley(
        fft.genuine_hartley(v1, out=v1), inorm=2, out=v1, nthreads=nthreads) is v1)
    _assert_close(a, v1, 1e-15)


@pmp("shp", shapes2D+shapes3D)
@pmp("axes", ((0,), (1,), (0, 1), (1, 0)))
def test_genuine_hartley_2D(shp, axes):
    rng = np.random.default_rng(42)
    a = rng.random(shp)-0.5
    _assert_close(fft.genuine_fht(fft.genuine_fht(
        a, axes=axes), axes=axes, inorm=2), a, 1e-15)
    _assert_close(fft.genuine_hartley(fft.genuine_hartley(
        a, axes=axes), axes=axes, inorm=2), a, 1e-15)


def test_hartley_multiD():
    rng = np.random.default_rng(42)
    for i in range(1000):
        ndim = rng.integers(1, 6)
        axlen = int(10)
        shape = rng.integers(1, axlen+1, ndim)
        axes = np.arange(ndim)
        rng.shuffle(axes)
        nax = rng.integers(1, ndim+1)
        axes = axes[:nax]
        a = rng.random(shape)-0.5
        nthreads=rng.integers(1, 8)
        c = fft.c2c(a.astype(np.complex128),axes=axes, nthreads=nthreads)
        b = fft.genuine_fht(a,axes=axes, nthreads=nthreads)
        _assert_close(b, c.real-c.imag, 1e-10)
        b = fft.genuine_hartley(a,axes=axes, nthreads=nthreads)
        _assert_close(b, c.real+c.imag, 1e-10)


@pmp("len", len1D)
@pmp("inorm", [0, 1])  # inorm==2 not needed, tested via inverse
@pmp("type", [1, 2, 3, 4])
@pmp("dtype", dtypes)
def testdcst1D(len, inorm, type, dtype):
    rng = np.random.default_rng(42)
    a = (rng.random(len)-0.5).astype(dtype)
    eps = tol[dtype]
    itp = (0, 1, 3, 2, 4)
    itype = itp[type]
    if type != 1 or len > 1:  # there are no length-1 type 1 DCTs
        _assert_close(a, fft.dct(fft.dct(a, inorm=inorm, type=type),
                      inorm=2-inorm, type=itype), eps)
    _assert_close(a, fft.dst(fft.dst(a, inorm=inorm, type=type), inorm=2-inorm,
                  type=itype), eps)


@pmp("len", (3, 4, 5, 6, 7, 8, 9, 10))
@pmp("dtype", dtypes)
def test_r2r_extra(len, dtype):
    rng = np.random.default_rng(42)
    a = (rng.random(len)-0.5).astype(dtype)
    eps = tol[dtype]
    ref = fft.c2c(a, forward=False)
    test = fft.r2r_fftpack(a, (0,), real2hermitian=True, forward=False)
    testc = hc2c_fftpack(test, ctype[dtype])
    _assert_close(ref, testc, eps)
    ref = fft.c2c(ref, forward=True)
    test = fft.r2r_fftpack(test, (0,), real2hermitian=False, forward=True)
    _assert_close(ref, test, eps)

    ref = fft.c2c(a, forward=True)
    test = fft.r2r_fftw(a, (0,), forward=True)
    testc = hc2c_fftw(test, ctype[dtype])
    _assert_close(ref, testc, eps)
    ref = fft.c2c(ref, forward=False)
    test = fft.r2r_fftw(test, (0,), forward=False)
    _assert_close(ref, test, eps)


def refconv(a, newlen, axis, k):
    try:
        import scipy.ndimage
        import scipy.signal
        import scipy.fft
    except:
        pytest.skip()
    k = scipy.fft.fftshift(k)
    tmp=scipy.ndimage.convolve1d(a,k,axis,mode='wrap')
    tmp=scipy.signal.resample(tmp,newlen,axis=axis)
    return tmp


@pmp("L1", tuple(range(3,30)))
@pmp("L2", tuple(range(3,30)))
@pmp("dtype", (np.float32, np.float64, np.complex64, np.complex128))
def test_conv(L1,L2,dtype):
    if issubclass(dtype, np.complexfloating):
        a = (np.random.random(L1) + 1j*np.random.random(L1)).astype(dtype)
        k = (np.random.random(L1) + 1j*np.random.random(L1)).astype(dtype)
    else:
        a = np.random.random(L1).astype(dtype)
        k = np.random.random(L1).astype(dtype)
    b = np.zeros(L2).astype(dtype)
    x = fft.convolve_axis(a,b,0,k)
    x2 = refconv(a,L2,0,k)
    eps = tol[x2.real.dtype.type]
    _assert_close(x, x2, eps)


@pmp("L1", tuple(range(3,10)))
@pmp("L2", tuple(range(3,10)))
@pmp("dtype", (np.float32, np.float64, np.complex64, np.complex128))
def test_conv2(L1,L2,dtype):
    shp = (5,L1,20)
    shp2 = (5,L2,20)
    if issubclass(dtype, np.complexfloating):
        a = (np.random.random(shp) + 1j*np.random.random(shp)).astype(dtype)
        k = (np.random.random(L1) + 1j*np.random.random(L1)).astype(dtype)
    else:
        a = np.random.random(shp).astype(dtype)
        k = np.random.random(L1).astype(dtype)
    b = np.zeros(shp2).astype(dtype)
    x = fft.convolve_axis(a,b,1,k)
    x2 = refconv(a,L2,1,k)
    eps = tol[x2.real.dtype.type]
    _assert_close(x, x2, eps)

def test_convolve_axis_zero_sized_output():
    a = np.ones((10, 5), dtype=np.float64)
    out = np.empty((10, 0), dtype=np.float64)
    k = np.ones((5,), dtype=np.float64)
    res = fft.convolve_axis(a, out, 1, k)
    assert res.shape == (10, 0)

    ac = np.ones((10, 5), dtype=np.complex128)
    outc = np.empty((10, 0), dtype=np.complex128)
    kc = np.ones((5,), dtype=np.complex128)
    resc = fft.convolve_axis(ac, outc, 1, kc)
    assert resc.shape == (10, 0)


@pmp("dtype", (np.float32, np.float64, np.complex64, np.complex128))
@pmp("lengths", ((32, 35), (35, 32), (31, 36), (36, 31)))
def test_convolve_axis_strided_resize(dtype, lengths):
    n_in, n_out = lengths
    frequency = min(lengths) // 2
    scales = np.arange(1, 20, dtype=dtype)
    if np.issubdtype(dtype, np.complexfloating):
        scales *= 1 + 2j
    signal = np.cos(2 * np.pi * (frequency * np.arange(n_in) % n_in) / n_in)
    a = np.ascontiguousarray(scales[:, None] * signal, dtype=dtype).T[:, ::-1]
    kernel = np.zeros(n_in, dtype=dtype)
    kernel[0] = 1
    storage = np.full((n_out, 2 * scales.size), np.nan, dtype=dtype)
    out = storage[::-1, ::2]

    assert fft.convolve_axis(a, out, 0, kernel, nthreads=2) is out
    expected = np.cos(2 * np.pi * (frequency * np.arange(n_out) % n_out) / n_out)
    _assert_close(out, expected[:, None] * scales[::-1], tol[out.real.dtype.type])
    assert np.isnan(storage[:, 1::2]).all()


@pmp("dtype", (np.float64, np.complex128))
def test_convolve_axis_inplace_kernel_alias(dtype):
    rng = np.random.default_rng(43)
    a = rng.standard_normal((19, 31)).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        a += 1j * rng.standard_normal(a.shape)
    original = a.copy()
    expected = sum(weight * np.roll(original, i, axis=1)
                   for i, weight in enumerate(original[0]))

    assert fft.convolve_axis(a, a, 1, a[0], nthreads=2) is a
    _assert_close(a, expected, tol[a.real.dtype.type])


@pmp("dtype", (np.float32, np.float64))
@pmp("shape", ((255,), (3, 7, 256), (5, 512)))
def test_filter_axis(dtype, shape):
    rng = np.random.default_rng(42)
    n = shape[-1]
    a = rng.standard_normal(shape).astype(dtype)
    response = (rng.standard_normal(n // 2 + 1)
                + 1j * rng.standard_normal(n // 2 + 1)).astype(ctype[dtype])
    expected = np.fft.irfft(np.fft.rfft(a.astype(np.float64)) * response, n=n)

    actual = fft.filter_axis(a, response)
    assert actual.dtype == dtype
    assert actual.shape == shape
    _assert_close(actual, expected, tol[dtype])

    out = np.empty_like(a)
    assert fft.filter_axis(a, response, out=out, nthreads=2) is out
    _assert_close(out, expected, tol[dtype])

    assert fft.filter_axis(a, response, out=a) is a
    _assert_close(a, expected, tol[dtype])


def test_filter_axis_empty_batch():
    a = np.empty((3, 0, 8), dtype=np.float32)
    response = np.ones(5, dtype=np.complex64)
    out = np.empty_like(a)
    assert fft.filter_axis(a, response, out=out) is out
    assert fft.filter_axis(a, response).shape == a.shape


def test_filter_axis_invalid_arguments():
    a = np.zeros(16)
    response = np.ones(9, dtype=np.complex128)
    with pytest.raises(RuntimeError):
        fft.filter_axis(a, response[:-1])
    with pytest.raises(RuntimeError):
        fft.filter_axis(a, response[None, :])
    with pytest.raises(RuntimeError):
        fft.filter_axis(a[::-1], response)
    with pytest.raises(RuntimeError):
        fft.filter_axis(a, response, out=np.empty((1, 16)))
    with pytest.raises(RuntimeError):
        fft.filter_axis(a[:-1], response[:-1], out=a[1:])


def test_multi_iter_bug():
    a=np.zeros((128000,),dtype=np.complex128)
    # this used to raise an exception
    fft.c2c(a[::2],axes=(0,),nthreads=8)


@pmp("dtype", dtypes)
@pmp("n,rows", [(256, 9), (400, 9), (512, 1), (512, 2), (512, 9), (1024, 9), (2048, 9)])
@pmp("inorm", [0, 1, 2])
def test_real_contiguous_rows(dtype, n, rows, inorm):
    rng = np.random.default_rng(69)
    x = rng.standard_normal((rows, n)).astype(dtype)
    for forward in (True, False):
        # Padded rows in reverse order, with the real and complex views
        # sharing storage as they do in an in-place transform.
        buf = np.full((rows, n//2+3), 37+19j, dtype=ctype[dtype])[::-1]
        spec = buf[:, :n//2+1]
        real = buf.view(dtype)[:, :n]
        real[:] = x
        ref = np.fft.rfft(x.astype(np.float64), axis=1,
                          norm=("backward", "ortho", "forward")[inorm])
        if not forward:
            ref = ref.conj()
        fft.r2c(real, axes=(1,), out=spec, forward=forward, inorm=inorm)
        _assert_close(spec, ref, max(8*tol[dtype], 1e-14))
        fft.c2r(spec, axes=(1,), out=real, forward=not forward,
                inorm=2-inorm, lastsize=n)
        _assert_close(real, x, 8*tol[dtype])
        np.testing.assert_array_equal(buf[:, n//2+1:], 37+19j)


@pmp("dtype", [np.float32, np.float64])
@pmp("n", [512, 1024, 2048])
@pmp("inorm", [0, 1, 2])
def test_real_contiguous_1d(dtype, n, inorm):
    rng = np.random.default_rng(70)
    real = rng.standard_normal(n).astype(dtype)
    # Explicit output with guard slots and a complex-element alignment offset.
    guard = 37+19j
    buf = np.full(n//2+3, guard, dtype=ctype[dtype])
    spectrum = buf[1:-1]
    ref = np.fft.rfft(real.astype(np.float64),
                      norm=("backward", "ortho", "forward")[inorm])
    for forward in (True, False):
        fft.r2c(real, out=spectrum, forward=forward, inorm=inorm)
        _assert_close(spectrum, ref if forward else ref.conj(),
                      max(8*tol[dtype], 1e-14))
        np.testing.assert_array_equal(spectrum[[0, -1]].imag, 0)
        np.testing.assert_array_equal(buf[[0, -1]], guard)


@pmp("dtype", [np.float32, np.float64])
@pmp("n", [512, 1024, 2048])
@pmp("inplace", [False, True])
def test_c2r_contiguous_1d(dtype, n, inplace):
    rng = np.random.default_rng(80)
    nbin = n//2+1
    values = (rng.standard_normal(nbin) + 1j*rng.standard_normal(nbin)).astype(ctype[dtype])
    guard = 37+19j
    buf = np.full(nbin+2, guard, dtype=ctype[dtype])
    spectrum = buf[1:-1]
    real = spectrum.view(dtype)[:n] if inplace else np.empty(n, dtype=dtype)
    for inorm, norm in enumerate(("forward", "ortho", "backward")):
        for forward in (True, False):
            spectrum[:] = values
            spectrum[[0, -1]] = values[[0, -1]].real
            spectrum.imag[0] = np.nan
            spectrum.imag[-1] = np.inf
            reference = values.astype(np.complex128)
            if forward:
                reference = reference.conj()
            expected = np.fft.irfft(reference, n=n, norm=norm)
            fft.c2r(spectrum, out=real, forward=forward, inorm=inorm, lastsize=n)
            _assert_close(real, expected, max(8*tol[dtype], 1e-14))
            np.testing.assert_array_equal(buf[[0, -1]], guard)


@pmp("shp", shapes2D+shapes3D)
def test_inplace_r2c_c2r(shp):
    shpc = list(shp)
    shpc[-1] = shp[-1]//2 + 1
    buf = np.empty(shpc, dtype=np.complex128)
    slc_r = tuple(slice(0,lim) for lim in shp)
    bufr = buf.view(np.float64)[slc_r]
    bufr[()] = np.random.random(shp)
    ref = bufr.copy()
    fft.r2c(bufr, out=buf)
    fft.c2r(buf, out=bufr,inorm=2, lastsize=shp[-1], forward=False)
    _assert_close(ref, bufr, 1e-12)


@pmp("dtype,ctype", [(np.float32, np.complex64), (np.float64, np.complex128)])
@pmp("length", [1, 2, 17, 200, 240, 441, 500, 1000])
@pmp("inplace", [False, True])
def test_real_fft_batched_repacking(dtype, ctype, length, inplace):
    rng = np.random.default_rng(6120)
    rows, bins = 19, length // 2 + 1
    guard = ctype(13 + 7j)
    storage = np.full((rows + 2, bins + 2), guard, dtype=ctype)
    spectrum = storage[1:-1, 1:-1]
    if inplace:
        real = spectrum.view(dtype)[:, :length]
    else:
        real = np.empty((rows, length + 2), dtype=dtype)[:, 1:-1]
    sample = rng.normal(size=real.shape).astype(dtype)
    rtol, atol = (3e-6, 2e-5) if dtype == np.float32 else (2e-13, 1e-12)
    norms = ("backward", "ortho", "forward")

    for inorm, norm in enumerate(norms):
        for forward in (True, False):
            real[...] = sample
            expected = np.fft.rfft(sample, axis=-1, norm=norm)
            if not forward:
                expected = expected.conj()
            fft.r2c(real, axes=(-1,), forward=forward, inorm=inorm, out=spectrum)
            assert_allclose(spectrum, expected, rtol=rtol, atol=atol)
            assert np.all(storage[[0, -1], :] == guard)
            assert np.all(storage[:, [0, -1]] == guard)

            # Inverse transforms must discard imaginary DC and even-length Nyquist.
            spectrum[:, 0].imag = 3
            if length % 2 == 0:
                spectrum[:, -1].imag = 5
            expected = np.fft.irfft(
                spectrum.conj() if forward else spectrum,
                n=length, axis=-1, norm=norms[2-inorm],
            )
            fft.c2r(spectrum, axes=(-1,), lastsize=length, forward=forward,
                    inorm=inorm, out=real)
            inverse_atol = max(atol, 8 * np.finfo(dtype).eps * np.max(np.abs(expected)))
            assert_allclose(real, expected, rtol=rtol, atol=inverse_atol)
            assert np.all(storage[[0, -1], :] == guard)
            assert np.all(storage[:, [0, -1]] == guard)


@pmp("dtype,length", [(np.float32, 2), (np.float64, 31),
                      (np.float32, 1025), (np.float64, 2048)])
@pmp("reversed_input", [False, True])
def test_c2r_strided_spectrum(dtype, length, reversed_input):
    rng = np.random.default_rng(190)
    bins, columns = length // 2 + 1, 129
    src = np.full((2 * bins + 2, columns + 2), 17 + 5j, dtype=ctype[dtype])
    spectrum = src[1:-1:2, 1:-1]
    if reversed_input:
        spectrum = spectrum[::-1, ::-1]
    spectrum.real = rng.standard_normal(spectrum.shape)
    spectrum.imag = rng.standard_normal(spectrum.shape)
    spectrum[0].imag = np.nan
    if length % 2 == 0:
        spectrum[-1].imag = np.inf
    spectrum.flags.writeable = False
    original = src.copy()
    result = np.full((2 * length + 2, columns + 2), 73, dtype=dtype)
    out = result[-2:0:-2, 1:-1]
    guards = np.ones(result.shape, dtype=bool)
    guards[-2:0:-2, 1:-1] = False

    for forward in (True, False):
        reference = spectrum.astype(np.complex128)
        reference[0].imag = 0
        if length % 2 == 0:
            reference[-1].imag = 0
        if forward:
            reference = reference.conj()
        for inorm, norm in enumerate(("forward", "ortho", "backward")):
            expected = np.fft.irfft(reference, n=length, axis=0, norm=norm)
            assert fft.c2r(spectrum, axes=(0,), lastsize=length, forward=forward,
                           inorm=inorm, out=out, nthreads=4) is out
            _assert_close(out, expected, 10 * tol[dtype])
            np.testing.assert_array_equal(result[guards], 73)
    np.testing.assert_array_equal(src, original)


@pmp("dtype", (np.float32, np.float64))
@pmp("shape,rank,nthreads", (
    ((17, 127, 1025), 2, 1),
    ((7, 11, 63, 512), 2, 2),
    ((17, 3, 61, 129), 3, 4),
    ((17, 3, 5, 31, 64), 4, 4),
    ((17, 3, 5, 31, 65), 4, 0),
))
def test_c2r_dense_planes(dtype, shape, rank, nthreads):
    rng = np.random.default_rng(291)
    length = shape[-1]
    axes = tuple(range(len(shape) - rank, len(shape)))
    spectrum = np.empty((*shape[:-1], length // 2 + 1), dtype=ctype[dtype])
    spectrum.real = rng.standard_normal(spectrum.shape)
    spectrum.imag = rng.standard_normal(spectrum.shape)
    original = spectrum.astype(np.complex128)
    spectrum.flags.writeable = False
    storage = np.full((shape[0] + 2, *shape[1:]), 59, dtype=dtype)
    out = storage[1:-1]

    for forward, inorm, norm in ((True, 1, "ortho"), (False, 2, "backward")):
        reference = original.conj() if forward else original
        expected = np.fft.irfftn(reference, s=shape[-rank:], axes=axes, norm=norm)
        assert fft.c2r(spectrum, axes=axes, lastsize=length, forward=forward,
                       inorm=inorm, out=out, nthreads=nthreads) is out
        _assert_close(out, expected, 10 * tol[dtype])
        np.testing.assert_array_equal(storage[[0, -1]], 59)
    np.testing.assert_array_equal(spectrum, original)


@pmp("dtype,shape,axes,forward,inorm,nthreads", (
    (np.float32, (128, 8190), (0, 1), True, 0, 1),
    (np.float64, (256, 4096), (0, 1), False, 2, 2),
    (np.float64, (7, 65, 3071), (1, 0, 2), True, 1, 4),
    (np.float32, (3, 5, 66, 4095), (2, 0, 1, 3), False, 0, 0),
    (np.float32, (5, 512, 1025), (1, 0, 2), True, 2, 2),
))
def test_c2r_dense_volume(dtype, shape, axes, forward, inorm, nthreads):
    rng = np.random.default_rng(7229)
    length = shape[-1]
    spectrum = np.empty((*shape[:-1], length // 2 + 1), dtype=ctype[dtype])
    spectrum.real = rng.standard_normal(spectrum.shape)
    spectrum.imag = rng.standard_normal(spectrum.shape)
    spectrum.flags.writeable = False
    reference = spectrum.astype(np.complex128)
    expected = np.fft.irfftn(reference.conj() if forward else reference,
                             s=tuple(shape[axis] for axis in axes), axes=axes,
                             norm=("forward", "ortho", "backward")[inorm])
    storage = np.full((shape[0] + 2, *shape[1:]), 19, dtype=dtype)
    out = storage[1:-1]

    assert fft.c2r(spectrum, axes=axes, lastsize=length, forward=forward,
                   inorm=inorm, out=out, nthreads=nthreads) is out
    _assert_close(out, expected, 10 * tol[dtype])
    np.testing.assert_array_equal(storage[[0, -1]], 19)
    np.testing.assert_array_equal(spectrum, reference)


@pmp("dtype", [np.float32, np.float64])
@pmp("length", [509, 521, 1531, 4093])
def test_odd_prime_real_fft(dtype, length):
    rng = np.random.default_rng(509)
    samples = rng.standard_normal((3, length)).astype(dtype)
    reference_input = samples.astype(np.float64)
    spectrum = np.empty((samples.shape[0], length//2+1), dtype=ctype[dtype])
    restored = np.empty_like(samples)
    samples.flags.writeable = False
    for inorm, norm in enumerate(("backward", "ortho", "forward")):
        for forward in (True, False):
            expected = np.fft.rfft(reference_input, norm=norm)
            if not forward:
                expected = expected.conj()
            assert fft.r2c(samples, axes=(-1,), inorm=inorm, forward=forward,
                           out=spectrum) is spectrum
            _assert_close(spectrum, expected, 10*tol[dtype])
            np.testing.assert_array_equal(spectrum[:, 0].imag, 0)
            # The final bin of an odd transform is complex. Only imaginary DC is ignored.
            spectrum[:, 0].imag = 3
            spectrum[:, -1].imag = 5
            reference = spectrum.astype(np.complex128)
            if forward:
                reference = reference.conj()
            expected = np.fft.irfft(reference, n=length,
                                    norm=("forward", "ortho", "backward")[inorm])
            assert fft.c2r(spectrum, axes=(-1,), lastsize=length, inorm=inorm,
                           forward=forward, out=restored) is restored
            _assert_close(restored, expected, 10*tol[dtype])
    np.testing.assert_array_equal(samples, reference_input)


@pmp("dtype", [np.float32, np.float64])
@pmp("length,rows", [(3*139, 3), (2*139, 9), (139**2, 1), (2*521, 3)])
def test_composite_length_real_fft(dtype, length, rows):
    rng = np.random.default_rng(139)
    shape = (rows, length) if rows > 1 else (length,)
    samples = rng.standard_normal(shape).astype(dtype)
    samples.flags.writeable = False
    bins = length//2+1
    spectrum = np.empty((*shape[:-1], bins), dtype=ctype[dtype])
    reference = np.fft.rfft(samples.astype(np.float64))
    restored = np.empty_like(samples)
    for forward in (True, False):
        assert fft.r2c(samples, axes=(-1,), forward=forward, out=spectrum) is spectrum
        _assert_close(spectrum, reference if forward else reference.conj(), 10*tol[dtype])
        np.testing.assert_array_equal(spectrum[..., 0].imag, 0)
        if length % 2 == 0:
            np.testing.assert_array_equal(spectrum[..., -1].imag, 0)

        # Odd lengths retain the last bin's imaginary part. Even lengths
        # discard it at Nyquist, just as both lengths discard imaginary DC.
        spectrum[..., 0].imag = 3
        spectrum[..., -1].imag = 5
        values = spectrum.astype(np.complex128)
        expected = np.fft.irfft(values.conj() if forward else values, n=length)
        assert fft.c2r(spectrum, axes=(-1,), lastsize=length, forward=forward,
                       inorm=2, out=restored) is restored
        _assert_close(restored, expected, 10*tol[dtype])


@pmp("dtype", [np.float32, np.float64])
@pmp("shape,axes", [
    ((2, 2, 2), (0, 1, 2)),
    ((3, 2, 2, 2, 2), (2, 4, 1, 3)),
    ((5, 2, 2, 2, 2, 2, 2), (-6, -5, -4, -3, -2, -1)),
    ((2, 3, 2), (0, 2)),
    ((3, 2, 3, 2), (1, 2, 3)),
])
def test_real_fft_binary_axes(dtype, shape, axes):
    rng = np.random.default_rng(61201)
    samples = rng.standard_normal(shape).astype(dtype)
    real = samples.astype(np.float64)
    complex_data = (real + 1j*rng.standard_normal(shape)).astype(ctype[dtype])
    spectrum = np.empty_like(complex_data)
    restored = np.empty_like(samples)
    saved_complex = complex_data.copy()
    for inorm, norm in enumerate(("backward", "ortho", "forward")):
        for forward in (True, False):
            expected = np.fft.rfftn(real, axes=axes, norm=norm)
            if not forward:
                expected = expected.conj()
            assert fft.r2c(samples, axes=axes, inorm=inorm, forward=forward,
                           out=spectrum, nthreads=1) is spectrum
            _assert_close(spectrum, expected, 8*tol[dtype])
            reference = complex_data.astype(np.complex128)
            if forward:
                reference = reference.conj()
            expected = np.fft.irfftn(reference, s=tuple(shape[axis] for axis in axes),
                                     axes=axes, norm=("forward", "ortho", "backward")[inorm])
            assert fft.c2r(complex_data, axes=axes, lastsize=2, inorm=inorm,
                           forward=forward, out=restored, nthreads=1) is restored
            _assert_close(restored, expected, 8*tol[dtype])
    np.testing.assert_array_equal(samples, real)
    np.testing.assert_array_equal(complex_data, saved_complex)


@pmp("dtype", [np.float32, np.float64])
def test_real_fft_binary_axes_padded_alias(dtype):
    rng = np.random.default_rng(661)
    spectrum = np.empty((5, 2, 2, 2), dtype=ctype[dtype])
    samples = spectrum.view(dtype)[..., :2]
    samples[...] = rng.standard_normal(samples.shape)
    reference = samples.astype(np.float64)
    axes = (1, 2, 3)
    expected = np.fft.rfftn(reference, axes=axes)
    assert fft.r2c(samples, axes=axes, out=spectrum) is spectrum
    _assert_close(spectrum, expected, 8*tol[dtype])
    assert fft.c2r(spectrum, axes=axes, lastsize=2, forward=False, inorm=2,
                   out=samples) is samples
    _assert_close(samples, reference, 8*tol[dtype])


@pmp("dtype", [np.float32, np.float64])
def test_real_fft_binary_spectrum_odd_output(dtype):
    rng = np.random.default_rng(511)
    shape = (2, 2, 3)
    axes = (0, 1, 2)
    spectrum = (rng.normal(size=(2, 2, 2)) + 1j*rng.normal(size=(2, 2, 2))).astype(ctype[dtype])
    expected = np.fft.irfftn(spectrum.astype(np.complex128), s=shape, axes=axes)
    out = np.empty(shape, dtype=dtype)
    for nthreads in (1, 2):
        assert fft.c2r(spectrum, axes=axes, lastsize=3, forward=False, inorm=2,
                       out=out, nthreads=nthreads) is out
        _assert_close(out, expected, 8*tol[dtype])
