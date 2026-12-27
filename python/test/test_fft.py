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


@pmp("n", [17, 64, 96, 127, 128, 199, 211, 257, 911, 1031, 3*127])
@pmp("dtype", [np.float32, np.float64])
def test_c2c_impulse_permutation(n, dtype):
    # Compare individual bins, since a round trip can hide a permutation.
    # Vary the impulse across rows and include a partial SIMD group.
    x = np.zeros((17, n), dtype=ctype[dtype])
    pos = np.arange(len(x))*(n-1)//(len(x)-1)
    x[np.arange(len(x)), pos] = 1
    phase = (pos[:, None]*np.arange(n)) % n
    ref = np.exp(-2j*np.pi*phase/n)
    for forward in (True, False):
        y = x.copy()
        fft.c2c(y, axes=(1,), forward=forward, out=y)
        expected = ref if forward else ref.conj()
        _assert_close(y, expected, 8*tol[dtype])
        _assert_close(fft.c2c(x[-1], forward=forward), expected[-1], 8*tol[dtype])


@pmp("shp, axes", [((73, 3, 3, 3, 3, 3), (1, 2, 3, 4, 5)),
                   ((5, 3, 3, 3, 3, 3, 3), (1, 2, 3, 4, 5, 6)),
                   ((11, 3, 2, 4), (3, 1, 2)),
                   ((7, 3, 3, 3, 3, 3, 2), (1, 6, 3, 2, 5, 4)),
                   ((5, 3, 3, 2), (3, 1, 2)),
                   ((7, 2, 5, 3, 4), (2, 4, 1, 3)),
                   ((2, 8, 8, 4, 4), (4, 3, 2, 1)),
                   ((2, 3, 4, 5), (1, 3))])
@pmp("dtype", [np.float32, np.float64])
@pmp("inorm", [0, 1, 2])
def test_c2c_short_axes(shp, axes, dtype, inorm):
    # Check the bin order and scale directly, including a partial last tile,
    # permuted axes, and a non-trailing set of axes.
    rng = np.random.default_rng(42)
    x = (rng.normal(size=shp) + 1j*rng.normal(size=shp)).astype(ctype[dtype])
    for forward in (True, False):
        func = np.fft.fftn if forward else np.fft.ifftn
        norm = ("backward", "ortho", "forward")[inorm if forward else 2-inorm]
        ref = func(x.astype(np.complex128), axes=axes, norm=norm)
        y = fft.c2c(x, axes=axes, forward=forward, inorm=inorm, nthreads=2)
        _assert_close(y, ref, 8*tol[dtype])
        y = x.copy()
        fft.c2c(y, axes=axes, forward=forward, inorm=inorm, out=y)
        _assert_close(y, ref, 8*tol[dtype])


@pmp("dtype", dtypes)
@pmp("inorm", [0, 1, 2])
def test_c2c_large_binary_axes(dtype, inorm):
    # The binary suffix exceeds 16 KiB in each precision.
    rng = np.random.default_rng(68)
    shape = (3,) + (2,)*12
    axes = tuple(range(2, 13, 2)) + tuple(range(1, 13, 2))
    x = (rng.normal(size=shape) + 1j*rng.normal(size=shape)).astype(ctype[dtype])
    for forward in (True, False):
        func = np.fft.fftn if forward else np.fft.ifftn
        norm = ("backward", "ortho", "forward")[inorm if forward else 2-inorm]
        ref = func(x.astype(np.complex128), axes=axes, norm=norm)
        for inplace in (True, False):
            src = x.copy()
            out = src if inplace else np.empty_like(src)
            fft.c2c(src, axes=axes, forward=forward, inorm=inorm,
                    out=out, nthreads=1)
            if not inplace:
                np.testing.assert_array_equal(src, x)
            _assert_close(out, ref, max(8*tol[dtype], 1e-14))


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


def test_multi_iter_bug():
    a=np.zeros((128000,),dtype=np.complex128)
    # this used to raise an exception
    fft.c2c(a[::2],axes=(0,),nthreads=8)


@pmp("dtype", dtypes)
@pmp("n", [256, 400, 1024])
@pmp("inorm", [0, 1, 2])
def test_real_contiguous_rows(dtype, n, inorm):
    rng = np.random.default_rng(69)
    x = rng.standard_normal((9, n)).astype(dtype)
    for forward in (True, False):
        # Padded rows in reverse order, with the real and complex views
        # sharing storage as they do in an in-place transform.
        buf = np.full((9, n//2+3), 37+19j, dtype=ctype[dtype])[::-1]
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


@pmp("n,hop", [(1, 2), (2, 1), (7, 9), (255, 64), (257, 30),
               (400, 160), (512, 128), (1024, 1024)])
@pmp("dtype", dtypes)
@pmp("power", [False, True])
@pmp("nthreads", [1, 2])
def test_windowed_spectrum(n, hop, dtype, power, nthreads):
    rng = np.random.default_rng(1013)
    x = rng.normal(size=n + 36*hop + hop//2).astype(dtype)
    w = rng.uniform(-1, 1, size=n).astype(dtype)
    x.flags.writeable = w.flags.writeable = False
    for a, win in [(x, w), (x[::-1], w[::-1]), (x[::2], w)]:
        rows = max(0, 1 + (len(a)-n)//hop)
        out = np.empty((rows, n//2+1), dtype=dtype)
        got = fft.windowed_spectrum(a, win, hop, power=power,
                                    nthreads=nthreads, out=out)
        assert got is out
        if rows:
            ref = np.array([np.abs(fft.r2c(a[j*hop:j*hop+n]*win))
                            for j in range(rows)])
            if power:
                ref *= ref
            assert l2error(ref, got) < 12*tol[dtype]


@pmp("length", [0, 7, 8, 10, 11, 12])
def test_windowed_spectrum_edges(length):
    x = np.arange(length, dtype=float)
    result = fft.windowed_spectrum(x, np.ones(8), 3)
    assert result.shape == (max(0, 1 + (length-8)//3), 5)
    assert result.dtype == x.dtype
    for j, row in enumerate(result):
        assert_allclose(row, np.abs(np.fft.rfft(x[3*j:3*j+8])), rtol=1e-14)


@pmp("dtype", [np.float32, np.float64])
def test_windowed_spectrum_range(dtype):
    # A representable magnitude can have a square outside the normal range.
    for exponent in (np.finfo(dtype).maxexp*3//4, np.finfo(dtype).minexp*3//4):
        x = np.zeros(8, dtype=dtype)
        x[1] = np.ldexp(1., exponent)
        y = fft.windowed_spectrum(x, np.ones_like(x), 1)
        assert_allclose(y, x[1], rtol=4*tol[dtype], atol=0)


def test_windowed_spectrum_invalid():
    x = np.arange(16, dtype=float)
    w = np.ones(8)
    f = fft.windowed_spectrum
    with pytest.raises(RuntimeError):
        f(x, w, 0)
    with pytest.raises(RuntimeError):
        f(x, w[:0], 4)
    for a, win in [(x[None], w), (x, w[None]), (x, w.astype('f')),
                   (x.astype(int), w)]:
        with pytest.raises((RuntimeError, TypeError)):
            f(a, win, 4)
    tmp = np.zeros(30)
    for out in (tmp[:15].reshape(3, 5).astype('f'), tmp[:12].reshape(3, 4),
                tmp[::2].reshape(3, 5), x[1:].reshape(3, 5)):
        with pytest.raises(RuntimeError):
            f(x, w, 4, out=out)
    with pytest.raises(RuntimeError):
        f(x, tmp[5:13], 4, out=tmp[:15].reshape(3, 5))
    with pytest.raises(RuntimeError):
        f(x[::-1], w, 4, out=x[:15].reshape(3, 5))


def test_windowed_spectrum_large_broadcast():
    if np.intp(0).itemsize < 8:
        pytest.skip("requires 64-bit arrays")
    a = np.broadcast_to(np.float64(1), (2**33,))
    with pytest.raises(RuntimeError, match="output too large"):
        fft.windowed_spectrum(a, a[:2**32], 1)


def test_windowed_spectrum_broadcast():
    w = np.broadcast_to(np.float32(0.5), (10,))
    x = np.broadcast_to(np.float32(1), (20,))
    ref = np.zeros((6, 6), np.float32)
    ref[:, 0] = 25
    assert_allclose(fft.windowed_spectrum(x, w, 2, power=True, nthreads=0), ref,
                    atol=1e-10, rtol=1e-6)


@pmp("dtype", [np.float32, np.float64])
def test_windowed_spectrum_odd_frame_groups(dtype):
    # SIMD frames and scalar remainder must both retain the last complex bin.
    x = np.zeros((35, 257), dtype=dtype)
    x[:, 3] = np.ldexp(dtype(1), np.finfo(dtype).maxexp*3//4)
    y = fft.windowed_spectrum(x.ravel(), np.ones(257, dtype=dtype), 257)
    assert_allclose(y, np.broadcast_to(x[:, 3:4], y.shape),
                    rtol=24*tol[dtype], atol=0)


@pmp("n,hop", [(1, 1), (2, 3), (7, 2), (64, 17), (257, 48), (400, 160), (1024, 512)])
@pmp("dtype", dtypes)
@pmp("nthreads", [1, 2])
def test_windowed_bandpower(n, hop, dtype, nthreads):
    rng = np.random.default_rng(735)
    w = rng.uniform(-1, 1, n).astype(dtype)[::-1]
    x = rng.normal(size=n + 35*hop + hop//2).astype(dtype)
    bank = rng.uniform(0, 1, (n//2+1, 9)).astype(dtype)
    bank[bank < .7] = 0
    bank[:, 2] = 0
    for a, f in [(x, bank), (x[::-1], bank[::-1, ::-1]),
                 (x, np.asfortranarray(bank)), (x, np.zeros_like(bank))]:
        a.flags.writeable = w.flags.writeable = f.flags.writeable = False
        power = fft.windowed_spectrum(a, w, hop, power=True)
        ref = power @ f
        out = np.empty_like(ref)
        plan = fft.PowerFilterBank(f)
        y = plan.apply(a, w, hop, out=out, nthreads=nthreads)
        assert y is out
        if np.any(ref):
            assert l2error(ref, y) < 40*tol[dtype]
        else:
            assert np.all(y == 0)
        result = plan.apply(a, w, hop, log_floor=1e-5, nthreads=nthreads)
        assert result.dtype == dtype
        assert_allclose(result, np.log(np.maximum(ref, dtype(1e-5))),
                        rtol=50*tol[dtype], atol=50*tol[dtype])


@pmp("n,hop", [(1, 1), (2, 1), (5, 7), (64, 13), (257, 32), (1000, 250)])
@pmp("dtype", dtypes)
@pmp("detrend", [False, True])
@pmp("nthreads", [1, 2])
def test_welch_density(n, hop, dtype, detrend, nthreads):
    rng = np.random.default_rng(894)
    x = rng.normal(size=n + 38*hop + hop//2).astype(dtype)
    w = rng.uniform(.1, .9, n).astype(dtype)[::-1]
    for a in (x, x[::-1], x[::2]):
        if len(a) < n:
            continue
        frames = np.lib.stride_tricks.sliding_window_view(a, n)[::hop]
        if detrend:
            frames = frames - frames.mean(axis=1, keepdims=True)
        ref = (abs(fft.r2c(frames*w, axes=(-1,)))**2).mean(axis=0)
        ref /= 8000*np.dot(w, w)
        ref[1:(n+1)//2] *= 2
        out = np.empty_like(ref)
        got = fft.welch_density(a, w, hop, fs=8000., detrend=detrend,
                                nthreads=nthreads, out=out)
        assert got is out
        if np.any(ref):
            assert l2error(ref, got) < 32*tol[dtype]
        else:
            assert np.all(got == 0)


@pmp("n", [2, 4, 18, 34, 400, 1024])
@pmp("dtype", [np.float32, np.float64])
def test_even_streaming_power(n, dtype):
    # Mix DC, Nyquist and quarter-rate tones. For lengths divisible by four,
    # only the small impulses survive cancellation at the other bins.
    frames = (np.array([1., -2., .5])[:, None] *
              np.resize([3., 2., 1., -2.], n)).astype(dtype)
    frames[np.arange(3), [0, n//2, n-1]] += [1/32, -1/16, 1/8]
    x = frames.ravel()
    w = np.resize(np.array([1., .5, .75, .25], dtype=dtype), n)
    frames, window = frames.astype(np.longdouble), w.astype(np.longdouble)
    amplitude = np.abs(np.fft.rfft(frames * window))
    # Compare in amplitude units to retain sensitivity at nearly cancelled bins.
    rtol = 8*tol[dtype]
    atol = rtol*np.max(np.sum(np.abs(frames * window), axis=1))
    power = fft.windowed_spectrum(x, w, n, power=True)
    assert_allclose(np.sqrt(power), amplitude, rtol=rtol, atol=atol)

    bins = sorted({0, n//4, n//2-1, n//2})
    filters = np.zeros((n//2+1, len(bins)), dtype=dtype)
    filters[bins, np.arange(len(bins))] = 1
    bands = fft.PowerFilterBank(filters).apply(x, w, n)
    assert_allclose(np.sqrt(bands), amplitude[:, bins], rtol=rtol, atol=atol)

    fs = 8000.
    scale = 1 / (fs * np.dot(window, window))
    for detrend in (False, True):
        if detrend:
            centered = frames - frames.mean(axis=1, keepdims=True)
            amplitude = np.abs(np.fft.rfft(centered * window))
        psd = (amplitude**2).mean(axis=0) * scale
        psd[1:-1] *= 2
        got = fft.welch_density(x, w, n, fs, detrend=detrend)
        assert_allclose(np.sqrt(got), np.sqrt(psd), rtol=rtol,
                        atol=atol*np.sqrt(2*scale))


def test_windowed_bandpower_and_welch_density_edges():
    a, w = np.arange(16.), np.ones(8)
    bank = np.broadcast_to(np.ones((1, 2)), (5, 2))
    f, g = fft.PowerFilterBank(bank).apply, fft.welch_density
    assert f(a[:7], w, 4).shape == (0, 2)
    assert_allclose(f(a, w, 4, nthreads=0),
                    fft.windowed_spectrum(a, w, 4, power=True) @ bank)
    assert_allclose(g(a[:8], w, 3, 8., nthreads=0).sum(), np.mean(a[:8]**2))
    for p in [0., -1., np.inf, np.nan]:
        with pytest.raises(RuntimeError):
            g(a, w, 4, p)
    for p in [-1., np.inf, np.nan]:
        with pytest.raises(RuntimeError):
            f(a, w, 4, log_floor=p)
    for bad in (bank[:-1], bank[:, :0], bank.astype('f'), -bank):
        with pytest.raises(RuntimeError):
            fft.PowerFilterBank(bad).apply(a, w, 4)
    for v, win, h in ((a, w, 0), (a, w[:0], 4), (a, w.astype('f'), 4)):
        with pytest.raises(RuntimeError):
            f(v, win, h)
        with pytest.raises(RuntimeError):
            g(v, win, h, 1.)
    for v, win in [(a[:7], w), (a, w*0)]:
        with pytest.raises(RuntimeError):
            g(v, win, 4, 1.)
    for out in (a[:6].reshape(3, 2), w[:6].reshape(3, 2),
                np.empty((2, 3)).T, np.empty((2, 2)), np.empty((3, 2), 'f')):
        with pytest.raises(RuntimeError):
            f(a[::-1], w, 4, out=out)
    for out in (a[:5], w[:5], np.empty(10)[::2], np.empty(6), np.empty(5, 'f')):
        with pytest.raises(RuntimeError):
            g(a, w, 4, 8., out=out)


def test_windowed_bandpower_snapshot():
    x, w = np.arange(16.), np.ones(8)
    filters = np.eye(5)[:, ::-1].copy()
    plan = fft.PowerFilterBank(filters)
    filters.fill(0)
    expected = fft.windowed_spectrum(x, w, 4, power=True)[:, ::-1]
    assert_allclose(plan.apply(x, w, 4), expected)
    for bad in (np.inf, -np.inf, np.nan):
        filters[2, 1] = bad
        with pytest.raises(RuntimeError):
            fft.PowerFilterBank(filters)


@pmp("n,hop", [(1, 1), (15, 7), (64, 9), (100, 25), (257, 32), (400, 160)])
@pmp("dtype", dtypes)
@pmp("nthreads", [1, 2])
def test_welch_density_and_windowed_bandpower_batch(n, hop, dtype, nthreads):
    rng = np.random.default_rng(13742)
    w = rng.uniform(.1, .9, n).astype(dtype)[::-1]
    x = rng.normal(size=(17, n+18*hop+hop//2)).astype(dtype)
    bank = np.zeros((n//2+1, 6), dtype=dtype)
    bank[np.arange(len(bank)), np.arange(len(bank)) % 5] = 1
    bank = bank[::-1]
    plan = fft.PowerFilterBank(bank)
    for a in (x, np.asfortranarray(x), x[::-1, ::-1], x[::3, ::2],
              np.broadcast_to(x[:1], (3, x.shape[1])), x[:1], x[:, :n]):
        a.flags.writeable = False
        frames = np.lib.stride_tricks.sliding_window_view(a, n, axis=1)[:, ::hop]
        for detrend in (False, True):
            data = frames
            if detrend:
                data = frames - frames.mean(axis=-1, keepdims=True)
            p = abs(fft.r2c(data*w, axes=(-1,)))**2
            expected = p.mean(axis=1)/(8000*np.dot(w, w))
            expected[:, 1:(n+1)//2] *= 2
            out = np.empty_like(expected)
            got = fft.welch_density(a, w, hop, fs=8000., detrend=detrend,
                                    nthreads=nthreads, out=out)
            assert got is out and got.dtype == dtype
            if np.any(expected):
                assert l2error(expected, got) < 50*tol[dtype]
            else:
                assert np.all(got == 0)
            if not detrend:
                ref = p @ bank
                y = np.empty_like(ref)
                assert plan.apply(a, w, hop, out=y, nthreads=nthreads) is y
                assert l2error(ref, y) < 50*tol[dtype]
                logy = plan.apply(a, w, hop, log_floor=.1, nthreads=nthreads)
                assert_allclose(logy, np.log(np.maximum(y, dtype(.1))),
                                rtol=10*tol[dtype], atol=10*tol[dtype])


def test_welch_density_and_windowed_bandpower_batch_edges():
    w = np.ones(8)
    a = np.arange(64.).reshape(4, 16)
    f = fft.PowerFilterBank(np.ones((5, 2))).apply
    assert f(a[:, :7], w, 4).shape == (4, 0, 2)
    assert_allclose(f(a, w, 4, nthreads=0), np.stack([f(row, w, 4) for row in a]))
    g = fft.welch_density
    for method, shape in [(lambda x, w, out: f(x, w, 4, out=out), (4, 3, 2)),
                          (lambda x, w, out: g(x, w, 4, 12., out=out), (4, 5))]:
        buf = np.ones(64)
        bad = np.empty(shape)
        bad.flags.writeable = False
        for dst in (bad, np.empty(shape, 'f'), np.empty(shape[:-1]),
                    np.empty(shape)[..., ::-1], a.ravel()[-np.prod(shape):].reshape(shape)):
            with pytest.raises((TypeError, RuntimeError, ValueError)):
                method(a[::-1, ::-1], w, dst)
        with pytest.raises(RuntimeError):
            method(a, buf[:8], buf[:np.prod(shape)].reshape(shape))
        for x in (a[:0], a[:, :, None]):
            with pytest.raises(RuntimeError):
                method(x, w, None)
    with pytest.raises(RuntimeError):
        g(a[:, :7], w, 1, 8000)
    with pytest.raises(RuntimeError):
        g(a, w*0, 1, 8000)
    with pytest.raises(RuntimeError):
        g(a, w, 1, np.nan)
    with pytest.raises(RuntimeError):
        f(a, w, 1, log_floor=-1)
    # Squaring in float would overflow before the sample rate normalization.
    p = g(np.full((4, 2048), 1.e19, 'f'), np.ones(64, 'f'), 16, 65536.)
    assert_allclose(p[:, 0], 1.e38*64/65536, rtol=1.e-6)


@pmp("dtype", [np.float32, np.float64])
@pmp("nframes,shift,top_db", [(7, 3, None), (7, 3, 12.), (4, 6, 12.)])
def test_rolling_logmel(dtype, nframes, shift, top_db):
    n, hop = 33, 11
    rng = np.random.default_rng(32141)
    window = np.hanning(n).astype(dtype)
    filters = rng.uniform(0, 1, (n//2+1, 5)).astype(dtype)
    filters[:, -1] = 0
    floor = 1e-8
    rolling = fft.RollingLogMel(window, hop, filters, nframes, shift,
                                log_floor=floor, top_db=top_db)
    span = n + (nframes-1)*hop
    assert rolling.context_samples == span
    samples = rng.normal(size=span+13*shift*hop).astype(dtype)

    # The transform retains its own window and filter coefficients.
    plan = fft.PowerFilterBank(filters)
    reference_window = window.copy()
    window.fill(0)
    filters.fill(0)

    out = np.empty((nframes, 5), dtype=dtype)
    for start in range(0, 14*shift*hop, shift*hop):
        clip = samples[start:start+span]
        got = rolling.update(clip, out=out)
        assert got is out
        expected = plan.apply(clip, reference_window, hop, log_floor=floor)
        if top_db is not None:
            expected = np.maximum(expected-expected.max(), -top_db*np.log(10)/10)
        assert_allclose(got, expected, rtol=8*tol[dtype], atol=8*tol[dtype])


def test_rolling_logmel_drops_previous_peak():
    window = np.ones(2)
    filters = np.array([[1.], [0.]])
    rolling = fft.RollingLogMel(window, 2, filters, 5, 2, top_db=20.)
    samples = np.repeat([100., 1., 1., 1., 1., 2., 1.], 2)
    first = rolling.update(samples[:10])
    second = rolling.update(samples[4:])
    np.testing.assert_array_equal(first[:1], np.zeros((1, 1)))
    assert_allclose(first[1:], -2*np.log(10))
    assert_allclose(second[:, 0], np.array([-1., -1., -1., 0., -1.])*np.log(4),
                    atol=1e-15)


@pmp("dtype", [np.float32, np.float64])
@pmp("n,hop,nframes,shift", [(32, 9, 7, 3), (33, 9, 8, 2), (33, 9, 4, 4)])
def test_rolling_welch(dtype, n, hop, nframes, shift):
    rng = np.random.default_rng(19167)
    fs = 360.
    window = np.hanning(n).astype(dtype)
    span = n + (nframes-1)*hop
    samples = rng.normal(size=span+13*shift*hop).astype(dtype)
    rolling = fft.RollingWelch(window, hop, fs, nframes, shift)
    assert rolling.context_samples == span
    reference_window = window.astype(np.float64)
    window.fill(0)
    out = np.empty(n//2+1)
    for start in range(0, 14*shift*hop, shift*hop):
        clip = samples[start:start+span]
        got = rolling.update(clip, out=out)
        assert got is out
        expected = fft.welch_density(clip.astype(np.float64), reference_window, hop, fs)
        assert_allclose(got, expected, rtol=2e-14, atol=0)


@pmp("dtype,level,window_level", [
    (np.float32, 1e-30, 1e30), (np.float32, 1e19, 1e-30),
    (np.float64, 1e-150, 1e200), (np.float64, 1e150, 1e-200),
])
def test_rolling_welch_range(dtype, level, window_level):
    n, fs = 64, 65536.
    window = np.full(n, window_level, dtype=dtype)
    rolling = fft.RollingWelch(window, 16, fs, 7, 3)
    samples = np.full(rolling.context_samples, level, dtype=dtype)
    got = rolling.update(samples)
    assert got.dtype == np.float64
    assert_allclose(got[0], float(samples[0])**2*n/fs, rtol=2e-14, atol=0)
    np.testing.assert_array_equal(got[1:], np.zeros(n//2))


def test_rolling_welch_drops_large_power():
    window = np.ones(8)
    rolling = fft.RollingWelch(window, 8, 16., 7, 3)
    samples = np.resize(np.array([1., 0., 0., 0., 0., 0., 0., 0.]), 80)
    samples[0] = 1e100
    rolling.update(samples[:56])
    assert_allclose(rolling.update(samples[24:]), fft.welch_density(samples[24:], window, 8, 16.),
                    rtol=2e-14, atol=0)


@pmp("kind", ["logmel", "welch"])
def test_rolling_update_errors_reset_history(kind):
    n, hop, nframes, shift = 8, 4, 7, 3
    window = np.ones(n)
    if kind == "logmel":
        filters = np.ones((n//2+1, 2))
        rolling = fft.RollingLogMel(window, hop, filters, nframes, shift)
    else:
        rolling = fft.RollingWelch(window, hop, 16., nframes, shift)
    rng = np.random.default_rng(314159)
    a = rng.normal(size=rolling.context_samples)
    b = rng.normal(size=rolling.context_samples)
    b.flags.writeable = False
    expected = rolling.update(b)
    snapshot = expected.copy()

    rolling.reset()
    first = rolling.update(a)
    overlapping = a[:first.size].reshape(first.shape)
    readonly = np.empty_like(first)
    readonly.flags.writeable = False
    invalid_calls = [
        (a[:-1], None), (a[::-1], None), (a.astype(np.float32), None),
        (a, readonly), (a, np.empty_like(first, dtype=np.float32)),
        (a, np.empty(first.size+1)), (a, overlapping),
    ]
    for clip, out in invalid_calls:
        rolling.reset()
        np.testing.assert_array_equal(rolling.update(a), first)
        with pytest.raises((TypeError, RuntimeError, ValueError)):
            rolling.update(clip, out=out)
        np.testing.assert_array_equal(rolling.update(b), snapshot)
    np.testing.assert_array_equal(expected, snapshot)

    # Changing an allocated result cannot affect the internal frame history.
    rolling.reset()
    first = rolling.update(a)
    first.fill(0)
    next_clip = np.concatenate((a[shift*hop:], b[:shift*hop]))
    rolling_result = rolling.update(next_clip)
    rolling.reset()
    assert_allclose(rolling_result, rolling.update(next_clip), rtol=2e-14, atol=1e-15)


def test_rolling_constructor_errors():
    window = np.ones(8)
    filters = np.ones((5, 2))
    errors = (TypeError, RuntimeError, ValueError)
    for hop, nframes, shift in [(0, 7, 3), (4, 0, 3), (4, 7, 0)]:
        with pytest.raises(errors):
            fft.RollingLogMel(window, hop, filters, nframes, shift)
        with pytest.raises(errors):
            fft.RollingWelch(window, hop, 16., nframes, shift)
    for value in (0., -1., np.inf, np.nan):
        with pytest.raises(errors):
            fft.RollingLogMel(window, 4, filters, 7, 3, top_db=value)
        with pytest.raises(errors):
            fft.RollingLogMel(window, 4, filters, 7, 3, log_floor=value)
        with pytest.raises(errors):
            fft.RollingWelch(window, 4, value, 7, 3)
    for bank in (filters[:-1], filters[:, :0], filters.astype(np.float32), -filters):
        with pytest.raises(errors):
            fft.RollingLogMel(window, 4, bank, 7, 3)
    with pytest.raises(errors):
        fft.RollingWelch(window*0, 4, 16., 7, 3)


@pmp("dtype", [np.float32, np.float64])
@pmp("top_db", [None, 80.])
def test_rolling_logmel_pooled(dtype, top_db):
    n, hop, nframes, shift, pool_size, bands = 32, 9, 98, 5, 7, 5
    rng = np.random.default_rng(69137)
    window = np.hanning(n).astype(dtype)
    filters = rng.uniform(0, 1, (n//2+1, bands)).astype(dtype)
    filters[:, -1] = 0
    rolling = fft.RollingLogMel(window, hop, filters, nframes, shift, top_db=top_db)
    plan = fft.PowerFilterBank(filters)
    span = rolling.context_samples
    samples = rng.normal(size=span+24*shift*hop).astype(dtype)
    out = np.empty((nframes//pool_size, bands), dtype=dtype)

    for i, start in enumerate(range(0, 25*shift*hop, shift*hop)):
        clip = samples[start:start+span]
        expected = plan.apply(clip, window, hop, log_floor=1e-10)
        if top_db is not None:
            expected = np.maximum(expected-expected.max(), -top_db*np.log(10)/10)
        if i % 4 == 1:
            got = rolling.update(clip)
        else:
            expected = expected.reshape(-1, pool_size, bands).mean(axis=1)
            if i == 0:
                retained = got = rolling.update_pooled(clip, pool_size)
                snapshot = retained.copy()
            else:
                got = rolling.update_pooled(clip, pool_size, out=out)
                assert got is out
        assert got.dtype == dtype
        assert_allclose(got, expected, rtol=8*tol[dtype], atol=8*tol[dtype])
        if i:
            got.fill(0)
    np.testing.assert_array_equal(retained, snapshot)


def test_rolling_logmel_pooled_clips_before_averaging():
    window = np.ones(2)
    filters = np.array([[1., 0.], [0., 0.]])
    rolling = fft.RollingLogMel(window, 2, filters, 6, 2, top_db=20.)
    samples = np.repeat([100., 1., 1., 1., 2., 1., 1., 1.], 2)
    floor = -2*np.log(10)
    first = rolling.update_pooled(samples[:12], 3)
    assert_allclose(first, [[2*floor/3, floor], [floor, floor]])
    second = rolling.update_pooled(samples[4:], 3)
    assert_allclose(second, [[-2*np.log(4)/3, floor], [-np.log(4), floor]])


def test_rolling_logmel_pooled_errors_reset_history():
    rng = np.random.default_rng(10821)
    window = np.ones(8)
    filters = np.ones((5, 3))
    rolling = fft.RollingLogMel(window, 4, filters, 14, 5)
    pool_size = 7
    a, b = rng.normal(size=(2, rolling.context_samples))
    expected = rolling.update_pooled(b, pool_size)
    readonly = np.empty_like(expected)
    readonly.flags.writeable = False
    overlapping = a[1:expected.size+1].reshape(expected.shape)
    invalid_calls = [
        (a, 0, None), (a, -1, None), (a, 4, None), (a, 1 << 100, None),
        (a[:-1], pool_size, None), (a[::-1], pool_size, None),
        (a, pool_size, readonly), (a, pool_size, overlapping),
        (a, pool_size, np.empty_like(expected, dtype=np.float32)),
        (a, pool_size, np.empty(expected.shape[::-1]).T),
        (a, pool_size, np.empty((1, expected.shape[1]))),
    ]
    for clip, size, out in invalid_calls:
        rolling.reset()
        rolling.update(a)
        with pytest.raises((TypeError, RuntimeError, ValueError, OverflowError)):
            rolling.update_pooled(clip, size, out=out)
        np.testing.assert_array_equal(rolling.update_pooled(b, pool_size), expected)


@pmp("dtype", [np.float32, np.float64])
def test_rolling_logmel_pooled_large_group_accuracy(dtype):
    nframes, shift, bands = 8192, 17, 65
    floor = dtype(1e-8)
    window = np.ones(1, dtype=dtype)
    filters = np.ones((1, bands), dtype=dtype)
    rolling = fft.RollingLogMel(window, 1, filters, nframes, shift, log_floor=float(floor))
    samples = np.zeros(nframes+shift, dtype=dtype)
    expected = dtype(np.log(float(floor)))
    accumulator = np.float64 if dtype == np.float32 else np.longdouble
    rtol = max(3*np.finfo(dtype).eps, nframes*np.finfo(accumulator).eps)
    for start in (0, shift):
        got = rolling.update_pooled(samples[start:start+nframes], nframes)
        assert got.shape == (1, bands) and got.dtype == dtype
        assert_allclose(got, expected, rtol=rtol, atol=0)
