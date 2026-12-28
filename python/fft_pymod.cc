/*
This file is part of pocketfft.

Copyright (C) 2010-2025 Max-Planck-Society
Copyright (C) 2019 Peter Bell

Authors: Martin Reinecke, Peter Bell

All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright notice, this
  list of conditions and the following disclaimer in the documentation and/or
  other materials provided with the distribution.
* Neither the name of the copyright holder nor the names of its contributors may
  be used to endorse or promote products derived from this software without
  specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

/*
 *  Python interface.
 */

// IMPORTANT: always include "pybind_utils.h" first, even before standard headers
#include "ducc0/bindings/pybind_utils.h"
#include "ducc0/fft/fft.h"
#include <atomic>
#include <complex>
#include <cstdint>
#include <cstring>

namespace DUCC0_NAMESPACE {

namespace detail_pymodule_fft {

using namespace std;

namespace {

using shape_t = fmav_info::shape_t;

#ifdef DUCC0_USE_NANOBIND
using ldbl_t = double;
#else
// Only instantiate long double transforms if they offer more precision
using ldbl_t = typename conditional<
  sizeof(long double)==sizeof(double), double, long double>::type;
#endif

using c64 = complex<float>;
using c128 = complex<double>;
using clong = complex<ldbl_t>;
using f32 = float;
using f64 = double;
using flong = ldbl_t;

using OptAxes = optional<vector<ptrdiff_t>>;

static shape_t makeaxes(const CNpArr &in, const OptAxes &axes)
  {
  auto ndim = in.ndim();
  MR_assert(ndim>0, "arrays must be at least 1D");
  if (!axes)
    {
    shape_t res(size_t(in.ndim()));
    for (size_t i=0; i<res.size(); ++i)
      res[i]=i;
    return res;
    }
  auto tmp=axes.value();
  if ((tmp.size()>size_t(ndim)) || (tmp.size()==0))
    throw runtime_error("bad axes argument");
  for (auto& sz: tmp)
    {
    if (sz<0)
      sz += ndim;
    if ((sz>=ptrdiff_t(ndim)) || (sz<0))
      throw invalid_argument("axes exceeds dimensionality of output");
    }
  return shape_t(tmp.begin(), tmp.end());
  }

#define DISPATCH(arr, T1, T2, T3, func, args) \
  { \
  if (isPyarr<T1>(arr)) return func<double> args; \
  if (isPyarr<T2>(arr)) return func<float> args;  \
  if (isPyarr<T3>(arr)) return func<ldbl_t> args; \
  throw runtime_error("unsupported data type"); \
  }

template<typename T> static T norm_fct(int inorm, size_t N)
  {
  if (inorm==0) return T(1);
  if (inorm==2) return T(1/ldbl_t(N));
  if (inorm==1) return T(1/sqrt(ldbl_t(N)));
  throw invalid_argument("invalid value for inorm (must be 0, 1, or 2)");
  }

template<typename T> static T norm_fct(int inorm, const shape_t &shape,
  const shape_t &axes, size_t fct=1, int delta=0)
  {
  if (inorm==0) return T(1);
  size_t N(1);
  for (auto a: axes)
    N *= fct * size_t(int64_t(shape[a])+delta);
  return norm_fct<T>(inorm, N);
  }

template<typename T> static NpArr c2c_internal(const CNpArr &in,
  const OptAxes &axes_, bool forward, int inorm, const OptNpArr &out_,
  size_t nthreads)
  {
  auto axes = makeaxes(in, axes_);
  auto ain = to_cfmav<complex<T>>(in, "a");
  auto [out, aout] = get_OptNpArr_and_vfmav<complex<T>>(out_, ain.shape(), "out");
  {
  py::gil_scoped_release release;
  T fct = norm_fct<T>(inorm, ain.shape(), axes);
  DUCC0_NAMESPACE::c2c(ain, aout, axes, forward, fct, nthreads);
  }
  return out;
  }

template<typename T> static NpArr c2c_sym_internal(const CNpArr &in,
  const OptAxes &axes_, bool forward, int inorm, const OptNpArr &out_,
  size_t nthreads)
  {
  auto axes = makeaxes(in, axes_);
  auto ain = to_cfmav<T>(in, "a");
  auto [out, aout] = get_OptNpArr_and_vfmav<complex<T>>(out_, ain.shape(), "out");
  {
  py::gil_scoped_release release;
  T fct = norm_fct<T>(inorm, ain.shape(), axes);
  // select proper sub-array for FFT
  auto shp_half = aout.shape();
  shp_half[axes.back()] = shp_half[axes.back()]/2+1;
  vfmav<complex<T>> aout_half(aout, shp_half, aout.stride());
  DUCC0_NAMESPACE::r2c(ain, aout_half, axes, forward, fct, nthreads);
  // now fill in second half
  using namespace DUCC0_NAMESPACE::detail_fft;
  hermiteHelper(0, 0, 0, 0, aout, aout, axes, [](const complex<T> &c, complex<T> &, complex<T> &c1)
    {
    c1 = conj(c);
    }, nthreads);
  }
  return out;
  }

NpArr c2c(const CNpArr &a, const OptAxes &axes_, bool forward,
  int inorm, const OptNpArr &out_, size_t nthreads)
  {
  if (isPyarr<c64>(a)||isPyarr<c128>(a)||isPyarr<clong>(a))
    DISPATCH(a, c128, c64, clong, c2c_internal, (a, axes_, forward,
             inorm, out_, nthreads))

  DISPATCH(a, f64, f32, flong, c2c_sym_internal, (a, axes_, forward,
           inorm, out_, nthreads))
  }

template<typename T> static NpArr r2c_internal(const CNpArr &in,
  const OptAxes &axes_, bool forward, int inorm, const OptNpArr &out_,
  size_t nthreads)
  {
  auto axes = makeaxes(in, axes_);
  auto ain = to_cfmav<T>(in, "a");
  auto dims_out(ain.shape());
  dims_out[axes.back()] = (dims_out[axes.back()]>>1)+1;
  auto [out, aout] = get_OptNpArr_and_vfmav<complex<T>>(out_, dims_out, "out");
  {
  py::gil_scoped_release release;
  T fct = norm_fct<T>(inorm, ain.shape(), axes);
  DUCC0_NAMESPACE::r2c(ain, aout, axes, forward, fct, nthreads);
  }
  return out;
  }

NpArr r2c(const CNpArr &in, const OptAxes &axes_, bool forward,
  int inorm, const OptNpArr &out_, size_t nthreads)
  {
  DISPATCH(in, f64, f32, flong, r2c_internal, (in, axes_, forward, inorm, out_,
    nthreads))
  }

template<typename T> static NpArr r2r_fftpack_internal(const CNpArr &in,
  const OptAxes &axes_, bool real2hermitian, bool forward, int inorm,
  const OptNpArr &out_, size_t nthreads)
  {
  auto axes = makeaxes(in, axes_);
  auto ain = to_cfmav<T>(in, "a");
  auto [out, aout] = get_OptNpArr_and_vfmav<T>(out_, ain.shape(), "out");
  {
  py::gil_scoped_release release;
  T fct = norm_fct<T>(inorm, ain.shape(), axes);
  DUCC0_NAMESPACE::r2r_fftpack(ain, aout, axes, real2hermitian, forward, fct, nthreads);
  }
  return out;
  }

NpArr r2r_fftpack(const CNpArr &in, const OptAxes &axes_,
  bool real2hermitian, bool forward, int inorm, const OptNpArr &out_,
  size_t nthreads)
  {
  DISPATCH(in, f64, f32, flong, r2r_fftpack_internal, (in, axes_,
    real2hermitian, forward, inorm, out_, nthreads))
  }

template<typename T> static NpArr r2r_fftw_internal(const CNpArr &in,
  const OptAxes &axes_, bool forward, int inorm,
  const OptNpArr &out_, size_t nthreads)
  {
  auto axes = makeaxes(in, axes_);
  auto ain = to_cfmav<T>(in, "a");
  auto [out, aout] = get_OptNpArr_and_vfmav<T>(out_, ain.shape(), "out");
  {
  py::gil_scoped_release release;
  T fct = norm_fct<T>(inorm, ain.shape(), axes);
  DUCC0_NAMESPACE::r2r_fftw(ain, aout, axes, forward, fct, nthreads);
  }
  return out;
  }

NpArr r2r_fftw(const CNpArr &in, const OptAxes &axes_,
  bool forward, int inorm, const OptNpArr &out_, size_t nthreads)
  {
  DISPATCH(in, f64, f32, flong, r2r_fftw_internal, (in, axes_,
    forward, inorm, out_, nthreads))
  }

template<typename T> static NpArr dct_internal(const CNpArr &in,
  const OptAxes &axes_, int type, int inorm, const OptNpArr &out_,
  size_t nthreads)
  {
  auto axes = makeaxes(in, axes_);
  auto ain = to_cfmav<T>(in, "a");
  auto [out, aout] = get_OptNpArr_and_vfmav<T>(out_, ain.shape(), "out");
  {
  py::gil_scoped_release release;
  T fct = (type==1) ? norm_fct<T>(inorm, ain.shape(), axes, 2, -1)
                    : norm_fct<T>(inorm, ain.shape(), axes, 2);
  bool ortho = (inorm==1);
  DUCC0_NAMESPACE::dct(ain, aout, axes, type, fct, ortho, nthreads);
  }
  return out;
  }

NpArr dct(const CNpArr &in, int type, const OptAxes &axes_,
  int inorm, const OptNpArr &out_, size_t nthreads)
  {
  if ((type<1) || (type>4)) throw invalid_argument("invalid DCT type");
  DISPATCH(in, f64, f32, flong, dct_internal, (in, axes_, type, inorm, out_,
    nthreads))
  }

template<typename T> static NpArr dst_internal(const CNpArr &in,
  const OptAxes &axes_, int type, int inorm, const OptNpArr &out_,
  size_t nthreads)
  {
  auto axes = makeaxes(in, axes_);
  auto ain = to_cfmav<T>(in, "a");
  auto [out, aout] = get_OptNpArr_and_vfmav<T>(out_, ain.shape(), "out");
  {
  py::gil_scoped_release release;
  T fct = (type==1) ? norm_fct<T>(inorm, ain.shape(), axes, 2, 1)
                    : norm_fct<T>(inorm, ain.shape(), axes, 2);
  bool ortho = (inorm==1);
  DUCC0_NAMESPACE::dst(ain, aout, axes, type, fct, ortho, nthreads);
  }
  return out;
  }

NpArr dst(const CNpArr &in, int type, const OptAxes &axes_,
  int inorm, const OptNpArr &out_, size_t nthreads)
  {
  if ((type<1) || (type>4)) throw invalid_argument("invalid DST type");
  DISPATCH(in, f64, f32, flong, dst_internal, (in, axes_, type, inorm,
    out_, nthreads))
  }

template<typename T> static NpArr c2r_internal(const NpArr &in,
  const OptAxes &axes_, size_t lastsize, bool forward, int inorm,
  const OptNpArr &out_, size_t nthreads, bool allow_overwriting_input)
  {
  auto axes = makeaxes(CNpArr(in), axes_);
  size_t axis = axes.back();
  auto ain_c = to_cfmav<complex<T>>(in, "a");
  shape_t dims_out(ain_c.shape());
  if (lastsize==0) lastsize=2*ain_c.shape(axis)-1;
  if ((lastsize/2) + 1 != ain_c.shape(axis))
    throw invalid_argument("bad lastsize");
  dims_out[axis] = lastsize;
  auto [out, aout] = get_OptNpArr_and_vfmav<T>(out_, dims_out, "out");
  T fct = norm_fct<T>(inorm, aout.shape(), axes);
  if (allow_overwriting_input)
    {
    auto ain = to_vfmav<complex<T>>(in, "a");
    {
    py::gil_scoped_release release;
    DUCC0_NAMESPACE::c2r_mut(ain, aout, axes, forward, fct, nthreads);
    }
    }
  else
    {
    py::gil_scoped_release release;
    DUCC0_NAMESPACE::c2r(ain_c, aout, axes, forward, fct, nthreads);
    }
  return out;
  }

NpArr c2r(NpArr &in, const OptAxes &axes_, size_t lastsize,
  bool forward, int inorm, const OptNpArr &out_, size_t nthreads,
  bool allow_overwriting_input)
  {
  DISPATCH(in, c128, c64, clong, c2r_internal, (in, axes_, lastsize, forward,
    inorm, out_, nthreads, allow_overwriting_input))
  }

template<typename T> static NpArr separable_hartley_internal(const CNpArr &in,
  const OptAxes &axes_, int inorm, const OptNpArr &out_, size_t nthreads)
  {
  auto axes = makeaxes(in, axes_);
  auto ain = to_cfmav<T>(in, "a");
  auto [out, aout] = get_OptNpArr_and_vfmav<T>(out_, ain.shape(), "out");
  {
  py::gil_scoped_release release;
  T fct = norm_fct<T>(inorm, ain.shape(), axes);
  DUCC0_NAMESPACE::r2r_separable_hartley(ain, aout, axes, fct, nthreads);
  }
  return out;
  }

NpArr separable_hartley(const CNpArr &in, const OptAxes &axes_,
  int inorm, const OptNpArr &out_, size_t nthreads)
  {
  DISPATCH(in, f64, f32, flong, separable_hartley_internal, (in, axes_, inorm,
    out_, nthreads))
  }

template<typename T> static NpArr genuine_hartley_internal(const CNpArr &in,
  const OptAxes &axes_, int inorm, const OptNpArr &out_, size_t nthreads)
  {
  auto axes = makeaxes(in, axes_);
  auto ain = to_cfmav<T>(in, "a");
  auto [out, aout] = get_OptNpArr_and_vfmav<T>(out_, ain.shape(), "out");
  {
  py::gil_scoped_release release;
  T fct = norm_fct<T>(inorm, ain.shape(), axes);
  DUCC0_NAMESPACE::r2r_genuine_hartley(ain, aout, axes, fct, nthreads);
  }
  return out;
  }

NpArr genuine_hartley(const CNpArr &in, const OptAxes &axes_,
  int inorm, const OptNpArr &out_, size_t nthreads)
  {
  DISPATCH(in, f64, f32, flong, genuine_hartley_internal, (in, axes_, inorm,
    out_, nthreads))
  }

template<typename T> static NpArr separable_fht_internal(const CNpArr &in,
  const OptAxes &axes_, int inorm, const OptNpArr &out_, size_t nthreads)
  {
  auto axes = makeaxes(in, axes_);
  auto ain = to_cfmav<T>(in, "a");
  auto [out, aout] = get_OptNpArr_and_vfmav<T>(out_, ain.shape(), "out");
  {
  py::gil_scoped_release release;
  T fct = norm_fct<T>(inorm, ain.shape(), axes);
  DUCC0_NAMESPACE::r2r_separable_fht(ain, aout, axes, fct, nthreads);
  }
  return out;
  }

NpArr separable_fht(const CNpArr &in, const OptAxes &axes_,
  int inorm, const OptNpArr &out_, size_t nthreads)
  {
  DISPATCH(in, f64, f32, flong, separable_fht_internal, (in, axes_, inorm,
    out_, nthreads))
  }

template<typename T> static NpArr genuine_fht_internal(const CNpArr &in,
  const OptAxes &axes_, int inorm, const OptNpArr &out_, size_t nthreads)
  {
  auto axes = makeaxes(in, axes_);
  auto ain = to_cfmav<T>(in, "a");
  auto [out, aout] = get_OptNpArr_and_vfmav<T>(out_, ain.shape(), "out");
  {
  py::gil_scoped_release release;
  T fct = norm_fct<T>(inorm, ain.shape(), axes);
  DUCC0_NAMESPACE::r2r_genuine_fht(ain, aout, axes, fct, nthreads);
  }
  return out;
  }

NpArr genuine_fht(const CNpArr &in, const OptAxes &axes_,
  int inorm, const OptNpArr &out_, size_t nthreads)
  {
  DISPATCH(in, f64, f32, flong, genuine_fht_internal, (in, axes_, inorm,
    out_, nthreads))
  }

// Export good_size in raw C-API to reduce overhead (~4x faster)
PyObject * good_size(PyObject * /*self*/, PyObject * args)
  {
  Py_ssize_t n_ = -1;
  int real = false;
  if (!PyArg_ParseTuple(args, "n|p:good_size", &n_, &real))
    return nullptr;

  if (n_<0)
    {
    PyErr_SetString(PyExc_ValueError, "Target length must be positive");
    return nullptr;
    }
  if ((n_-1) > static_cast<Py_ssize_t>(numeric_limits<size_t>::max() / 11))
    {
    PyErr_Format(PyExc_ValueError,
                 "Target length is too large to perform an FFT: %zi", n_);
    return nullptr;
    }
  const auto n = static_cast<size_t>(n_);
  using namespace DUCC0_NAMESPACE::detail_fft;
  return PyLong_FromSize_t(
    real ? util1d::good_size_real(n) : util1d::good_size_cmplx(n));
  }

template<typename T> static NpArr windowed_spectrum_internal(const CNpArr &in,
  const CNpArr &window, size_t hop, bool power, const OptNpArr &out_, size_t nthreads)
  {
  auto a = to_cmav<T,1>(in, "a");
  auto w = to_cmav<T,1>(window, "window");
  auto count = detail_fft::window_count<T>(a.size(), w.size(), hop);
  auto [out, res] = get_OptNpArr_and_vmav<T,2>(out_, {count,w.size()/2+1}, "out");
  {
  py::gil_scoped_release release;
  DUCC0_NAMESPACE::windowed_spectrum(a, w, hop, res, power, nthreads);
  }
  return out;
  }

NpArr windowed_spectrum(const CNpArr &in, const CNpArr &window, size_t hop,
  bool power, const OptNpArr &out, size_t nthreads)
  {
  DISPATCH(in, f64, f32, flong, windowed_spectrum_internal,
    (in, window, hop, power, out, nthreads))
  }

class PyPowerFilterBank
  {
  private:
    unique_ptr<PowerFilterBank<float>> single;
    unique_ptr<PowerFilterBank<double>> dbl;
    unique_ptr<PowerFilterBank<ldbl_t>> extended;

    template<typename T> static auto make_bank(const CNpArr &filters)
      {
      auto bank=to_cmav<T,2>(filters, "filters");
      py::gil_scoped_release release;
      return make_unique<PowerFilterBank<T>>(bank);
      }

    template<typename T> static NpArr apply_impl(const PowerFilterBank<T> &bank,
      const CNpArr &in, const CNpArr &window, size_t hop, double log_floor,
      const OptNpArr &out_, size_t nthreads)
      {
      auto w=to_cmav<T,1>(window, "window");
      MR_assert(bank.nbins()==w.size()/2+1, "bad filter shape");
      if (in.ndim()==2)
        {
        auto a=to_cmav<T,2>(in, "a");
        auto count=detail_fft::window_count<T>(a.shape(1), w.size(), hop);
        auto nc=a.shape(0);
        MR_assert(nc>0, "need at least one channel");
        MR_assert(count<=size_t(PTRDIFF_MAX)/sizeof(T)/bank.nbands()/nc, "output too large");
        auto [out, res]=get_OptNpArr_and_vmav<T,3>(out_, {nc,count,bank.nbands()}, "out");
        {
        py::gil_scoped_release release;
        bank.apply(a, w, hop, res, log_floor, nthreads);
        }
        return out;
        }
      auto a=to_cmav<T,1>(in, "a");
      auto count=detail_fft::window_count<T>(a.size(), w.size(), hop);
      MR_assert(count<=size_t(PTRDIFF_MAX)/sizeof(T)/bank.nbands(), "output too large");
      auto [out, res]=get_OptNpArr_and_vmav<T,2>(out_, {count,bank.nbands()}, "out");
      {
      py::gil_scoped_release release;
      bank.apply(a, w, hop, res, log_floor, nthreads);
      }
      return out;
      }

  public:
    explicit PyPowerFilterBank(const CNpArr &filters)
      {
      if (isPyarr<float>(filters)) single=make_bank<float>(filters);
      else if (isPyarr<double>(filters)) dbl=make_bank<double>(filters);
      else if (isPyarr<ldbl_t>(filters)) extended=make_bank<ldbl_t>(filters);
      else throw runtime_error("unsupported filter type");
      }

    NpArr apply(const CNpArr &a, const CNpArr &window, size_t hop, double log_floor,
      const OptNpArr &out, size_t nthreads) const
      {
      if (single) return apply_impl(*single, a, window, hop, log_floor, out, nthreads);
      if (dbl) return apply_impl(*dbl, a, window, hop, log_floor, out, nthreads);
      return apply_impl(*extended, a, window, hop, log_floor, out, nthreads);
      }
  };

// Check nonfinite parameters even when compiled with fast-math.
static bool rolling_finite(double value)
  {
  if constexpr (sizeof(double)==sizeof(uint64_t) && numeric_limits<double>::is_iec559)
    {
    uint64_t bits;
    memcpy(&bits, &value, sizeof(bits));
    const volatile uint64_t raw_bits=bits;
    return ((raw_bits>>52)&0x7ff)!=0x7ff;
    }
  else return abs(value)<=numeric_limits<double>::max();
  }

template<typename T> static CNpArr rolling_array(const py::object &obj, const char *error)
  {
#ifdef DUCC0_USE_NANOBIND
  CNpArr arr;
  if (!py::try_cast(obj, arr, false))
    throw py::type_error(error);
#else
  if (!py::isinstance<CNpArr>(obj))
    throw py::type_error(error);
  auto arr=py::cast<CNpArr>(obj);
#endif
  if (!isPyarr<T>(arr))
    throw py::type_error(error);
  return arr;
  }

template<typename T, size_t ndim>
using RollingOutput=optional<pair<py::object,vmav<T,ndim>>>;

template<typename T, size_t ndim>
static RollingOutput<T,ndim> rolling_output(const py::object &out,
  const array<size_t,ndim> &shape, const void *input, size_t input_bytes)
  {
  if (out.is_none()) return nullopt;
  auto arr=rolling_array<T>(out, "out must have the expected dtype");
  if (size_t(arr.ndim())!=ndim)
    throw invalid_argument("out has the wrong shape");
  for (size_t i=0; i<ndim; ++i)
    if (size_t(arr.shape(i))!=shape[i])
      throw invalid_argument("out has the wrong shape");
  auto view=to_cmav<T,ndim>(arr, "out");
  if (!view.contiguous() || reinterpret_cast<uintptr_t>(view.data())%alignof(T))
    throw invalid_argument("out must be C-contiguous and aligned");
#ifdef DUCC0_USE_NANOBIND
  NpArr writable;
  if (!py::try_cast(out, writable, false))
    throw invalid_argument("out must be writable");
#else
  if (!arr.writeable())
    throw invalid_argument("out must be writable");
  auto &writable=arr;
#endif
  auto src=reinterpret_cast<uintptr_t>(input), dst=reinterpret_cast<uintptr_t>(view.data());
  if ((src<=dst) ? dst-src<input_bytes : src-dst<view.size()*sizeof(T))
    throw invalid_argument("out overlaps the input");
  return make_pair(out, to_vmav<T,ndim>(writable, "out"));
  }

// Materialize a new result only after the FFT has released its work buffers.
template<typename T, size_t ndim>
static const vmav<T,ndim> &rolling_destination(RollingOutput<T,ndim> &output,
  const array<size_t,ndim> &shape)
  {
  if (!output)
    {
    py::gil_scoped_acquire acquire;
#ifdef DUCC0_USE_NANOBIND
    auto [arr, view]=make_Pyarr_and_vmav<T,ndim>(shape_t(shape.begin(), shape.end()));
    output.emplace(py::cast(arr), view);
#else
    NpArrT<T> arr(shape);
    vmav<T,ndim> view(arr.mutable_data(), shape);
    output.emplace(py::object(std::move(arr)), view);
#endif
    }
  return output->second;
  }

class RollingContext
  {
  private:
    atomic<bool> busy{false};
    struct Mutation
      {
      atomic<bool> &busy;
      explicit Mutation(atomic<bool> &flag): busy(flag)
        {
        if (busy.exchange(true))
          throw runtime_error("rolling feature is already in use");
        }
      ~Mutation() { busy.store(false); }
      };

    bool valid=false;
    size_t start=0;
    void discard() { valid=false; start=0; }

  protected:
    const size_t hop, nframes, shift, nthreads, samples;

    static size_t span(const CNpArr &w, size_t hop, size_t nframes, size_t shift)
      {
      if (w.ndim()!=1 || w.shape(0)==0)
        throw invalid_argument("window must be a nonempty one-dimensional array");
      if (!hop || !nframes || !shift)
        throw invalid_argument("hop, nframes and shift must be positive");
      if (!isPyarr<float>(w) && !isPyarr<double>(w))
        throw py::type_error("window must use float32 or float64");
      const size_t n=w.shape(0);
      const auto limit=size_t(PTRDIFF_MAX)/(isPyarr<float>(w) ? sizeof(float) : sizeof(double));
      if (n>limit || nframes-1>(limit-n)/hop)
        throw invalid_argument("rolling context is too large");
      return n+(nframes-1)*hop;
      }

    RollingContext(const CNpArr &w, size_t hop_, size_t nframes_,
      size_t shift_, size_t nthreads_)
      : hop(hop_), nframes(nframes_), shift(shift_), nthreads(nthreads_),
        samples(span(w, hop, nframes, shift)) {}

    template<typename Func> py::object transaction(const Func &run)
      {
      Mutation guard(busy);
      try
        {
        auto result=run();
        valid=true;
        return result;
        }
      catch (...)
        {
        discard();
        throw;
        }
      }

    template<typename T> cmav<T,1> context(const py::object &obj, CNpArr &owner) const
      {
      owner=rolling_array<T>(obj, "context and window dtypes must match");
      constexpr auto error="expected a contiguous context of context_samples samples";
      if (owner.ndim()!=1 || size_t(owner.shape(0))!=samples)
        throw invalid_argument(error);
      auto view=to_cmav<T,1>(owner, "a");
      if (!view.contiguous())
        throw invalid_argument(error);
      if (reinterpret_cast<uintptr_t>(view.data())%alignof(T))
        throw invalid_argument("context must be aligned");
      return view;
      }

    template<typename T, typename Input, typename Compute>
    size_t advance(const vmav<T,2> &history, const vmav<T,2> &scratch,
      const cmav<Input,1> &in, const Compute &compute)
      {
      const auto cols=history.shape(1);
      if (!valid || shift>=nframes)
        {
        compute(in, history);
        start=0;
        return start;
        }
      const auto offset=(nframes-shift)*hop, tail=nframes-start;
      cmav<Input,1> entering(in.data()+offset, {samples-offset});
      if (shift<=tail)
        compute(entering, vmav<T,2>(history.data()+start*cols, {shift,cols}));
      else
        {
        compute(entering, scratch);
        copy_n(scratch.data(), tail*cols, history.data()+start*cols);
        copy_n(scratch.data()+tail*cols, (shift-tail)*cols, history.data());
        }
      start=(shift<tail) ? start+shift : shift-tail;
      return start;
      }

    template<typename T> vmav<T,2> make_history(size_t cols) const
      {
      if (cols==0 || nframes>size_t(PTRDIFF_MAX)/sizeof(T)/cols)
        throw invalid_argument("rolling history is too large or empty");
      return vmav<T,2>({nframes,cols}, UNINITIALIZED);
      }

    template<typename T> vmav<T,2> make_scratch(size_t cols) const
      {
      const auto rows=(shift<nframes && nframes%shift) ? shift : 0;
      return vmav<T,2>({rows,cols}, UNINITIALIZED);
      }

  public:
    size_t context_samples() const { return samples; }
    void reset()
      {
      Mutation guard(busy);
      discard();
      }
  };

template<typename T> static cmav<T,1> rolling_window(const CNpArr &arr)
  {
  auto w=to_cmav<T,1>(arr, "window");
  if (reinterpret_cast<uintptr_t>(w.data())%alignof(T))
    throw invalid_argument("window must be aligned");
  return w;
  }

class PyRollingLogMel : public RollingContext
  {
  private:
    template<typename T> struct State
      {
      vmav<T,1> window;
      PowerFilterBank<T> bank;
      vmav<T,2> history, scratch;
      };

    unique_ptr<State<float>> single;
    unique_ptr<State<double>> dbl;
    const double log_floor;
    const optional<double> top_db;

    template<typename T> auto make_state(const CNpArr &w, const CNpArr &f) const
      {
      if (!isPyarr<T>(f))
        throw py::type_error("filters and window dtypes must match");
      auto source=rolling_window<T>(w);
      const auto n=source.size();
      if (f.ndim()!=2 || size_t(f.shape(0))!=n/2+1 || f.shape(1)==0)
        throw invalid_argument("filters must have one row per one-sided FFT bin and at least one band");
      if (log_floor>numeric_limits<T>::max() || T(log_floor)<=0)
        throw invalid_argument("log_floor must be representable in the window dtype");
      detail_fft::window_count<T>(samples, n, hop);
      vmav<T,1> window({n}, UNINITIALIZED);
      for (size_t i=0; i<n; ++i) window(i)=source(i);
      auto filters=to_cmav<T,2>(f, "filters");
      py::gil_scoped_release release;
      auto history=make_history<T>(filters.shape(1));
      auto scratch=make_scratch<T>(filters.shape(1));
      return make_unique<State<T>>(State<T>{std::move(window), PowerFilterBank<T>(filters),
        std::move(history), std::move(scratch)});
      }

    template<typename T, typename Transform>
    void pool_wide(const vmav<T,2> &history, T *dest, size_t &row,
      size_t pool_size, const Transform &transform) const
      {
      using Acc=conditional_t<is_same_v<T,float>,double,long double>;
      constexpr size_t width=32;
      const auto cols=history.shape(1);
      const Acc scale=Acc(1)/Acc(pool_size);
      // Each band tile starts at the same ring row and walks the group in order.
      for (size_t begin=0; begin<cols; begin+=width)
        {
        const auto count=min(width, cols-begin);
        array<Acc,width> sums{};
        auto current=row;
        for (size_t frame=0; frame<pool_size; ++frame)
          {
          auto src=history.data()+current*cols+begin;
          for (size_t k=0; k<count; ++k)
            sums[k]+=transform(src[k]);
          if (++current==nframes) current=0;
          }
        for (size_t k=0; k<count; ++k)
          dest[begin+k]=T(sums[k]*scale);
        }
      const auto tail=nframes-row;  // Advance the ring cursor once per group.
      row=pool_size<tail ? row+pool_size : pool_size-tail;
      }

    template<typename T, typename Transform>
    void pool_history(const vmav<T,2> &history, const vmav<T,2> &dst,
      size_t row, size_t pool_size, const Transform &transform) const
      {
      const auto cols=history.shape(1);
      if (pool_size>32)  // Limit rounding error for long groups.
        {
        for (size_t group=0; group<dst.shape(0); ++group)
          pool_wide(history, dst.data()+group*cols, row, pool_size, transform);
        return;
        }
      const T scale=T(1)/T(pool_size);
      for (size_t group=0; group<dst.shape(0); ++group)
        {
        auto dest=dst.data()+group*cols;
        fill_n(dest, cols, T(0));
        for (size_t frame=0; frame<pool_size; ++frame)
          {
          auto src=history.data()+row*cols;
          for (size_t k=0; k<cols; ++k)
            dest[k]+=transform(src[k]);
          if (++row==nframes) row=0;
          }
        for (size_t k=0; k<cols; ++k)
          dest[k]*=scale;
        }
      }
    // Keep the ring in raw log units so the peak can expire when a frame leaves.
    template<typename T> py::object run(const State<T> &state, const py::object &a,
      size_t pool_size, const py::object &out)
      {
      CNpArr owner;
      const auto clip=context<T>(a, owner);
      const auto &history=state.history;
      const auto cols=history.shape(1);
      const array<size_t,2> shape{nframes/pool_size,cols};
      auto output=rolling_output<T,2>(out, shape, clip.data(), clip.size()*sizeof(T));
      {
      py::gil_scoped_release release;
      const auto start=advance(history, state.scratch, clip, [&](const auto &input, const auto &rows)
        { state.bank.apply(input, state.window, hop, rows, log_floor, nthreads); });
      const auto &dst=rolling_destination(output, shape);
      const auto first=(nframes-start)*cols;  // Values from the oldest frame to wraparound.
      if (!top_db)
        {
        if (pool_size==1)
          {
          copy_n(history.data()+start*cols, first, dst.data());
          copy_n(history.data(), start*cols, dst.data()+first);
          }
        else pool_history(history, dst, start, pool_size, [](T x) { return x; });
        }
      else
        {
        const T peak=*max_element(history.data(), history.data()+history.size());
        const T floor=-T(min(*top_db*(log(10.)/10.), double(numeric_limits<T>::max())));
        auto clip_log=[=](T x) { return max(x-peak, floor); };
        if (pool_size==1)
          {
          auto write=[&](const T *src, T *dest, size_t length)
            {
            for (size_t i=0; i<length; ++i)
              dest[i]=clip_log(src[i]);
            };
          write(history.data()+start*cols, dst.data(), first);
          write(history.data(), dst.data()+first, start*cols);
          }
        else pool_history(history, dst, start, pool_size, clip_log);
        }
      }
      return std::move(output->first);
      }

  public:
    PyRollingLogMel(const CNpArr &window, size_t hop, const CNpArr &filters,
      size_t nframes, size_t shift, double log_floor_, optional<double> top_db_,
      size_t nthreads)
      : RollingContext(window, hop, nframes, shift, nthreads),
        log_floor(log_floor_), top_db(top_db_)
      {
      if (!rolling_finite(log_floor) || log_floor<=0)
        throw invalid_argument("log_floor must be finite and positive");
      if (top_db && (!rolling_finite(*top_db) || *top_db<=0))
        throw invalid_argument("top_db must be finite and positive");
      if (isPyarr<float>(window)) single=make_state<float>(window, filters);
      else dbl=make_state<double>(window, filters);
      }

    py::object update(const py::object &a, const py::object &out)
      { return transaction([&] { return single ? run(*single,a,1,out) : run(*dbl,a,1,out); }); }

    py::object update_pooled(const py::object &a, const py::object &pool_size,
      const py::object &out)
      {
      return transaction([&]
        {
#ifdef DUCC0_USE_NANOBIND
        using PythonError=py::python_error;
#else
        using PythonError=py::error_already_set;
#endif
        auto index=PyNumber_Index(pool_size.ptr());
        if (!index) throw PythonError();
        auto count=PyLong_AsSsize_t(index);
        Py_DECREF(index);
        if (count==-1 && PyErr_Occurred()) throw PythonError();
        if (count<=0 || nframes%size_t(count)!=0)
          throw invalid_argument("pool_size must be positive and divide nframes");
        const auto size=size_t(count);
        return single ? run(*single,a,size,out) : run(*dbl,a,size,out);
        });
      }
  };

class PyRollingWelch : public RollingContext
  {
  private:
    const bool single;
    vmav<double,1> window;
    vmav<double,2> history, scratch;

    template<typename T> void normalize(const CNpArr &arr, double fs)
      {
      auto w=rolling_window<T>(arr);
      window.assign(vmav<double,1>({w.size()}, UNINITIALIZED));
      double peak=0;
      for (size_t i=0; i<w.size(); ++i)
        {
        const double x=w(i);
        if (!rolling_finite(x))
          throw invalid_argument("window must have finite and positive energy");
        peak=max(peak,abs(x));
        }
      if (peak<=0)
        throw invalid_argument("window must have finite and positive energy");
      double energy=0;
      for (size_t i=0; i<w.size(); ++i)
        {
        const auto x=double(w(i))/peak;
        window(i)=x;
        energy+=x*x;
        }
      const auto scale=1./sqrt(energy)/sqrt(double(nframes))/sqrt(fs);
      for (size_t i=0; i<w.size(); ++i)
        window(i)*=scale;
      }

    template<typename T> py::object run(const py::object &a, const py::object &out)
      {
      CNpArr owner;
      const auto clip=context<T>(a, owner);
      const auto bins=history.shape(1);
      const array<size_t,1> shape{bins};
      auto output=rolling_output<double,1>(out, shape, clip.data(), clip.size()*sizeof(T));
      {
      py::gil_scoped_release release;
      advance(history, scratch, clip, [&](const auto &input, const auto &rows)
        {
        if constexpr (is_same_v<T,double>)
          DUCC0_NAMESPACE::windowed_spectrum<double>(input, window, hop, rows, true, nthreads);
        else
          {
          vmav<double,1> converted({input.size()}, UNINITIALIZED);
          copy_n(input.data(), input.size(), converted.data());
          DUCC0_NAMESPACE::windowed_spectrum<double>(converted, window, hop, rows, true, nthreads);
          }
        });
      const auto &dst=rolling_destination(output, shape);
      fill_n(dst.data(), bins, 0.);
      // Summing current rows avoids cancellation when a loud frame expires.
      for (size_t i=0; i<nframes; ++i)
        for (size_t k=0; k<bins; ++k)
          dst(k)+=history(i,k);
      for (size_t k=1; k<=(window.size()-1)/2; ++k)
        dst(k)*=2.;
      }
      return std::move(output->first);
      }

  public:
    PyRollingWelch(const CNpArr &w, size_t hop, double fs,
      size_t nframes, size_t shift, size_t nthreads)
      : RollingContext(w, hop, nframes, shift, nthreads), single(isPyarr<float>(w))
      {
      if (!rolling_finite(fs) || fs<=0)
        throw invalid_argument("fs must be finite and positive");
      if (samples>size_t(PTRDIFF_MAX)/sizeof(double))
        throw invalid_argument("rolling context is too large");
      const auto bins=size_t(w.shape(0))/2+1;
      history.assign(make_history<double>(bins));
      scratch.assign(make_scratch<double>(bins));
      if (single) normalize<float>(w, fs);
      else normalize<double>(w, fs);
      }

    py::object update(const py::object &a, const py::object &out)
      { return transaction([&] { return single ? run<float>(a,out) : run<double>(a,out); }); }
  };

template<typename T> static NpArr welch_density_internal(const CNpArr &in,
  const CNpArr &window, size_t hop, double fs, bool detrend,
  const OptNpArr &out_, size_t nthreads)
  {
  auto w = to_cmav<T,1>(window, "window");
  if (in.ndim()==2)
    {
    auto a=to_cmav<T,2>(in, "a");
    auto nc=a.shape(0), bins=w.size()/2+1;
    MR_assert(nc>0, "need at least one channel");
    MR_assert(detail_fft::window_count<T>(a.shape(1), w.size(), hop)>0,
      "need at least one complete frame");
    MR_assert(nc<=size_t(PTRDIFF_MAX)/sizeof(T)/bins, "output too large");
    auto [out, res]=get_OptNpArr_and_vmav<T,2>(out_, {nc,bins}, "out");
    {
    py::gil_scoped_release release;
    DUCC0_NAMESPACE::welch_density(a, w, hop, fs, res, detrend, nthreads);
    }
    return out;
    }
  auto a = to_cmav<T,1>(in, "a");
  MR_assert(detail_fft::window_count<T>(a.size(), w.size(), hop)>0,
    "need at least one complete frame");
  auto [out, res] = get_OptNpArr_and_vmav<T,1>(out_, {w.size()/2+1}, "out");
  {
  py::gil_scoped_release release;
  DUCC0_NAMESPACE::welch_density(a, w, hop, fs, res, detrend, nthreads);
  }
  return out;
  }

NpArr welch_density(const CNpArr &in, const CNpArr &window, size_t hop,
  double fs, bool detrend, const OptNpArr &out, size_t nthreads)
  {
  DISPATCH(in, f64, f32, flong, welch_density_internal,
    (in, window, hop, fs, detrend, out, nthreads))
  }

template<typename T> static NpArr convolve_axis_internal(const CNpArr &in_,
  NpArr &out_, size_t axis, const CNpArr &kernel_, size_t nthreads)
  {
  auto in = to_cfmav<T>(in_, "in");
  auto out = to_vfmav<T>(out_, "out");
  auto kernel = to_cmav<T,1>(kernel_, "kernel");
  {
  py::gil_scoped_release release;
  DUCC0_NAMESPACE::convolve_axis(in, out, axis, kernel, nthreads);
  }
  return out_;
  }

template<typename T> static NpArr convolve_axis_internal_c(const CNpArr &in_,
  NpArr &out_, size_t axis, const CNpArr &kernel_, size_t nthreads)
  {
  return convolve_axis_internal<complex<T>>(in_, out_, axis, kernel_, nthreads);
  }

NpArr convolve_axis(const CNpArr &in, NpArr &out, size_t axis,
  const CNpArr &kernel, size_t nthreads)
  {
  if (isPyarr<c64>(in)||isPyarr<c128>(in)||isPyarr<clong>(in))
    DISPATCH(in, c128, c64, clong, convolve_axis_internal_c, (in, out, axis,
      kernel, nthreads))
  else
    DISPATCH(in, f64, f32, flong, convolve_axis_internal, (in, out, axis,
      kernel, nthreads))
  }

const char *fft_DS = R"""(Fast Fourier, sine/cosine, and Hartley transforms.

This module supports
 - single, double, and long double precision
 - complex and real-valued transforms
 - multi-dimensional transforms

For two- and higher-dimensional transforms the code will use SSE2 and AVX
vector instructions for faster execution if these are supported by the CPU and
were enabled during compilation.

Constraints on array dimensions:
 - transforms on zero-dimensional arrays ("array scalars") are rejected.
 - array axes over which a transform is carried out must at least have
   length 1; other axes may have length 0.
)""";

const char *c2c_DS = R"""(Performs a complex FFT.

Parameters
----------
a : numpy.ndarray (any complex or real type)
    The input data. If its type is real, a more efficient real-to-complex
    transform will be used.
axes : list of integers
    The axes along which the FFT is carried out (first axis has number 0).
    If not set, all axes will be transformed.
forward : bool
    If `True`, a negative sign is used in the exponent, else a positive one.
inorm : int
    Normalization type
      | 0 : no normalization
      | 1 : divide by sqrt(N)
      | 2 : divide by N

    where N is the product of the lengths of the transformed axes.
out : numpy.ndarray (same shape as `a`, complex type with same accuracy as `a`)
    May be identical to `a`, but if it isn't, it must not overlap with `a`.
    If None, a new array is allocated to store the output.
nthreads : int
    Number of threads to use. If 0, use the system default (typically the number
    of hardware threads on the compute node).

Returns
-------
numpy.ndarray (same shape as `a`, complex type with same accuracy as `a`)
    The transformed data.

Notes
-----

For one-dimensional arrays of length :math:`N`, this function computes:
:math:`\forall\ k = 0 \dots n-1`

.. math::
    Y_k = \frac{1}{\sqrt{n}^{\textrm{inorm}}} \sum_{j=0}^{n-1}  X_j  e^{s 2\pi i \frac{j k}{N}}

where

.. math::
    s = \left\{
    \begin{align}
    -1 & \quad \text{if forward} \\
    +1 & \quad \text{else}
    \end{align}
    \right.

For multi-dimensional arrays, the function computes one-dimensional transforms
on each of the specified axes sequentially. For instance, for a two-dimensional
array :math:`X` of shape :math:`(N,M)` (with ``axes=(0,1)``), this function
computes the two-dimensional array of the same shape :math:`Z` as:

.. math::
    Y_{k,p} = \frac{1}{\sqrt{N}^{\textrm{inorm}}} \sum_{j=0}^{N-1} X_{j,p} e^{s 2\pi i \frac{j k}{N}} \\
    Z_{k,q} = \frac{1}{\sqrt{M}^{\textrm{inorm}}} \sum_{p=0}^{M-1} Y_{k,p} e^{s 2\pi i \frac{p q}{M}}
)""";

const char *r2c_DS = R"""(Performs an FFT whose input is strictly real.

Parameters
----------
a : numpy.ndarray (any real type)
    The input data
axes : list of integers
    The axes along which the FFT is carried out.
    If not set, this is assumed to be `list(range(a.ndim))`.
    The real-to-complex transform will be executed along `axes[-1]`,
    and will be executed first.
forward : bool
    If `True`, a negative sign is used in the exponent, else a positive one.
inorm : int
    Normalization type
      | 0 : no normalization
      | 1 : divide by sqrt(N)
      | 2 : divide by N

    where N is the product of the lengths of the transformed input axes.
out : numpy.ndarray (complex type with same accuracy as `a`)
    For the required shape, see the `Returns` section.
    Must not overlap with `a`.
    If None, a new array is allocated to store the output.
nthreads : int
    Number of threads to use. If 0, use the system default (typically the number
    of hardware threads on the compute node).

Returns
-------
numpy.ndarray (complex type with same accuracy as `a`)
    The transformed data. The shape is identical to that of the input array,
    except for `axes[-1]`. If the length of that axis was n on input,
    it is n//2+1 on output.

Notes
-----
Mathematically this function performs exactly the same operations as
:func:`c2c`, but since the resulting array has Hermitian symmetry, the output
array will be cut from ``n`` entries to ``n//2+1`` entries along ``axes[-1]``.
)""";

const char *c2r_DS = R"""(Performs an FFT whose output is strictly real.

Parameters
----------
a : numpy.ndarray (any complex type)
    The input data
axes : list of integers
    The axes along which the FFT is carried out.
    If not set, this is assumed to be `list(range(a.ndim))`.
    The complex-to-real transform will be executed along `axes[-1]`,
    and will be executed last.
lastsize : the output size of the last axis to be transformed.
    If the corresponding input axis has size n, this can be 2*n-2 or 2*n-1.
forward : bool
    If `True`, a negative sign is used in the exponent, else a positive one.
inorm : int
    Normalization type
      | 0 : no normalization
      | 1 : divide by sqrt(N)
      | 2 : divide by N

    where N is the product of the lengths of the transformed output axes.
out : numpy.ndarray (real type with same accuracy as `a`)
    For the required shape, see the `Returns` section.
    Must not overlap with `a`.
    If None, a new array is allocated to store the output.
nthreads : int
    Number of threads to use. If 0, use the system default (typically the number
    of hardware threads on the compute node).
allow_overwriting_input : bool
    If `True`, the input array may be overwritten with some intermediate data.
    This can avoid allocating temporary variables and improve performance.

Returns
-------
numpy.ndarray (real type with same accuracy as `a`)
    The transformed data. The shape is identical to that of the input array,
    except for `axes[-1]`, which has now `lastsize` entries.
)""";

const char *r2r_fftpack_DS = R"""(Performs a real-valued FFT using FFTPACK's halfcomplex storage scheme.

Parameters
----------
a : numpy.ndarray (any real type)
    The input data
axes : list of integers
    The axes along which the FFT is carried out.
    If not set, this is assumed to be `list(range(a.ndim))`.
    Axes will be transformed in the specified order.
real2hermitian : bool
    if True, the input is purely real and the output will have Hermitian
    symmetry and be stored in FFTPACK's halfcomplex ordering, otherwise the
    opposite.
forward : bool
    If `True`, a negative sign is used in the exponent, else a positive one.
inorm : int
    Normalization type
      | 0 : no normalization
      | 1 : divide by sqrt(N)
      | 2 : divide by N

    where N is the length of `axis`.
out : numpy.ndarray (same shape and data type as `a`)
    May be identical to `a`, but if it isn't, it must not overlap with `a`.
    If None, a new array is allocated to store the output.
nthreads : int
    Number of threads to use. If 0, use the system default (typically the number
    of hardware threads on the compute node).

Returns
-------
numpy.ndarray (same shape and data type as `a`)
    The transformed data. The shape is identical to that of the input array.
)""";

const char *r2r_fftw_DS = R"""(Performs a real-valued FFT using FFTW's halfcomplex storage scheme.

Parameters
----------
a : numpy.ndarray (any real type)
    The input data
axes : list of integers
    The axes along which the FFT is carried out.
    If not set, this is assumed to be `list(range(a.ndim))`.
    Axes will be transformed in the specified order.
forward : bool
    If `True`, a negative sign is used in the exponent, else a positive one.
inorm : int
    Normalization type
      | 0 : no normalization
      | 1 : divide by sqrt(N)
      | 2 : divide by N

    where N is the length of `axis`.
out : numpy.ndarray (same shape and data type as `a`)
    May be identical to `a`, but if it isn't, it must not overlap with `a`.
    If None, a new array is allocated to store the output.
nthreads : int
    Number of threads to use. If 0, use the system default (typically the number
    of hardware threads on the compute node).

Returns
-------
numpy.ndarray (same shape and data type as `a`)
    The transformed data. The shape is identical to that of the input array.
)""";

const char *separable_hartley_DS = R"""(
Notes
-----
This function uses a nonstandard Hartley convention and is deprecated.
Do not use in newly written code!
)""";

const char *genuine_hartley_DS = R"""(
Notes
-----
This function uses a nonstandard Hartley convention and is deprecated.
Do not use in newly written code!
)""";

const char *separable_fht_DS = R"""(Performs a separable Hartley transform.
For every requested axis, a 1D forward Fourier transform is carried out, and
the intermediate result is its real part minus its imaginary part.
Then the next axis is processed.

Parameters
----------
a : numpy.ndarray (any real type)
    The input data
axes : list of integers
    The axes along which the transform is carried out.
    If not set, this is assumed to be `list(range(a.ndim))`.
    Axes will be transformed in the specified order.
inorm : int
    Normalization type
      | 0 : no normalization
      | 1 : divide by sqrt(N)
      | 2 : divide by N

    where N is the product of the lengths of the transformed axes.
out : numpy.ndarray (same shape and data type as `a`)
    May be identical to `a`, but if it isn't, it must not overlap with `a`.
    If None, a new array is allocated to store the output.
nthreads : int
    Number of threads to use. If 0, use the system default (typically the number
    of hardware threads on the compute node).

Returns
-------
numpy.ndarray (same shape and data type as `a`)
    The transformed data
)""";

const char *genuine_fht_DS = R"""(Performs a full Hartley transform.
A full forward Fourier transform is carried out over the requested axes, and the
real part minus the imaginary part of the result is stored in the output
array. For a single transformed axis, this is identical to `separable_fht`,
but when transforming multiple axes, the results are different.

Parameters
----------
a : numpy.ndarray (any real type)
    The input data
axes : list of integers
    The axes along which the transform is carried out.
    If not set, all axes will be transformed.
inorm : int
    Normalization type
      | 0 : no normalization
      | 1 : divide by sqrt(N)
      | 2 : divide by N

    where N is the product of the lengths of the transformed axes.
out : numpy.ndarray (same shape and data type as `a`)
    May be identical to `a`, but if it isn't, it must not overlap with `a`.
    If None, a new array is allocated to store the output.
nthreads : int
    Number of threads to use. If 0, use the system default (typically the number
    of hardware threads on the compute node).

Returns
-------
numpy.ndarray (same shape and data type as `a`)
    The transformed data

Notes
-----
Mathematically this function performs exactly the same operations as
:func:`c2c` (with ``forward=True``), but returns a real-valued array containing
:math:`\Re(a)-\Im(a)`, where :math:`a` is the :func:`c2c` output.
)""";

const char *dct_DS = R"""(Performs a discrete cosine transform.

Parameters
----------
a : numpy.ndarray (any real type)
    The input data
type : integer
    the type of DCT. Must be in [1; 4].
axes : list of integers
    The axes along which the transform is carried out.
    If not set, this is assumed to be `list(range(a.ndim))`.
    Axes will be transformed in the specified order.
inorm : integer
    the normalization type
      | 0 : no normalization
      | 1 : make transform orthogonal and divide by sqrt(N)
      | 2 : divide by N

    where N is the product of n_i for every transformed axis i.
    n_i is 2*(<axis_length>-1 for type 1 and 2*<axis length>
    for types 2, 3, 4.
    Making the transform orthogonal involves the following additional steps
    for every 1D sub-transform:

    Type 1
      multiply first and last input value by sqrt(2);
      divide first and last output value by sqrt(2)
    Type 2
      divide first output value by sqrt(2)
    Type 3
      multiply first input value by sqrt(2)
    Type 4
      nothing

out : numpy.ndarray (same shape and data type as `a`)
    May be identical to `a`, but if it isn't, it must not overlap with `a`.
    If None, a new array is allocated to store the output.
nthreads : int
    Number of threads to use. If 0, use the system default (typically the number
    of hardware threads on the compute node).

Returns
-------
numpy.ndarray (same shape and data type as `a`)
    The transformed data
)""";

const char *dst_DS = R"""(Performs a discrete sine transform.

Parameters
----------
a : numpy.ndarray (any real type)
    The input data
type : integer
    the type of DST. Must be in [1; 4].
axes : list of integers
    The axes along which the transform is carried out.
    If not set, this is assumed to be `list(range(a.ndim))`.
    Axes will be transformed in the specified order.
inorm : int
    Normalization type
      | 0 : no normalization
      | 1 : make transform orthogonal and divide by sqrt(N)
      | 2 : divide by N

    where N is the product of n_i for every transformed axis i.
    n_i is 2*(<axis_length>+1 for type 1 and 2*<axis length>
    for types 2, 3, 4.
    Making the transform orthogonal involves the following additional steps
    for every 1D sub-transform:

    Type 1
      nothing
    Type 2
      divide last output value by sqrt(2)
    Type 3
      multiply last input value by sqrt(2)
    Type 4
      nothing

out : numpy.ndarray (same shape and data type as `a`)
    May be identical to `a`, but if it isn't, it must not overlap with `a`.
    If None, a new array is allocated to store the output.
nthreads : int
    Number of threads to use. If 0, use the system default (typically the number
    of hardware threads on the compute node).

Returns
-------
numpy.ndarray (same shape and data type as `a`)
    The transformed data
)""";

const char *power_filter_apply_DS = R"""(Project complete frames directly onto a power filter bank.

a is a real array of shape (samples,) or (channels, samples), with at least
one channel. window is one-dimensional. hop is the
positive number of samples between frame starts. The bank must have len(window)//2+1 rows.
All arrays must have the same dtype as the filters. With log_floor=0, the result equals
windowed_spectrum(a, window, hop, power=True) @ filters, up to rounding.
A positive log_floor applies log(max(energy, log_floor)) elementwise.

Return (frames, bands) or (channels, frames, bands), without bin doubling,
normalization or padding. Each channel is independent. Batched FFTs can
round differently, especially near the log floor. Use float64 for quiet bands.
Optional out must match the result, be writable and C-contiguous
and not overlap the inputs. nthreads=0 uses the system default.
)""";

const char *welch_density_DS = R"""(Estimate one-sided power spectral density by averaging complete frames.

a is a real array of shape (samples,) or (channels, samples), with at least
one channel. window is one-dimensional with the same floating-point dtype.
hop is the positive frame spacing in samples and fs is the positive
sample rate. detrend=True subtracts each frame mean before windowing.
There is no padding. At least one complete frame is required.

Return (bins,) or (channels, bins), with len(window)//2+1 bins per channel,
normalized by fs times the window's squared norm. Interior bins are doubled.
Batched FFTs can round differently. Optional out must match the result, be
writable and C-contiguous and not overlap either input. nthreads=0 uses
the system default. The reduction order can vary with the thread count.
)""";

const char *windowed_spectrum_DS = R"""(Compute one-sided FFT magnitudes or squared magnitudes of real frames.

Parameters
----------
a : one-dimensional numpy.ndarray of real floating-point values
    Input signal. Strided views are supported.
window : one-dimensional numpy.ndarray with the same dtype as `a`
    Nonempty window. Its length N is the transform length.
hop : positive integer
    Distance in samples between the starts of successive frames.
power : bool
    If True, return squared magnitudes instead of magnitudes.
out : numpy.ndarray or None
    Optional writable C-contiguous result. Its memory must be disjoint
    from the spans of both inputs. All arrays must be naturally aligned.
nthreads : int
    Number of threads across frames. Zero selects the system default.

Returns
-------
numpy.ndarray
    An array of shape (max(0, 1 + (len(a)-N)//hop), N//2+1) and the same
    dtype as `a`. Row j contains the magnitudes of the unnormalized real
    FFT of a[j*hop:j*hop+N] * window, squared if requested. Only complete
    frames are included. No padding, centering or bin doubling is applied.
)""";

const char *convolve_axis_DS = R"""(Performs a circular convolution along one axis.

The result is equivalent to

.. code-block:: Python

    import scipy.ndimage
    import scipy.signal
    import scipy.fft
    kernel = scipy.fft.fftshift(kernel)
    tmp = scipy.ndimage.convolve1d(in, kernel, axis, mode='wrap')
    out[()] = scipy.signal.resample(tmp, out.shape[axis], axis=axis)
    return out

Parameters
----------
in : numpy.ndarray (any real or complex type)
    The input data
out : numpy.ndarray (same type as `in`)
    The output data. Must have the same shape as `in` except for the axis
    to be convolved
axis : integer
    The axis along which the convolution is carried out.
kernel : one-dimensional numpy.ndarray (same type as `in`)
    The kernel to be used for convolution
    The length of this array must be equal to in.shape[axis]
nthreads : int
    Number of threads to use. If 0, use the system default (typically the number
    of hardware threads on the compute node).

Returns
-------
numpy.ndarray (identical to `out`)
    The convolved input

Notes
-----
The main purpose of this routine is efficiency: the combination of the above
operations can be carried out more quickly than running the individual
operations in succession.

If `in.shape[axis]!=out.shape[axis]`, the appropriate amount of zero-padding or
truncation will be carried out after the convolution step.

`in` and `out` may overlap in memory. If they do, their first elements must
be at the same memory location, and all their strides must be equal.
)""";

const char * good_size_DS = R"""(Returns a good length to pad an FFT to.

Parameters
----------
n : int
    Minimum transform length
real : bool, optional
    True if either input or output of FFT should be fully real.

Returns
-------
out : int
    A smooth number >= n and < 2*n. Exact values are subject to change,
    because they depend on the relative efficiency of FFT codelets.

)""";

} // unnamed namespace

void add_fft(py::module_ &msup)
  {
  using namespace py::literals;
  auto None = py::none();
  auto m = msup.def_submodule("fft");
  m.doc() = fft_DS;
  m.def("c2c", c2c, c2c_DS, "a"_a, "axes"_a=None, "forward"_a=true,
    "inorm"_a=0, "out"_a=None, "nthreads"_a=1);
  m.def("r2c", r2c, r2c_DS, "a"_a, "axes"_a=None, "forward"_a=true,
    "inorm"_a=0, "out"_a=None, "nthreads"_a=1);
  m.def("c2r", c2r, c2r_DS, "a"_a, "axes"_a=None, "lastsize"_a=0,
    "forward"_a=true, "inorm"_a=0, "out"_a=None, "nthreads"_a=1,
    "allow_overwriting_input"_a=false);
  m.def("r2r_fftpack", r2r_fftpack, r2r_fftpack_DS, "a"_a, "axes"_a,
    "real2hermitian"_a, "forward"_a, "inorm"_a=0, "out"_a=None, "nthreads"_a=1);
  m.def("r2r_fftw", r2r_fftw, r2r_fftw_DS, "a"_a, "axes"_a,
    "forward"_a, "inorm"_a=0, "out"_a=None, "nthreads"_a=1);
  m.def("separable_hartley", separable_hartley, separable_hartley_DS, "a"_a,
    "axes"_a=None, "inorm"_a=0, "out"_a=None, "nthreads"_a=1);
  m.def("genuine_hartley", genuine_hartley, genuine_hartley_DS, "a"_a,
    "axes"_a=None, "inorm"_a=0, "out"_a=None, "nthreads"_a=1);
  m.def("separable_fht", separable_fht, separable_fht_DS, "a"_a,
    "axes"_a=None, "inorm"_a=0, "out"_a=None, "nthreads"_a=1);
  m.def("genuine_fht", genuine_fht, genuine_fht_DS, "a"_a,
    "axes"_a=None, "inorm"_a=0, "out"_a=None, "nthreads"_a=1);
  m.def("dct", dct, dct_DS, "a"_a, "type"_a, "axes"_a=None, "inorm"_a=0,
    "out"_a=None, "nthreads"_a=1);
  m.def("dst", dst, dst_DS, "a"_a, "type"_a, "axes"_a=None, "inorm"_a=0,
    "out"_a=None, "nthreads"_a=1);
  py::class_<PyPowerFilterBank>(m, "PowerFilterBank",
    "Reusable copy of nonnegative power weights, e.g. a mel filter bank. "
    "Supply a real (frequency, band) matrix. Construct once per bank.")
    .def(py::init<const CNpArr &>(), "filters"_a)
    .def("apply", &PyPowerFilterBank::apply, power_filter_apply_DS, "a"_a,
      "window"_a, "hop"_a, "log_floor"_a=0., "out"_a=None, "nthreads"_a=1);
  auto bind_rolling=[](auto &cls, auto *type)
    {
    using T=remove_pointer_t<decltype(type)>;
#ifdef DUCC0_USE_NANOBIND
    cls.def_prop_ro("context_samples", [](const T &self) { return self.context_samples(); },
#else
    cls.def_property_readonly("context_samples", [](const T &self) { return self.context_samples(); },
#endif
      "Number of samples required for each update.");
    cls.def("reset", [](T &self) { self.reset(); },
        "Discard history so the next update computes a full context.")
      .def("update", &T::update, R"""(Compute features for one complete context.

Supply a contiguous one-dimensional array of context_samples samples with the
window's dtype. Each successive context begins shift * hop samples after the
previous one, with identical samples where the contexts overlap. After a seek,
dropped samples or a new recording, call reset before updating again. The
first update after a reset or a failed update computes the entire context.
Call update and reset serially. nthreads=0 uses the system default.

With out omitted, return an independent array. A supplied out must be
writable, C-contiguous, of the result shape and dtype, and disjoint from a.
)""", "a"_a.none(), py::kw_only(), "out"_a=py::none());
    };
  auto rolling_logmel=py::class_<PyRollingLogMel>(m, "RollingLogMel",
    R"""(Compute chronological logmel features for fixed contexts.

The output has shape (nframes, filters.shape[1]) and the dtype of the
window. Supply filters with one row per one-sided FFT bin and the same dtype
as the float32 or float64 window. Window and filters are copied.

By default, return natural logarithms of band powers floored at log_floor.
With finite positive top_db, subtract the current context maximum and
clamp the result at -top_db * log(10) / 10.
)""");
  rolling_logmel.def(
    py::init<const CNpArr &, size_t, const CNpArr &, size_t, size_t,
      double, optional<double>, size_t>(),
    "window"_a, "hop"_a, "filters"_a, "nframes"_a, "shift"_a, py::kw_only(),
    "log_floor"_a=1e-10, "top_db"_a=None, "nthreads"_a=1);
  bind_rolling(rolling_logmel, static_cast<PyRollingLogMel *>(nullptr));
  rolling_logmel.def("update_pooled", &PyRollingLogMel::update_pooled,
    R"""(Update the context and average consecutive groups of logmel frames.

pool_size must be positive and divide nframes. The result has shape
(nframes // pool_size, filters.shape[1]) and the window's dtype. The mean
is taken after any top_db normalization and clipping. Input, output and
history rules are the same as for update.
)""", "a"_a.none(), "pool_size"_a.none(), py::kw_only(), "out"_a=py::none());

  auto rolling_welch=py::class_<PyRollingWelch>(m, "RollingWelch",
    R"""(Compute one-sided Welch density for fixed contexts without detrending.

The float32 or float64 window is copied. The result is a float64 vector
of window.size // 2 + 1 bins. fs is the positive sample rate.
)""");
  rolling_welch.def(py::init<const CNpArr &, size_t, double, size_t, size_t, size_t>(),
    "window"_a, "hop"_a, "fs"_a, "nframes"_a, "shift"_a, py::kw_only(), "nthreads"_a=1);
  bind_rolling(rolling_welch, static_cast<PyRollingWelch *>(nullptr));
  m.def("welch_density", welch_density, welch_density_DS,
    "a"_a, "window"_a, "hop"_a, "fs"_a, "detrend"_a=false,
    "out"_a=None, "nthreads"_a=1);
  m.def("windowed_spectrum", windowed_spectrum, windowed_spectrum_DS,
    "a"_a, "window"_a, "hop"_a, "power"_a=false, "out"_a=None, "nthreads"_a=1);
  m.def("convolve_axis", convolve_axis, convolve_axis_DS, "in"_a, "out"_a,
    "axis"_a, "kernel"_a, "nthreads"_a=1);

  static PyMethodDef good_size_meth[] =
    {{"good_size", good_size, METH_VARARGS, good_size_DS},
     {nullptr, nullptr, 0, nullptr}};
  PyModule_AddFunctions(m.ptr(), good_size_meth);
  }

}}
