// Package pffft provides a gonum.org/v1/gonum/dsp/fourier compatible FFT backend using PFFFT.
package pffft

/*
#cgo CFLAGS: -O3
#cgo LDFLAGS: -lm
#include "pffft.h"
*/
import "C"

import (
	"runtime"
	"unsafe"
)

type pffft struct {
	setup *C.PFFFT_Setup
	nfft  int
	a, b  *C.float
}

// PFFFT is a real-valued FFT.
type PFFFT struct {
	pffft
}

// NewFFT creates a new FFT object for real sequences of length nfft.
func NewFFT(nfft int) *PFFFT {
	if int(C.pffft_simd_size()) != 4 {
		panic(`pffft: fatal: no SSE available`)
	}
	setup := C.pffft_new_setup(C.int(nfft), C.PFFFT_REAL)
	if setup == nil {
		panic("pffft: unsupported size")
	}
	f := &PFFFT{
		setup: setup,
		nfft:  nfft,
		a:     (*C.float)(C.pffft_aligned_malloc(C.size_t(4 * nfft))),
		b:     (*C.float)(C.pffft_aligned_malloc(C.size_t(4 * nfft))),
	}
	runtime.SetFinalizer(f, (*PFFFT).dispose)
	return f
}

func (f *PFFFT) dispose() {
	if f.setup != nil {
		C.pffft_destroy_setup(f.setup)
		C.pffft_aligned_free(unsafe.Pointer(f.a))
		C.pffft_aligned_free(unsafe.Pointer(f.b))
		f.setup = nil
	}
}

// Len returns the length of the input for this transform.
//
// Please note that the size of the spectrum of a real-valued FFT is f.Len()/2+1.
func (f *PFFFT) Len() int { return f.nfft }

// Coefficients calculates the spectrum for seq and places the result to dst.
//
// It returns dst or a new slice with the result if dst is nil.
func (f *PFFFT) Coefficients(dst []complex128, seq []float64) []complex128 {
	defer runtime.KeepAlive(f)

	nfft := f.nfft
	if len(seq) != f.nfft {
		panic(`pffft: length of seq must be equal to nfft`)
	}
	if dst == nil {
		dst = make([]complex128, nfft/2+1)
	}
	if len(dst) != f.nfft/2+1 {
		panic(`pffft: dst is not nil and it's length is not nfft/2+1`)
	}
	cseq := unsafe.Slice((*float32)(unsafe.Pointer(f.a)), nfft)
	ccoeff := unsafe.Slice((*float32)(unsafe.Pointer(f.b)), nfft)
	for i := range cseq {
		cseq[i] = float32(seq[i])
	}
	C.pffft_transform_ordered(f.setup, f.a, f.b, nil, C.PFFFT_FORWARD)
	for i := 0; i < nfft; i += 2 {
		dst[i/2] = complex(float64(ccoeff[i]), float64(ccoeff[i+1]))
	}
	// Unpack bin 0 to DC and Nyquist.
	dst[nfft/2] = complex(imag(dst[0]), 0)
	dst[0] = complex(real(dst[0]), 0)
	return dst
}

// Sequence calculates real-valued samples from spectrum in coeff and places the result to dst.
//
// It returns dst or a new slice with the result if dst is nil.
func (f *PFFFT) Sequence(dst []float64, coeff []complex128) []float64 {
	defer runtime.KeepAlive(f)

	nfft := f.nfft
	if len(coeff) != f.nfft/2+1 {
		panic(`pffft: length of coeff must be equal to nfft/2+1`)
	}
	if dst == nil {
		dst = make([]float64, nfft)
	}
	if len(dst) != f.nfft {
		panic(`pffft: dst is not nil and it's length is not nfft`)
	}
	cseq := unsafe.Slice((*float32)(unsafe.Pointer(f.a)), nfft)
	ccoeff := unsafe.Slice((*float32)(unsafe.Pointer(f.b)), nfft)
	// Pack DC and Nyquist to bin 0.
	coeff[0] = complex(real(coeff[0]), real(coeff[nfft/2]))
	for i := 0; i < nfft; i += 2 {
		ccoeff[i+0] = float32(real(coeff[i/2]))
		ccoeff[i+1] = float32(imag(coeff[i/2]))
	}
	C.pffft_transform_ordered(f.setup, f.b, f.a, nil, C.PFFFT_BACKWARD)
	for i := range nfft {
		dst[i] = float64(cseq[i])
	}
	return dst
}

// PFCFFT is a complex-valued FFT.
type PFCFFT struct {
	pffft
}

// NewComplexFFT creates a new FFT object for complex sequences of length nfft.
func NewComplexFFT(nfft int) *PFCFFT {
	if int(C.pffft_simd_size()) != 4 {
		panic(`pffft: fatal: no SSE available`)
	}
	setup := C.pffft_new_setup(C.int(nfft), C.PFFFT_COMPLEX)
	if setup == nil {
		panic("pffft: unsupported size")
	}
	f := &PFCFFT{
		setup: setup,
		nfft:  nfft,
		a:     (*C.float)(C.pffft_aligned_malloc(C.size_t(8 * nfft))),
		b:     (*C.float)(C.pffft_aligned_malloc(C.size_t(8 * nfft))),
	}
	runtime.SetFinalizer(f, (*PFCFFT).dispose)
	return f
}

func (f *PFCFFT) dispose() {
	if f.setup != nil {
		C.pffft_destroy_setup(f.setup)
		C.pffft_aligned_free(unsafe.Pointer(f.a))
		C.pffft_aligned_free(unsafe.Pointer(f.b))
		f.setup = nil
	}
}

// Len returns the length of the input for this transform.
func (f *PFCFFT) Len() int { return f.nfft }

// Coefficients calculates the spectrum for seq and places the result to dst.
//
// It returns dst or a new slice with the result if dst is nil.
func (f *PFCFFT) Coefficients(dst []complex128, seq []complex128) []complex128 {
	defer runtime.KeepAlive(f)

	nfft := f.nfft
	if len(seq) != f.nfft {
		panic(`pffft: length of seq must be equal to nfft`)
	}
	if dst == nil {
		dst = make([]complex128, nfft)
	}
	if len(dst) != f.nfft {
		panic(`pffft: dst is not nil and it's length is not nfft`)
	}
	cseq := unsafe.Slice((*float32)(unsafe.Pointer(f.a)), 2*nfft)
	ccoeff := unsafe.Slice((*float32)(unsafe.Pointer(f.b)), 2*nfft)
	for i := 0; i < 2*nfft; i += 2 {
		cseq[i+0] = float32(real(seq[i/2]))
		cseq[i+1] = float32(imag(seq[i/2]))
	}
	C.pffft_transform_ordered(f.setup, f.a, f.b, nil, C.PFFFT_FORWARD)
	for i := 0; i < 2*nfft; i += 2 {
		dst[i/2] = complex(float64(ccoeff[i]), float64(ccoeff[i+1]))
	}
	return dst
}

// Sequence calculates complex-valued samples from spectrum in coeff and places the result to dst.
//
// It returns dst or a new slice with the result if dst is nil.
func (f *PFCFFT) Sequence(dst []complex128, coeff []complex128) []complex128 {
	defer runtime.KeepAlive(f)

	nfft := f.nfft
	if len(coeff) != f.nfft {
		panic(`pffft: length of coeff must be equal to nfft`)
	}
	if dst == nil {
		dst = make([]complex128, nfft)
	}
	if len(dst) != f.nfft {
		panic(`pffft: dst is not nil and it's length is not nfft`)
	}
	cseq := unsafe.Slice((*float32)(unsafe.Pointer(f.a)), 2*nfft)
	ccoeff := unsafe.Slice((*float32)(unsafe.Pointer(f.b)), 2*nfft)
	for i := 0; i < 2*nfft; i += 2 {
		ccoeff[i+0] = float32(real(coeff[i/2]))
		ccoeff[i+1] = float32(imag(coeff[i/2]))
	}
	C.pffft_transform_ordered(f.setup, f.b, f.a, nil, C.PFFFT_BACKWARD)
	for i := range nfft {
		dst[i] = complex128(complex(cseq[i*2], cseq[i*2+1]))
	}
	return dst
}
