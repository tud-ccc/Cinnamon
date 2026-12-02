// RUN: not cinm-translate --mlir-to-upmem-cpp --split-input-file %s 2>&1 | FileCheck %s

// The emitter sizes a buffer, and its transfers, as (bit width / 8) bytes per
// element. That is zero for i1, so a WRAM buffer crashed the translation with a
// division by zero and an MRAM buffer was declared with zero bytes. Element
// types that are not a whole number of bytes are rejected instead.

// CHECK: error: cannot emit C for this buffer: element type 'i1' is not a whole number of bytes
upmem.dpu_program @wram() tasklets(1) {
  %w = upmem.static_alloc @buf(wram) noinit : memref<16xi1, #upmem.wram>
  upmem.return
}

// -----

// CHECK: error: cannot emit C for this buffer: element type 'i1' is not a whole number of bytes
upmem.dpu_program @mram() tasklets(1) {
  %m = upmem.static_alloc @buf(mram) noinit : memref<16xi1, #upmem.mram>
  upmem.return
}
