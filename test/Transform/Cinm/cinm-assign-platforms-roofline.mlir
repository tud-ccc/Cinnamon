// RUN: cinm-opt %s --cinm-attach-host-platform="ops-per-second=2.1e12 dram-bytes-per-second=23e9 scalar-op-ns=3.0 vector-op-ns=0.5 vector-bytes=64 stream-bytes-per-second=10.8e9 copy-bytes-per-second=0.63e9" --split-input-file --cinm-assign-platforms | FileCheck %s --check-prefix=OPEN
// RUN: cinm-opt %s --cinm-attach-host-platform="ops-per-second=2.1e12 dram-bytes-per-second=23e9 scalar-op-ns=3.0 vector-op-ns=0.5 vector-bytes=64 stream-bytes-per-second=10.8e9 copy-bytes-per-second=0.63e9" --split-input-file --cinm-assign-platforms=require-profitable=true | FileCheck %s --check-prefix=GATED
// RUN: cinm-opt %s --cinm-attach-host-platform="ops-per-second=2.1e12 dram-bytes-per-second=23e9 scalar-op-ns=3.0 vector-op-ns=0.5 vector-bytes=64 stream-bytes-per-second=10.8e9 copy-bytes-per-second=0.63e9" --split-input-file --cinm-assign-platforms=require-profitable=true -verify-diagnostics -o /dev/null
// RUN: cinm-opt %s --cinm-attach-host-platform="ops-per-second=2.1e12 dram-bytes-per-second=23e9 scalar-op-ns=3.0 vector-op-ns=0.5 vector-bytes=64 stream-bytes-per-second=10.8e9 copy-bytes-per-second=0.63e9" --split-input-file "--cinm-assign-platforms=require-profitable=true dump-decisions=%t.jsonl" -o /dev/null 2>/dev/null
// RUN: FileCheck %s --check-prefix=DUMP < %t.jsonl

// The host every function without its own is priced against is stated here
// rather than taken from %cinm_host: the verdicts below sit near the host's
// roofline, and the reasoning in their comments is about this machine (the
// bench machine as measured before the 21.7 GB/s STREAM re-run).

// The dump has one line per decision, in program order across the splits
// (the file is truncated once per process, then appended to). Keys print
// sorted.

// DUMP:      "executions":1,"func":"gemv_resident_weight",{{.*}}"offloaded":true,{{.*}}"profitable":true,{{.*}}"requested":false,"static_bytes":268435456,
// DUMP-NEXT: "func":"gemv_streamed_weight",{{.*}}"offloaded":true,
// DUMP-NEXT: "func":"gemv_streamed_weight_fast_host",{{.*}}"offloaded":false,{{.*}}"reason":"no static operand
// DUMP-NEXT: "func":"va",{{.*}}"offloaded":false,
// DUMP-NEXT: "func":"va_forced",{{.*}}"offloaded":true,{{.*}}"profitable":false,{{.*}}"requested":true,
// DUMP-NEXT: "func":"dynamic_shape",{{.*}}"offloaded":true,{{.*}}"unknown":true,
// DUMP-NEXT: "func":"scalar_operand",{{.*}}"offloaded":false,
// DUMP-NEXT: "executions":4,"func":"layer_loop",{{.*}}"offloaded":true,

// The gate only ever fires with require-profitable; the default has to keep
// wrapping everything it can run, which is what every existing pipeline and
// every frozen benchmark depends on.

#upmem = #upmem.platform<type = v1A, dpus = 2560, tasklets = 24>

// A gemv whose matrix is resident: scattered once, then never re-sent, while
// the host re-reads it from DRAM on every call. The case the array wins.

// OPEN-LABEL: @gemv_resident_weight
// OPEN: cinm.compute
// GATED-LABEL: @gemv_resident_weight
// GATED: cinm.compute
func.func @gemv_resident_weight(%A: tensor<8192x8192xi32> {cinm.static},
                                %x: tensor<8192xi32>) -> tensor<8192xi32>
  attributes {cinm.available_platforms = [#upmem]} {
  %y = cinm.op.gemv %A, %x : tensor<8192x8192xi32>, tensor<8192xi32> -> tensor<8192xi32>
  return %y : tensor<8192xi32>
}

// -----

#upmem = #upmem.platform<type = v1A, dpus = 2560, tasklets = 24>

// The same gemv with the matrix streamed in. Nothing to amortize, and the
// result is 32 KB, so the verdict rests on scatter against the host's DRAM
// path alone -- and the array narrowly wins it: 11.2 ms to scatter the matrix
// to 2560 DPUs (about 24 GB/s by the fit) against 11.7 ms to stream it at the
// 23 GB/s this file's host states. A margin of 4%, so this pins which side
// of the crossover the model puts this host on.

// OPEN-LABEL: @gemv_streamed_weight
// OPEN: cinm.compute
// GATED-LABEL: @gemv_streamed_weight
// GATED: cinm.compute
func.func @gemv_streamed_weight(%A: tensor<8192x8192xi32>,
                                %x: tensor<8192xi32>) -> tensor<8192xi32>
  attributes {cinm.available_platforms = [#upmem]} {
  %y = cinm.op.gemv %A, %x : tensor<8192x8192xi32>, tensor<8192xi32> -> tensor<8192xi32>
  return %y : tensor<8192xi32>
}

// -----

#upmem = #upmem.platform<type = v1A, dpus = 2560, tasklets = 24>

// The same streamed gemv on a host that declares a faster DRAM path. The
// verdict turns on that number alone -- above about 24 GB/s the host streams
// the matrix faster than it can be scattered (8.9 ms at 30 GB/s against
// 11.2 ms), and the op stays on the host -- so this pins both the
// sensitivity and the fact that the host description is read from the
// function's platform list. An entry for the host there is not itself a
// candidate for offloading. Streaming an operand in to use it once is what
// the array is worst at; see @va.

// OPEN-LABEL: @gemv_streamed_weight_fast_host
// OPEN: cinm.compute
// GATED-LABEL: @gemv_streamed_weight_fast_host
// GATED-NOT: cinm.compute
func.func @gemv_streamed_weight_fast_host(%A: tensor<8192x8192xi32>,
                                          %x: tensor<8192xi32>) -> tensor<8192xi32>
  attributes {cinm.available_platforms = [#cinm.host_platform<ops_per_second = 2.1e12, dram_bytes_per_second = 3.0e10, scalar_op_ns = 3.0, vector_op_ns = 0.5, vector_bytes = 64, stream_bytes_per_second = 10.8e9, copy_bytes_per_second = 0.63e9>, #upmem]} {
  // expected-remark @below {{not offloaded: no static operand}}
  %y = cinm.op.gemv %A, %x : tensor<8192x8192xi32>, tensor<8192xi32> -> tensor<8192xi32>
  return %y : tensor<8192xi32>
}

// -----

#upmem = #upmem.platform<type = v1A, dpus = 2560, tasklets = 24>

// Vector add: pure traffic, no reuse, no resident operand, and a result as
// large as each input, so the gather -- the slow direction -- is paid in
// full. This is `va`, and rejecting it is the model agreeing with what PrIM
// measured -- though only just: 8.75 ms on the host against 8.79 ms on the
// array, so a refit of the transfer model can flip it.

// OPEN-LABEL: @va
// OPEN: cinm.compute
// GATED-LABEL: @va
// GATED-NOT: cinm.compute
func.func @va(%x: tensor<16777216xi32>, %y: tensor<16777216xi32>) -> tensor<16777216xi32>
  attributes {cinm.available_platforms = [#upmem]} {
  // expected-remark @below {{not offloaded: no static operand}}
  %r = cinm.op.elementwise add %x, %y : tensor<16777216xi32>
  return %r : tensor<16777216xi32>
}

// -----

#upmem = #upmem.platform<type = v1A, dpus = 2560, tasklets = 24>

// A cinm.compute written by hand is an instruction, not a suggestion: the
// gate is not consulted, and no remark is emitted. This is the override for
// benchmarks that mean to run an unprofitable op on the device anyway.

// GATED-LABEL: @va_forced
// GATED: cinm.compute
// GATED-SAME: cinm.available_platforms
func.func @va_forced(%x: tensor<16777216xi32>, %y: tensor<16777216xi32>) -> tensor<16777216xi32>
  attributes {cinm.available_platforms = [#upmem]} {
  %r = cinm.compute -> tensor<16777216xi32> {
    %a = cinm.op.elementwise add %x, %y : tensor<16777216xi32>
    cinm.yield %a : tensor<16777216xi32>
  }
  return %r : tensor<16777216xi32>
}

// -----

#upmem = #upmem.platform<type = v1A, dpus = 2560, tasklets = 24>

// Dynamic shapes: the model cannot read the op, which is not evidence
// against it. Unknown must not mean rejected.

// GATED-LABEL: @dynamic_shape
// GATED: cinm.compute
func.func @dynamic_shape(%A: tensor<?x?xi32> {cinm.static},
                         %x: tensor<?xi32>) -> tensor<?xi32>
  attributes {cinm.available_platforms = [#upmem]} {
  %y = cinm.op.gemv %A, %x : tensor<?x?xi32>, tensor<?xi32> -> tensor<?xi32>
  return %y : tensor<?xi32>
}

// -----

#upmem = #upmem.platform<type = v1A, dpus = 2560, tasklets = 24>
#id = affine_map<(d0) -> (d0)>
#scalar = affine_map<(d0) -> ()>

// A scalar operand (a row's maximum handed to the body) is measurable -- it
// is one number -- so the op is read like any other elementwise op and
// rejected for having no static operand, not waved through as unknown.

// GATED-LABEL: @scalar_operand
// GATED-NOT: cinm.compute
func.func @scalar_operand(%x: tensor<1024xi32>, %m: i32) -> tensor<1024xi32>
  attributes {cinm.available_platforms = [#upmem]} {
  %init = tensor.empty() : tensor<1024xi32>
  // expected-remark @below {{not offloaded: no static operand}}
  %y = linalg.generic {indexing_maps = [#id, #scalar, #id], iterator_types = ["parallel"]}
      ins(%x, %m : tensor<1024xi32>, i32) outs(%init : tensor<1024xi32>) {
  ^bb0(%a: i32, %b: i32, %o: i32):
    %d = arith.subi %a, %b : i32
    linalg.yield %d : i32
  } -> tensor<1024xi32>
  return %y : tensor<1024xi32>
}

// -----

#upmem = #upmem.platform<type = v1A, dpus = 2560, tasklets = 24>

// The layer loop: each iteration's weight is one slice of the static stack,
// selected by the loop index. Every slice can stay resident (one slot each),
// so the gate prices the slice's bytes against the host exactly as it would
// an unrolled member's, and the op is offloaded inside the loop.

// GATED-LABEL: @layer_loop
// GATED: scf.for
// GATED: cinm.compute
func.func @layer_loop(%W: tensor<4x8192x8192xi32> {cinm.static},
                      %x0: tensor<8192xi32>) -> tensor<8192xi32>
  attributes {cinm.available_platforms = [#upmem]} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %r = scf.for %l = %c0 to %c4 step %c1 iter_args(%x = %x0) -> (tensor<8192xi32>) {
    %w = tensor.extract_slice %W[%l, 0, 0] [1, 8192, 8192] [1, 1, 1] : tensor<4x8192x8192xi32> to tensor<8192x8192xi32>
    %y = cinm.op.gemv %w, %x : tensor<8192x8192xi32>, tensor<8192xi32> -> tensor<8192xi32>
    scf.yield %y : tensor<8192xi32>
  }
  return %r : tensor<8192xi32>
}
