// RUN: cinm-opt --eliminate-empty-tensors '--one-shot-bufferize=bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map' %s | FileCheck %s

// Attention heads in a layer loop: each head's block computes into a
// tensor.empty that the next tensor.insert_slice puts into the layer's
// output. Empty-tensor elimination turns each empty into a slice of the
// output, and each block then writes its slice in place: the block's result
// is equivalent to its operand (fill, then matvec into it), which is what
// makes the insert a no-op rather than a conflict. Reporting a block's result
// as only possibly aliasing its operand gave every head a buffer of its own
// and a copy.

// CHECK-LABEL: func.func @heads
// CHECK-NOT:   memref.alloc
// CHECK:       %[[S0:.*]] = memref.subview %[[ACC:.*]][0] [8] [1]
// CHECK:       cinm.compute_block ({{.*}}, %{{.*}} = %[[S0]] : memref<8xi32, strided<[1]>>,
// CHECK:       %[[S1:.*]] = memref.subview %[[ACC]][8] [8] [1]
// CHECK:       cinm.compute_block ({{.*}}, %{{.*}} = %[[S1]] : memref<8xi32, strided<[1], offset: 8>>,
// CHECK-NOT:   memref.alloc
// CHECK:       return
func.func @heads(%K: tensor<2x8x4xi32>, %q: tensor<4xi32>, %init: tensor<16xi32>) -> tensor<16xi32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %r = scf.for %l = %c0 to %c2 step %c1 iter_args(%acc = %init) -> tensor<16xi32> {
    %e = tensor.empty() : tensor<8xi32>
    %s0 = cinm.compute_block (%k = %K : tensor<2x8x4xi32>, %o = %e : tensor<8xi32>, %v = %q : tensor<4xi32>) -> tensor<8xi32> {
      %ks = tensor.extract_slice %k[0, 0, 0] [1, 8, 4] [1, 1, 1] : tensor<2x8x4xi32> to tensor<8x4xi32>
      %z0 = arith.constant 0 : i32
      %z = linalg.fill ins(%z0 : i32) outs(%o : tensor<8xi32>) -> tensor<8xi32>
      %m = linalg.matvec ins(%ks, %v : tensor<8x4xi32>, tensor<4xi32>) outs(%z : tensor<8xi32>) -> tensor<8xi32>
      cinm.yield %m : tensor<8xi32>
    }
    %a0 = tensor.insert_slice %s0 into %acc[0] [8] [1] : tensor<8xi32> into tensor<16xi32>
    %s1 = cinm.compute_block (%k = %K : tensor<2x8x4xi32>, %o = %e : tensor<8xi32>, %v = %q : tensor<4xi32>) -> tensor<8xi32> {
      %ks = tensor.extract_slice %k[1, 0, 0] [1, 8, 4] [1, 1, 1] : tensor<2x8x4xi32> to tensor<8x4xi32>
      %z0 = arith.constant 0 : i32
      %z = linalg.fill ins(%z0 : i32) outs(%o : tensor<8xi32>) -> tensor<8xi32>
      %m = linalg.matvec ins(%ks, %v : tensor<8x4xi32>, tensor<4xi32>) outs(%z : tensor<8xi32>) -> tensor<8xi32>
      cinm.yield %m : tensor<8xi32>
    }
    %a1 = tensor.insert_slice %s1 into %a0[8] [8] [1] : tensor<8xi32> into tensor<16xi32>
    scf.yield %a1 : tensor<16xi32>
  }
  return %r : tensor<16xi32>
}
