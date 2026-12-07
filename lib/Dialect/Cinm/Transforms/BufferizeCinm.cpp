#include "cinm-mlir/Dialect/Cinm/IR/CinmDialect.h"
#include "cinm-mlir/Dialect/Cinm/IR/CinmOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/Support/Casting.h"
#include <algorithm>
#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Support/LogicalResult.h>
#include <mlir/Dialect/Bufferization/IR/BufferizationTypeInterfaces.h>
#include <mlir/IR/Value.h>
#include <optional>

using namespace mlir;

namespace {

static Value getReturnBuffer(OpBuilder &rewriter, Location loc,
                             RankedTensorType bufTy) {

  mlir::MemRefType dstMR = cast<mlir::MemRefType>(
      bufferization::getMemRefTypeWithStaticIdentityLayout(bufTy));
  // SmallVector<Value> dynDims;
  // for (int64_t d = 0; d < bufTy.getRank(); ++d) {
  //   if (bufTy.isDynamicDim(d)) {
  //     Value cd = arith::ConstantIndexOp::create(rewriter, loc, d);
  //     dynDims.push_back(tensor::DimOp::create(rewriter, loc, lhsT, cd));
  //   }
  // }
  return memref::AllocOp::create(rewriter, loc, dstMR, ValueRange{});
}

static Value materializeZeroLikeTensor(RewriterBase &rewriter, Location loc,
                                       Type elemTy) {
  if (auto ft = dyn_cast<FloatType>(elemTy))
    return arith::ConstantOp::create(rewriter, loc,
                                     rewriter.getFloatAttr(ft, 0.0));
  if (auto it = dyn_cast<IntegerType>(elemTy))
    return arith::ConstantOp::create(rewriter, loc,
                                     rewriter.getIntegerAttr(it, 0));
  return {};
}

static LogicalResult
bufferizeComputeResults(Operation *op, RewriterBase &rewriter,
                        const bufferization::BufferizationOptions &options,
                        bufferization::BufferizationState &state) {
  Location loc = op->getLoc();

  Operation *termOp = op->getRegion(0).front().getTerminator();
  auto term = dyn_cast<cinm::YieldOp>(termOp);
  if (!term)
    return op->emitError("expected cinm.yield as terminator"), failure();
  for (auto [i, yieldVal, res] :
       llvm::enumerate(term->getOpOperands(), op->getOpResults())) {
    Value v = yieldVal.get();
    if (llvm::dyn_cast_or_null<TensorType>(v.getType())) {
      FailureOr<Value> buf =
          bufferization::getBuffer(rewriter, v, options, state);
      if (failed(buf))
        return op->emitError(" bufferize: result #")
               << i << " failed bufferization";
      yieldVal.set(*buf);

      auto tensorTy = res.getType();
      res.setType(buf->getType());

      rewriter.setInsertionPointAfter(op);
      auto totensor =
          bufferization::ToTensorOp::create(rewriter, loc, tensorTy, res);
      rewriter.replaceAllUsesExcept(res, totensor, totensor);
    }
  }
  return success();
}

static void getComputeYieldAliasingOpOperands(
    Operation *op, Value value, const bufferization::AnalysisState &,
    llvm::SmallVectorImpl<bufferization::AliasingOpOperand> &result) {

  if (auto res = llvm::dyn_cast_or_null<OpResult>(value);
      value.getDefiningOp() == op) {
    OpOperand &yielded =
        cast<cinm::YieldOp>(op->getRegion(0).front().getTerminator())
            ->getOpOperand(res.getResultNumber());
    result.emplace_back(&yielded, bufferization::BufferRelation::Equivalent,
                        true);
  }
}

/// Whether `value`, or a value aliasing it, is written to. This is the write
/// counterpart of `AnalysisState::isValueRead`.
static bool isValueWritten(Value value,
                           const bufferization::AnalysisState &state) {
  SmallVector<OpOperand *> workingSet;
  llvm::SmallDenseSet<OpOperand *> visited;
  for (OpOperand &use : value.getUses())
    workingSet.push_back(&use);

  while (!workingSet.empty()) {
    OpOperand *use = workingSet.pop_back_val();
    if (!visited.insert(use).second)
      continue;
    if (state.bufferizesToMemoryWrite(*use))
      return true;
    // Follow the ops that only create an alias of the value.
    for (bufferization::AliasingValue alias : state.getAliasingValues(*use))
      for (OpOperand &use : alias.value.getUses())
        workingSet.push_back(&use);
  }
  return false;
}

/// How `value`, yielded by a compute block, may relate to the buffer of the
/// block's body argument `bbarg`: through a chain of the body's ops, each
/// with a result aliasing one of its operands (their own
/// getAliasingOpOperands: a linalg op's result and its init,
/// tensor.insert_slice's and its destination, ...), from `value` back to
/// `bbarg`. Equivalent if every such chain is equivalent at every step (a
/// fill, then a matvec into it), Unknown if one is not; none if no chain
/// reaches `bbarg`.
///
/// These relations are the ops' own and hold before the analysis has decided
/// anything. The equivalence classes do not (areEquivalentBufferizedValues):
/// One-Shot Bufferize fills them in only once every operand is decided
/// (equivalenceAnalysis, after the in-place analysis), so while it decides,
/// a body that computes into its argument is not yet equivalent to it.
static std::optional<bufferization::BufferRelation>
relationToBodyArgument(Value value, BlockArgument bbarg,
                       const bufferization::AnalysisState &state) {
  // (value, whether the chain to it is equivalent so far)
  SmallVector<std::pair<Value, bool>> worklist{{value, true}};
  // Visited along an equivalent chain, and along one that is not.
  llvm::DenseSet<Value> visited[2];
  std::optional<bufferization::BufferRelation> relation;
  while (!worklist.empty()) {
    auto [v, equivalent] = worklist.pop_back_val();
    if (v == bbarg) {
      relation =
          equivalent && relation != bufferization::BufferRelation::Unknown
              ? bufferization::BufferRelation::Equivalent
              : bufferization::BufferRelation::Unknown;
      continue;
    }
    // Only a tensor has a buffer (a block may yield a scalar too).
    if (!isa<TensorType>(v.getType()) || !visited[equivalent].insert(v).second)
      continue;
    // Another block argument (of a region nested in the body) leads nowhere:
    // the op owning that region is reached through its own result.
    auto res = dyn_cast<OpResult>(v);
    if (!res)
      continue;
    for (bufferization::AliasingOpOperand alias :
         state.getAliasingOpOperands(res))
      worklist.push_back(
          {alias.opOperand->get(),
           equivalent &&
               alias.relation == bufferization::BufferRelation::Equivalent});
  }
  return relation;
}

struct ComputeBufferizableInterface
    : public bufferization::BufferizableOpInterface::ExternalModel<
          ComputeBufferizableInterface, cinm::ComputeBlockOp> {

  bool bufferizesToMemoryRead(Operation *op, OpOperand &opnd,
                              const bufferization::AnalysisState &state) const {
    auto bbarg = cast<cinm::ComputeBlockOp>(op)
                     .getBodyArguments()[opnd.getOperandNumber()];
    return state.isValueRead(bbarg);
  }

  bool
  bufferizesToMemoryWrite(Operation *op, OpOperand &opnd,
                          const bufferization::AnalysisState &state) const {
    auto bbarg = cast<cinm::ComputeBlockOp>(op)
                     .getBodyArguments()[opnd.getOperandNumber()];
    return isValueWritten(bbarg, state);
  }

  /// Element-wise for `opOperands` if their body arguments are all used by
  /// one op of the body, itself element-wise for those uses (a linalg op with
  /// parallel loops and identity maps): its loads at a position precede its
  /// stores there, and no other op of the body touches those arguments --
  /// nothing reads an input after a store into an output it shares a buffer
  /// with. What lets a block that maps an input into a CSE-merged init (a
  /// masking, a rescale) write over that input.
  bool bufferizesToElementwiseAccess(Operation *op,
                                     const bufferization::AnalysisState &state,
                                     ArrayRef<OpOperand *> opOperands) const {
    auto computeBlockOp = cast<cinm::ComputeBlockOp>(op);
    Operation *user = nullptr;
    SmallVector<OpOperand *> uses;
    for (OpOperand *opnd : opOperands) {
      BlockArgument bbarg =
          computeBlockOp.getBodyArguments()[opnd->getOperandNumber()];
      for (OpOperand &use : bbarg.getUses()) {
        if (user && use.getOwner() != user)
          return false;
        user = use.getOwner();
        uses.push_back(&use);
      }
    }
    if (!user)
      return false;
    auto bufferizable = state.getOptions().dynCastBufferizableOp(user);
    return bufferizable &&
           bufferizable.bufferizesToElementwiseAccess(state, uses);
  }

  bool isWritable(Operation *, Value,
                  const bufferization::AnalysisState &) const {
    // Like scf.for, the body arguments are the operand buffers themselves:
    // whether writing to them is allowed is decided when analyzing the
    // operands.
    return true;
  }

  FailureOr<bufferization::BufferLikeType>
  getBufferType(Operation *op, Value value,
                const bufferization::BufferizationOptions options,
                const bufferization::BufferizationState &state,
                llvm::SmallVector<Value> &invocationStack) const {
    if (auto bbarg = dyn_cast_or_null<BlockArgument>(value)) {
      // The invocation stack has to be threaded through: the operand may
      // depend on this block argument again, e.g. when the block is the body
      // of a loop that passes its own result back in.
      return bufferization::getBufferType(op->getOperand(bbarg.getArgNumber()),
                                          options, state, invocationStack);
    }
    return bufferization::detail::defaultGetBufferType(value, options, state,
                                                       invocationStack);
  }

  bufferization::AliasingValueList
  getAliasingValues(Operation *op, OpOperand &opnd,
                    const bufferization::AnalysisState &state) const {
    auto ComputeBlockOp = cast<cinm::ComputeBlockOp>(op);
    auto bbarg = ComputeBlockOp.getBodyArguments()[opnd.getOperandNumber()];
    auto yield =
        cast<cinm::YieldOp>(ComputeBlockOp.getBody().front().getTerminator());
    SmallVector<bufferization::AliasingValue> aliasing;
    for (auto [yielded, result] :
         llvm::zip(yield->getOperands(), ComputeBlockOp->getOpResults())) {
      if (state.areEquivalentBufferizedValues(yielded, bbarg)) {
        aliasing.emplace_back(result, bufferization::BufferRelation::Equivalent,
                              true);
      } else if (auto relation =
                     relationToBodyArgument(yielded, bbarg, state)) {
        // Not known equivalent yet -- during the in-place analysis nothing
        // is -- but the result may be the operand's buffer: without this,
        // a later read of the result is not a read of the operand's buffer,
        // and a second block writing that buffer in place (two blocks whose
        // inits CSE merged into one tensor.empty) is no conflict. Not
        // definite: the body's own ops may still go out of place.
        aliasing.emplace_back(result, *relation, false);
      }
    }
    return aliasing;
  }

  bufferization::AliasingOpOperandList
  getAliasingOpOperands(Operation *op, Value value,
                        const bufferization::AnalysisState &state) const {
    auto computeBlockOp = cast<cinm::ComputeBlockOp>(op);
    llvm::SmallVector<bufferization::AliasingOpOperand> result;
    auto res = llvm::dyn_cast_or_null<OpResult>(value);
    if (!res || value.getDefiningOp() != op)
      return std::move(result);

    // When a result holds the value of one of the block arguments, e.g. because
    // the body ends on a tensor.insert_slice into it, it is the operand behind
    // that argument that the result is equivalent to. Reporting that operand,
    // rather than the yield operand nested in the region, is what lets an
    // enclosing loop see the result as equivalent to its iter_arg.
    Value yielded =
        computeBlockOp.getBody().front().getTerminator()->getOperand(
            res.getResultNumber());
    for (auto [bbarg, opnd] : computeBlockOp.zipArgsWithOpOperands()) {
      if (state.areEquivalentBufferizedValues(yielded, bbarg)) {
        result.emplace_back(&opnd, bufferization::BufferRelation::Equivalent,
                            true);
        return std::move(result);
      }
    }
    // Not known equivalent yet (during the in-place analysis nothing is):
    // the operands the result may hold the buffer of, as getAliasingValues
    // reports them. Equivalent ones first: defaultGetBufferType reads a
    // result's buffer type off the first alias when it is equivalent.
    for (auto [bbarg, opnd] : computeBlockOp.zipArgsWithOpOperands())
      if (auto relation = relationToBodyArgument(yielded, bbarg, state))
        result.emplace_back(&opnd, *relation, false);
    std::stable_partition(result.begin(), result.end(), [](const auto &alias) {
      return alias.relation == bufferization::BufferRelation::Equivalent;
    });
    // A result that holds no operand's buffer (a body computing into a
    // buffer of its own) is the value it yields.
    if (result.empty())
      getComputeYieldAliasingOpOperands(op, value, state, result);
    return std::move(result);
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const bufferization::BufferizationOptions &options,
                          bufferization::BufferizationState &state) const {
    auto oldCompute = cast<cinm::ComputeBlockOp>(op);
    Location loc = op->getLoc();

    for (auto [arg, operand] : oldCompute.zipArgsWithOpOperands()) {
      if (llvm::dyn_cast_or_null<TensorType>(operand.get().getType())) {
        FailureOr<Value> buf =
            bufferization::getBuffer(rewriter, operand.get(), options, state);
        if (failed(buf))
          return op->emitError(
              "cinm.compute_block bufferize: operand failed bufferization");

        auto tensorTy = arg.getType();
        rewriter.setInsertionPointToStart(arg.getOwner());
        auto totensor =
            bufferization::ToTensorOp::create(rewriter, loc, tensorTy, arg);

        arg.setType(buf->getType());
        rewriter.replaceAllUsesExcept(arg, totensor, totensor);
        operand.set(*buf);
      }
    }
    return bufferizeComputeResults(op, rewriter, options, state);
  }
};

struct FlexComputeBufferizableInterface
    : public bufferization::BufferizableOpInterface::ExternalModel<
          FlexComputeBufferizableInterface, cinm::ComputeOp> {

  bufferization::AliasingValueList
  getAliasingValues(Operation *, OpOperand &,
                    const bufferization::AnalysisState &) const {
    return {};
  }
  bufferization::AliasingOpOperandList
  getAliasingOpOperands(Operation *op, Value value,
                        const bufferization::AnalysisState &state) const {
    llvm::SmallVector<bufferization::AliasingOpOperand> result;
    getComputeYieldAliasingOpOperands(op, value, state, result);
    return std::move(result);
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const bufferization::BufferizationOptions &options,
                          bufferization::BufferizationState &state) const {
    return bufferizeComputeResults(op, rewriter, options, state);
  }
};

// Returns the `out` operand if it is a tensor (DPS hint), null otherwise.
template <class Op> static Value getTensorOut(Op op) {
  Value out = op.getOut();
  if (out && isa<RankedTensorType>(out.getType()))
    return out;
  return {};
}

template <class Op>
static bufferization::AliasingValueList aliasOutWithResult(Operation *op,
                                                           OpOperand &opnd) {
  auto gemmlike = cast<Op>(op);
  Value tensorOut = getTensorOut(gemmlike);
  if (tensorOut && opnd.get() == tensorOut)
    return {bufferization::AliasingValue(
        gemmlike->getOpResult(0), bufferization::BufferRelation::Equivalent,
        false)};
  return {};
}

// Materialise `dst`: if a tensor `out` was provided use its buffer (so the
// result aliases it), otherwise allocate a fresh buffer.
template <class Op>
static FailureOr<Value>
resolveGemmDst(Op op, RewriterBase &rewriter, Location loc,
               RankedTensorType resultTy,
               const bufferization::BufferizationOptions &options,
               bufferization::BufferizationState &state) {
  if (Value tensorOut = getTensorOut(op))
    return bufferization::getBuffer(rewriter, tensorOut, options, state);
  return getReturnBuffer(rewriter, loc, resultTy);
}

struct GemmBufferizableInterface
    : public bufferization::BufferizableOpInterface::ExternalModel<
          GemmBufferizableInterface, cinm::GemmOp> {
  bool bufferizesToMemoryRead(Operation *, OpOperand &,
                              const bufferization::AnalysisState &) const {
    return true;
  }

  bool bufferizesToMemoryWrite(Operation *, OpOperand &,
                               const bufferization::AnalysisState &) const {
    return false;
  }

  bufferization::AliasingValueList
  getAliasingValues(Operation *op, OpOperand &opnd,
                    const bufferization::AnalysisState &) const {
    return aliasOutWithResult<cinm::GemmOp>(op, opnd);
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const bufferization::BufferizationOptions &options,
                          bufferization::BufferizationState &state) const {
    auto gemm = cast<cinm::GemmOp>(op);
    Location loc = op->getLoc();

    Value aT = gemm.getLhs();
    Value bT = gemm.getRhs();
    auto cRT = cast<RankedTensorType>(gemm.getResult().getType());
    Type elemTy = cRT.getElementType();

    auto aMem = bufferization::getBuffer(rewriter, aT, options, state);
    auto bMem = bufferization::getBuffer(rewriter, bT, options, state);
    if (failed(aMem) || failed(bMem))
      return failure();

    auto dst = resolveGemmDst(gemm, rewriter, loc, cRT, options, state);
    if (failed(dst))
      return failure();

    if (Value biasT = gemm.getBias()) {
      auto biasMem = bufferization::getBuffer(rewriter, biasT, options, state);
      if (failed(biasMem))
        return failure();
      memref::CopyOp::create(rewriter, loc, *biasMem, *dst);
    } else {
      Value zero = materializeZeroLikeTensor(rewriter, loc, elemTy);
      if (!zero)
        return op->emitError("cinm.gemm bufferize: unsupported element type"),
               failure();
      (void)linalg::FillOp::create(rewriter, loc, ValueRange{zero},
                                   ValueRange{*dst});
    }

    cinm::GemmOp::create(rewriter, loc, *aMem, *bMem, Value(), *dst);

    Value t =
        bufferization::ToTensorOp::create(rewriter, loc, cRT, *dst, true, true);
    rewriter.replaceOp(op, t);
    return success();
  }
};

struct GemvBufferizableInterface
    : public bufferization::BufferizableOpInterface::ExternalModel<
          GemvBufferizableInterface, cinm::GemvOp> {

  bool bufferizesToMemoryRead(Operation *, OpOperand &,
                              const bufferization::AnalysisState &) const {
    return true;
  }
  bool bufferizesToMemoryWrite(Operation *, OpOperand &,
                               const bufferization::AnalysisState &) const {
    return false;
  }

  bufferization::AliasingValueList
  getAliasingValues(Operation *op, OpOperand &opnd,
                    const bufferization::AnalysisState &) const {
    return aliasOutWithResult<cinm::GemvOp>(op, opnd);
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const bufferization::BufferizationOptions &options,
                          bufferization::BufferizationState &state) const {
    auto gemv = cast<cinm::GemvOp>(op);
    Location loc = gemv.getLoc();

    Value aT = gemv.getLhs();
    Value xT = gemv.getRhs();
    auto yRT = cast<RankedTensorType>(gemv.getResult().getType());

    auto aMem = bufferization::getBuffer(rewriter, aT, options, state);
    auto xMem = bufferization::getBuffer(rewriter, xT, options, state);
    if (failed(aMem) || failed(xMem))
      return failure();

    auto dst = resolveGemmDst(gemv, rewriter, loc, yRT, options, state);
    if (failed(dst))
      return failure();

    if (Value biasT = gemv.getBias()) {
      auto biasMem = bufferization::getBuffer(rewriter, biasT, options, state);
      if (failed(biasMem))
        return failure();
      memref::CopyOp::create(rewriter, loc, *biasMem, *dst);
    } else {
      Value zero =
          materializeZeroLikeTensor(rewriter, loc, yRT.getElementType());
      if (!zero)
        return op->emitError("cinm.gemv bufferize: unsupported element type"),
               failure();
      (void)linalg::FillOp::create(rewriter, loc, ValueRange{zero},
                                   ValueRange{*dst});
    }

    cinm::GemvOp::create(rewriter, loc, *aMem, *xMem, Value(), *dst);

    Value yT =
        bufferization::ToTensorOp::create(rewriter, loc, yRT, *dst, true, true);
    rewriter.replaceOp(op, yT);
    return success();
  }
};

struct ElementwiseBufferizableInterface
    : public bufferization::BufferizableOpInterface::ExternalModel<
          ElementwiseBufferizableInterface, cinm::ElementwiseOp> {

  bool bufferizesToElementwiseAccess(Operation *,
                                     const bufferization::AnalysisState &,
                                     ArrayRef<OpOperand *>) const {
    return true;
  }
  bool bufferizesToMemoryRead(Operation *op, OpOperand &opnd,
                              const bufferization::AnalysisState &) const {
    auto eltwise = cast<cinm::ElementwiseOp>(op);
    return opnd.get() != eltwise.getOut();
  }
  bool bufferizesToMemoryWrite(Operation *op, OpOperand &opnd,
                               const bufferization::AnalysisState &) const {
    auto eltwise = cast<cinm::ElementwiseOp>(op);
    return opnd.get() == eltwise.getOut();
  }
  bufferization::AliasingValueList
  getAliasingValues(Operation *op, OpOperand &opnd,
                    const bufferization::AnalysisState &) const {
    if (opnd.get() == cast<cinm::ElementwiseOp>(op).getOut() &&
        op->getNumResults() > 0) {
      return {bufferization::AliasingValue(
          op->getResult(0), bufferization::BufferRelation::Equivalent, true)};
    }
    return {};
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const bufferization::BufferizationOptions &options,
                          bufferization::BufferizationState &state) const {
    auto add = cast<cinm::ElementwiseOp>(op);
    Location loc = add.getLoc();

    auto lhsMem =
        bufferization::getBuffer(rewriter, add.getLhs(), options, state);
    if (failed(lhsMem))
      return failure();

    Value rhsMem;
    if (add.getRhs()) {
      auto rhsBuf =
          bufferization::getBuffer(rewriter, add.getRhs(), options, state);
      if (failed(rhsBuf))
        return failure();
      rhsMem = *rhsBuf;
    }
    Value dst;
    if (add.getOut()) {
      dst = add.getOut();
      if (isa<TensorType>(dst.getType())) {
        auto dstBuf = bufferization::getBuffer(rewriter, dst, options, state);
        if (failed(dstBuf))
          return failure();
        dst = *dstBuf;
      }
    } else {
      dst = getReturnBuffer(rewriter, loc, add.getResult().getType());
    }

    cinm::ElementwiseOp::create(rewriter, loc, add.getKind(), *lhsMem, rhsMem,
                                dst);

    if (!add.getOut()) {
      Value outT = bufferization::ToTensorOp::create(
          rewriter, loc, add.getResult().getType(), dst, true, true);
      rewriter.replaceOp(op, outT);
    } else {
      rewriter.eraseOp(op);
    }
    return success();
  }
};
struct ReduceBufferizableInterface
    : public bufferization::BufferizableOpInterface::ExternalModel<
          ReduceBufferizableInterface, cinm::ReduceOp> {

  bool bufferizesToElementwiseAccess(Operation *,
                                     const bufferization::AnalysisState &,
                                     ArrayRef<OpOperand *>) const {
    return true;
  }
  bool bufferizesToMemoryRead(Operation *, OpOperand &,
                              const bufferization::AnalysisState &) const {
    return true;
  }
  bool bufferizesToMemoryWrite(Operation *, OpOperand &,
                               const bufferization::AnalysisState &) const {
    return false;
  }
  bufferization::AliasingValueList
  getAliasingValues(Operation *, OpOperand &,
                    const bufferization::AnalysisState &) const {
    return {};
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const bufferization::BufferizationOptions &options,
                          bufferization::BufferizationState &state) const {
    auto dq = cast<cinm::ReduceOp>(op);

    auto &input = dq.getInputMutable();
    auto inputBuf =
        bufferization::getBuffer(rewriter, input.get(), options, state);
    if (llvm::failed(inputBuf))
      return failure();
    dq.getInputMutable().set(*inputBuf);
    return success();
  }
};

struct QuantizeBufferizableInterface
    : public bufferization::BufferizableOpInterface::ExternalModel<
          QuantizeBufferizableInterface, cinm::QuantizeOp> {

  bool bufferizesToMemoryRead(Operation *, OpOperand &,
                              const bufferization::AnalysisState &) const {
    return true;
  }
  bool bufferizesToMemoryWrite(Operation *, OpOperand &,
                               const bufferization::AnalysisState &) const {
    return false;
  }
  bufferization::AliasingValueList
  getAliasingValues(Operation *, OpOperand &,
                    const bufferization::AnalysisState &) const {
    return {};
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const bufferization::BufferizationOptions &,
                          bufferization::BufferizationState &) const {
    auto q = cast<cinm::QuantizeOp>(op);
    Location loc = q.getLoc();

    auto srcT = q.getSrc();
    auto srcRT = cast<RankedTensorType>(srcT.getType());
    auto dstRT = cast<RankedTensorType>(q.getResult().getType());

    auto srcMR = bufferization::getMemRefTypeWithFullyDynamicLayout(srcRT);
    Value srcMem =
        bufferization::ToBufferOp::create(rewriter, loc, srcMR, srcT, true);

    auto dstMR = cast<MemRefType>(
        bufferization::getMemRefTypeWithStaticIdentityLayout(dstRT));
    SmallVector<Value> dynDims;
    for (int64_t i = 0, e = dstRT.getRank(); i < e; ++i)
      if (dstRT.isDynamicDim(i)) {
        Value ci = arith::ConstantIndexOp::create(rewriter, loc, i);
        dynDims.push_back(tensor::DimOp::create(rewriter, loc, srcT, ci));
      }
    Value dstMem = memref::AllocOp::create(rewriter, loc, dstMR, dynDims);

    FloatAttr scale = q.getScaleAttr();
    IntegerAttr zp = q.getZeroPointAttr();
    IntegerAttr axis = q.getAxisAttr();
    auto round = q.getRoundingAttr();
    auto narrow = q.getNarrowRangeAttr();

    cinm::QuantizeOp::create(rewriter, loc, Type(), srcMem, dstMem, scale, zp,
                             axis, round, narrow);

    Value dstT = bufferization::ToTensorOp::create(rewriter, loc, dstRT, dstMem,
                                                   true, true);
    rewriter.replaceOp(op, dstT);
    return success();
  }
};

struct DequantizeBufferizableInterface
    : public bufferization::BufferizableOpInterface::ExternalModel<
          DequantizeBufferizableInterface, cinm::DequantizeOp> {

  bool bufferizesToMemoryRead(Operation *, OpOperand &,
                              const bufferization::AnalysisState &) const {
    return true;
  }
  bool bufferizesToMemoryWrite(Operation *, OpOperand &,
                               const bufferization::AnalysisState &) const {
    return false;
  }
  bufferization::AliasingValueList
  getAliasingValues(Operation *, OpOperand &,
                    const bufferization::AnalysisState &) const {
    return {};
  }

  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const bufferization::BufferizationOptions &,
                          bufferization::BufferizationState &) const {
    auto dq = cast<cinm::DequantizeOp>(op);
    Location loc = dq.getLoc();

    auto srcT = dq.getSrc();
    auto srcRT = cast<RankedTensorType>(srcT.getType());
    auto dstRT = cast<RankedTensorType>(dq.getResult().getType());

    auto srcMR = bufferization::getMemRefTypeWithFullyDynamicLayout(srcRT);
    Value srcMem =
        bufferization::ToBufferOp::create(rewriter, loc, srcMR, srcT, true);

    auto dstMR = cast<MemRefType>(
        bufferization::getMemRefTypeWithStaticIdentityLayout(dstRT));
    SmallVector<Value> dynDims;
    for (int64_t i = 0, e = dstRT.getRank(); i < e; ++i)
      if (dstRT.isDynamicDim(i)) {
        Value ci = arith::ConstantIndexOp::create(rewriter, loc, i);
        dynDims.push_back(tensor::DimOp::create(rewriter, loc, srcT, ci));
      }
    Value dstMem = memref::AllocOp::create(rewriter, loc, dstMR, dynDims);

    FloatAttr scale = dq.getScaleAttr();
    IntegerAttr zp = dq.getZeroPointAttr();
    IntegerAttr axis = dq.getAxisAttr();

    cinm::DequantizeOp::create(rewriter, loc, Type(), srcMem, dstMem, scale, zp,
                               axis);

    Value dstT = bufferization::ToTensorOp::create(rewriter, loc, dstRT, dstMem,
                                                   true, true);
    rewriter.replaceOp(op, dstT);
    return success();
  }
};

} // namespace

void mlir::cinm::registerCinmBufferizableOpInterfaces(
    DialectRegistry &registry) {
  registry.addExtension<::mlir::cinm::CinmDialect>(+[](MLIRContext *ctx,
                                                       ::mlir::cinm::CinmDialect
                                                           *) {
    ::mlir::cinm::ComputeBlockOp::attachInterface<ComputeBufferizableInterface>(
        *ctx);
    ::mlir::cinm::ComputeOp::attachInterface<FlexComputeBufferizableInterface>(
        *ctx);
    ::mlir::cinm::GemmOp::attachInterface<GemmBufferizableInterface>(*ctx);
    ::mlir::cinm::GemvOp::attachInterface<GemvBufferizableInterface>(*ctx);
    ::mlir::cinm::ReduceOp::attachInterface<ReduceBufferizableInterface>(*ctx);
    ::mlir::cinm::ElementwiseOp::attachInterface<
        ElementwiseBufferizableInterface>(*ctx);
    ::mlir::cinm::QuantizeOp::attachInterface<QuantizeBufferizableInterface>(
        *ctx);
    ::mlir::cinm::DequantizeOp::attachInterface<
        DequantizeBufferizableInterface>(*ctx);
  });
}
