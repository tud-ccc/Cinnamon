//===- SpecializeTransfers.cpp - Narrow transfer ops to cheaper forms ----===//
//
// Emitters produce the general block form and this pass narrows it. See the
// pass description in Passes.td for the three rewrites and why they live
// here rather than in each emitter.
//
//===----------------------------------------------------------------------===//

#include <cinm-mlir/Dialect/UPMEM/IR/UPMEMOps.h>
#include <cinm-mlir/Dialect/UPMEM/Transforms/Passes.h>
#include <cinm-mlir/Utils/CinmUtils.h>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/TypeSwitch.h>
#include <mlir/Dialect/Affine/IR/AffineOps.h>
#include <mlir/Dialect/MemRef/IR/MemRef.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/IR/SymbolTable.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>

namespace mlir::upmem {

#define GEN_PASS_DEF_UPMEMSPECIALIZETRANSFERSPASS
#include <cinm-mlir/Dialect/UPMEM/Transforms/Passes.h.inc>

} // namespace mlir::upmem

using namespace mlir;

namespace {

/// The `upmem.static_alloc` a transfer op names, or null when the hierarchy
/// cannot be resolved statically.
template <class Op> upmem::StaticAllocOp getTargetBuffer(Op op) {
  upmem::DpuProgramOp program = op.getDpuProgram();
  if (!program)
    return {};
  return dyn_cast_or_null<upmem::StaticAllocOp>(
      SymbolTable::lookupSymbolIn(program, op.getDpuBufRefAttr().getAttr()));
}

/// Carry over the labels a transfer may have picked up (upmem.timing_tag and
/// the like) without touching the new op's own operands and attributes.
void inheritLabels(Operation *replacement, Operation *original) {
  replacement->setDiscardableAttrs(original->getDiscardableAttrDictionary());
}

/// A `memref.get_global` of a private constant of shape `shape` all of whose
/// elements are `uniform`, created once per (shape, value) in `module`.
Value materializeUniformConstant(RewriterBase &rewriter, Location loc,
                                 ModuleOp module, ArrayRef<int64_t> shape,
                                 TypedAttr uniform) {
  auto tileTy = MemRefType::get(shape, uniform.getType());
  // A splat DenseElementsAttr stores one element whatever the shape, so the
  // widening this pass does costs nothing until the backend materializes it.
  auto contents = DenseElementsAttr::get(
      RankedTensorType::get(shape, uniform.getType()), uniform);

  memref::GlobalOp global;
  for (auto candidate : module.getOps<memref::GlobalOp>()) {
    if (candidate.getConstant() && candidate.getType() == tileTy &&
        candidate.getInitialValueAttr() == contents) {
      global = candidate;
      break;
    }
  }

  if (!global) {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(module.getBody());
    global = memref::GlobalOp::create(
        rewriter, loc, "__upmem_broadcast_tile",
        /*sym_visibility=*/rewriter.getStringAttr("private"), tileTy, contents,
        /*constant=*/true, /*alignment=*/IntegerAttr{});
    SymbolTable(module).insert(global);
  }
  return memref::GetGlobalOp::create(rewriter, loc, tileTy,
                                     global.getSymNameAttr());
}

/// Scattering a value whose every element is the same constant puts that
/// constant everywhere the map reaches, so where each block came from stops
/// mattering: one broadcast of a constant the size of the target buffer
/// delivers the same bytes. The blocks a DPU receives are laid out back to
/// back in MRAM, which is what makes the widened constant the right shape.
template <class Op>
Operation *broadcastUniformValue(Op op, RewriterBase &rewriter) {
  std::optional<TypedAttr> uniform = getUniformValue(op.getHostBuffer());
  if (!uniform)
    return nullptr;

  upmem::StaticAllocOp target = getTargetBuffer(op);
  if (!target)
    return nullptr;
  MemRefType targetTy = target.getType();
  if (!targetTy.hasStaticShape() ||
      targetTy.getElementType() != uniform->getType())
    return nullptr;
  // A broadcast fills the buffer from its start, so the transfer has to be
  // the whole of it -- otherwise it would write bytes the scatter did not.
  // Padded slots count in full: the constant lands on the padding too, which
  // nothing reads.
  int64_t transferred = static_cast<int64_t>(op.getNumBlocksPerDpu()) *
                        static_cast<int64_t>(op.getTransferCount());
  if constexpr (std::is_same_v<Op, upmem::ScatterBlocksOp>)
    transferred = op.getDpuSpanInElements();
  if (targetTy.getNumElements() != transferred)
    return nullptr;

  rewriter.setInsertionPoint(op);
  Value tile = materializeUniformConstant(
      rewriter, op.getLoc(), op->template getParentOfType<ModuleOp>(),
      targetTy.getShape(), *uniform);
  auto broadcast = upmem::BroadcastOp::create(rewriter, op.getLoc(), tile,
                                              op.getDpuBufRefAttr(),
                                              op.getHierarchy(), op.getSlot());
  inheritLabels(broadcast, op);
  rewriter.eraseOp(op);
  return broadcast;
}

/// A map that ignores rank and DPU sends every DPU the same region. When that
/// region is the whole host buffer, starting at its first element, a
/// broadcast delivers it without widening anything.
Operation *broadcastWholeBuffer(upmem::ScatterOnArrayOp op,
                                RewriterBase &rewriter) {
  MemRefType hostTy = op.getHostBuffer().getType();
  if (!hostTy.hasStaticShape() ||
      hostTy.getNumElements() != static_cast<int64_t>(op.getTransferCount()))
    return nullptr;
  AffineMap map = op.getScatterMap();
  if (!map.isConstant() ||
      !llvm::all_of(map.getConstantResults(), [](int64_t v) { return v == 0; }))
    return nullptr;

  rewriter.setInsertionPoint(op);
  auto broadcast = upmem::BroadcastOp::create(
      rewriter, op.getLoc(), op.getHostBuffer(), op.getDpuBufRefAttr(),
      op.getHierarchy(), op.getSlot());
  inheritLabels(broadcast, op);
  rewriter.eraseOp(op);
  return broadcast;
}

/// Whether every DPU's blocks form a single run: the element offset of block
/// `b` is exactly `b` blocks past block 0, so the `numBlocksPerDpu` blocks are
/// adjacent and in order.
///
/// This has to hold for every `b`, not merely for the first step. A map whose
/// block dimension carries a `floordiv` or a `mod` -- which is what a leaf
/// holding several blocks produces, the block index splitting into a tasklet
/// part and a within-leaf part -- advances by one block inside a leaf and
/// jumps at each leaf boundary. Sampling `b = 0 -> 1` sees only the step
/// inside the first leaf and reads that as one run, collapsing a gather whose
/// per-DPU regions in fact overlap.
///
/// So the residual is checked over the whole block range instead, by
/// evaluating it at every block index.
///
/// Evaluating rather than simplifying, because these maps reach the block
/// index through a chain of floordivs and mods -- the compacted buffer's
/// index decomposed dimension by dimension -- whose terms telescope back to
/// `block * blockSize` only over the range. No amount of local rewriting
/// folds that to zero, so a symbolic residual refuses collapses that are
/// perfectly good, and the flat form is the one worth having.
///
/// Subtracting block 0 cancels the DPU term, so the residual is normally a
/// function of the block index alone and the sweep is one-dimensional. A
/// residual that still mentions the DPU is refused rather than swept over
/// both: it is rare, and the sweep would be the size of the workgroup.
bool blocksAreOneRun(AffineMap map, MemRefType hostTy, int64_t blockSize,
                     int64_t numBlocks) {
  /// How many block indices are worth evaluating. Generous next to the ~10
  /// blocks a transfer usually has, and small next to a pass's own runtime.
  constexpr int64_t kMaxBlocksToCheck = 1 << 20;
  if (numBlocks > kMaxBlocksToCheck)
    return false;

  FailureOr<AffineExpr> offset = linearizeToElementOffset(map, hostTy);
  if (failed(offset))
    return false;

  MLIRContext *ctx = map.getContext();
  SmallVector<AffineExpr> atZero;
  for (unsigned i = 0; i < map.getNumDims(); ++i)
    atZero.push_back(getAffineDimExpr(i, ctx));
  atZero[1] = getAffineConstantExpr(0, ctx);

  AffineExpr block = getAffineDimExpr(1, ctx);
  // Simplified so that the DPU term, which appears on both sides of the
  // subtraction, actually cancels rather than merely being cancellable.
  AffineExpr residual = simplifyAffineExpr(
      *offset - offset->replaceDims(atZero) - block * blockSize,
      map.getNumDims(), 0);

  bool mentionsDpu = false;
  residual.walk([&](AffineExpr e) {
    if (auto dim = dyn_cast<AffineDimExpr>(e))
      mentionsDpu |= dim.getPosition() == 0;
  });
  if (mentionsDpu)
    return false;

  SmallVector<AffineExpr> point(map.getNumDims(),
                                getAffineConstantExpr(0, ctx));
  for (int64_t b = 0; b < numBlocks; ++b) {
    point[1] = getAffineConstantExpr(b, ctx);
    auto value = dyn_cast<AffineConstantExpr>(
        simplifyAffineExpr(residual.replaceDims(point), 0, 0));
    if (!value || value.getValue() != 0)
      return false;
  }
  return true;
}

/// The (dpu, block) map with the block dimension pinned to its first
/// value: where the run starts.
AffineMap dropBlockDim(AffineMap map) {
  MLIRContext *ctx = map.getContext();
  SmallVector<AffineExpr> substitution{getAffineDimExpr(0, ctx),
                                       getAffineConstantExpr(0, ctx)};
  SmallVector<AffineExpr> results;
  for (AffineExpr e : map.getResults())
    results.push_back(e.replaceDims(substitution));
  return AffineMap::get(1, map.getNumSymbols(), results, ctx);
}

/// Adjacent, in-order blocks are one contiguous run, which the flat per-DPU
/// transfer moves in one go -- no scatter/gather descriptors needed.
template <class FlatOp, class BlockOp>
Operation *collapseBlocksToOneRun(BlockOp op, RewriterBase &rewriter) {
  // Padded slots are not one run on the DPU side, whatever the host side is.
  if (op.getSlotPaddingElements() > 0)
    return nullptr;
  MemRefType hostTy = op.getHostBuffer().getType();
  int64_t blockSize = op.getTransferCount();
  int64_t total = static_cast<int64_t>(op.getNumBlocksPerDpu()) * blockSize;
  if (op.getNumBlocksPerDpu() > 1 &&
      !blocksAreOneRun(op.getScatterMap(), hostTy, blockSize,
                       op.getNumBlocksPerDpu()))
    return nullptr;
  // The flat form's own contract: the whole run must be contiguous, which a
  // one-block-at-a-time transfer never had to be.
  int64_t contiguous = getContiguousSuffixSize(hostTy);
  if (contiguous >= 0 && total > contiguous)
    return nullptr;

  rewriter.setInsertionPoint(op);
  auto flat =
      FlatOp::create(rewriter, op.getLoc(), op.getHostBuffer(),
                     op.getDpuBufRefAttr(), rewriter.getI64IntegerAttr(total),
                     AffineMapAttr::get(dropBlockDim(op.getScatterMap())),
                     op.getHierarchy(), op.getSlot());
  inheritLabels(flat, op);
  rewriter.eraseOp(op);
  return flat;
}

/// Broadcasting a widened uniform constant, for either form a scatter can
/// take. Tried before collapsing: a transfer that qualifies does not care
/// whether its blocks happened to be adjacent.
template <class Op> struct BroadcastUniformValue : OpRewritePattern<Op> {
  using OpRewritePattern<Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(Op op,
                                PatternRewriter &rewriter) const override {
    return success(broadcastUniformValue(op, rewriter) != nullptr);
  }
};

struct BroadcastWholeBuffer : OpRewritePattern<upmem::ScatterOnArrayOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(upmem::ScatterOnArrayOp op,
                                PatternRewriter &rewriter) const override {
    return success(broadcastWholeBuffer(op, rewriter) != nullptr);
  }
};

template <class FlatOp, class BlockOp>
struct CollapseBlocksToOneRun : OpRewritePattern<BlockOp> {
  using OpRewritePattern<BlockOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(BlockOp op,
                                PatternRewriter &rewriter) const override {
    return success(collapseBlocksToOneRun<FlatOp>(op, rewriter) != nullptr);
  }
};

} // namespace

/// Move a broadcast scalar from MRAM into WRAM, where the kernel loads it
/// directly.
///
/// `alloc` qualifies when it is a named MRAM buffer of at most one DMA
/// granule, written from the host by broadcasts only, and read in the kernel
/// only whole, by `local_transfer`s into private WRAM copies that are only
/// loaded from. It then becomes a `__host` WRAM symbol the broadcasts write
/// instead, and the copies' loads read it: the per-tasklet DMA and the copy
/// go, and the broadcast itself is cheaper -- on 2048 DPUs, 84 us into WRAM
/// against 151 us into MRAM.
LogicalResult promoteBroadcastScalar(upmem::StaticAllocOp alloc,
                                     ArrayRef<upmem::BroadcastOp> writers,
                                     bool otherHostUses) {
  constexpr int64_t kGranuleBytes = 8;
  MemRefType type = alloc.getBuffer().getType();
  if (alloc.isWram() || !alloc.getSymName() || alloc.getNumSlots() > 1 ||
      !type.hasStaticShape() || otherHostUses || writers.empty())
    return failure();
  int64_t bytes = type.getNumElements() * type.getElementTypeBitWidth() / 8;
  if (bytes == 0 || bytes > kGranuleBytes)
    return failure();

  SmallVector<std::pair<upmem::LocalTransferOp, memref::AllocaOp>> copies;
  for (Operation *user : alloc.getBuffer().getUsers()) {
    auto transfer = dyn_cast<upmem::LocalTransferOp>(user);
    if (!transfer || transfer.getSource() != alloc.getBuffer())
      return failure();
    auto copy = transfer.getTarget().getDefiningOp<memref::AllocaOp>();
    if (!copy || copy.getType().getShape() != type.getShape() ||
        copy.getType().getElementType() != type.getElementType())
      return failure();
    for (Operation *copyUser : copy->getUsers())
      if (copyUser != transfer &&
          !isa<memref::LoadOp, affine::AffineLoadOp>(copyUser))
        return failure();
    copies.push_back({transfer, copy});
  }

  MLIRContext *ctx = alloc.getContext();
  auto wram = upmem::DpuMemSpaceAttr::get(ctx, upmem::DpuMemSpace::WRAM);
  alloc.setMemSpaceAttr(wram);
  alloc.getBuffer().setType(MemRefType::get(
      type.getShape(), type.getElementType(), type.getLayout(), wram));
  for (auto [transfer, copy] : copies) {
    transfer.erase();
    copy.getResult().replaceAllUsesWith(alloc.getBuffer());
    copy.erase();
  }
  return success();
}

struct UpmemSpecializeTransfersPass
    : public upmem::impl::UpmemSpecializeTransfersPassBase<
          UpmemSpecializeTransfersPass> {
  using UpmemSpecializeTransfersPassBase::UpmemSpecializeTransfersPassBase;

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    // Gathers never narrow to a broadcast: two DPUs writing one host region
    // is a race, not a broadcast.
    patterns.add<
        CollapseBlocksToOneRun<upmem::ScatterOnArrayOp, upmem::ScatterBlocksOp>,
        CollapseBlocksToOneRun<upmem::GatherFromArrayOp,
                               upmem::GatherBlocksOp>>(&getContext());
    if (useBcXferCodegen)
      patterns.add<BroadcastUniformValue<upmem::ScatterBlocksOp>,
                   BroadcastUniformValue<upmem::ScatterOnArrayOp>,
                   BroadcastWholeBuffer>(&getContext());

    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      return signalPassFailure();

    // Which host ops write or read each named DPU buffer: a scalar moves to
    // WRAM only when broadcasts are all that touch it from the host.
    llvm::DenseMap<Operation *, SmallVector<upmem::BroadcastOp>> broadcasts;
    llvm::DenseSet<Operation *> otherHostUses;
    getOperation()->walk([&](Operation *op) {
      auto note = [&](auto transfer) {
        if (upmem::StaticAllocOp alloc = getTargetBuffer(transfer)) {
          if constexpr (std::is_same_v<decltype(transfer), upmem::BroadcastOp>)
            broadcasts[alloc].push_back(transfer);
          else
            otherHostUses.insert(alloc);
        }
      };
      llvm::TypeSwitch<Operation *>(op)
          .Case<upmem::BroadcastOp, upmem::ScatterOnArrayOp,
                upmem::ScatterBlocksOp, upmem::GatherFromArrayOp,
                upmem::GatherBlocksOp>(note);
    });
    SmallVector<upmem::StaticAllocOp> allocs;
    getOperation()->walk(
        [&](upmem::StaticAllocOp alloc) { allocs.push_back(alloc); });
    for (upmem::StaticAllocOp alloc : allocs)
      (void)promoteBroadcastScalar(alloc, broadcasts.lookup(alloc),
                                   otherHostUses.contains(alloc));

    if (useSgXferCodegen)
      return;
    // The scatter/gather transfer API is off, so every block form was
    // supposed to have been made flat -- either here, or by packing the host
    // buffer upstream (--cnm-ensure-scatter-gather-contiguous). One that
    // survived would otherwise be silently collapsed into a transfer of the
    // wrong bytes.
    getOperation()->walk([&](Operation *op) {
      if (isa<upmem::ScatterBlocksOp, upmem::GatherBlocksOp>(op)) {
        op->emitOpError("cannot be narrowed to a single per-DPU block, but "
                        "the scatter/gather transfer API is disabled; its "
                        "host buffer needed packing upstream");
        signalPassFailure();
      }
    });
  }
};
