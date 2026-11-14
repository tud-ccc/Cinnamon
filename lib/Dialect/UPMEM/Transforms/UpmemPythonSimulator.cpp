#include "SimulatorBase.h"
#include "cinm-mlir/Dialect/UPMEM/IR/UPMEMAttributes.h"
#include "cinm-mlir/Dialect/UPMEM/IR/UPMEMOps.h"
#include "cinm-mlir/Utils/Scheduling/SchedulingSupport.h"
#include "upmem_cost_model/Types.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Support/Debug.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/Path.h>
#include <llvm/Support/raw_ostream.h>

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/MemRef/IR/MemRef.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/Utils/IndexingUtils.h>
#include <mlir/Dialect/Utils/StaticValueUtils.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/Operation.h>
#include <mlir/IR/Value.h>

#include <upmem_cost_model/ProgramBuilder.h>

#include <atomic>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#define DEBUG_TYPE "cinm-inference"

using namespace mlir;
using namespace upmem;
using mlir::cinm::utils::Maybe;
using upmem_cm::ArithOp;
using upmem_cm::DType;
using upmem_cm::MemSpace;
using upmem_cm::ProgramBuilder;

namespace {

struct SubviewInfo {
  ProgramBuilder::BufId buf_id;
  bool iv_indexed;
  int64_t n_elems;
};

struct DpuTranslator {
  ProgramBuilder &builder;
  llvm::DenseMap<Value, ProgramBuilder::BufId> buf_map;
  llvm::DenseMap<Value, ProgramBuilder::ValId> val_map;
  llvm::DenseMap<Value, SubviewInfo> sv_map;
  llvm::SmallVector<Value, 4> iv_stack;
  int buf_ctr = 0;
  /// Set when a loop's trip count could not be resolved statically. The
  /// translated program is truncated at that loop, so its cost is not a cost
  /// at all and the caller must refuse it rather than report it.
  bool unresolvedTripCount = false;
  /// The first op with results that has no translation. A value left
  /// unmapped silently takes every op downstream of it out of the price --
  /// an unhandled `arith.extsi` used to drop the multiply, the add and the
  /// store of every i8 kernel, pricing it at its loads alone -- so an unknown
  /// op refuses the program instead, like an unresolved trip count.
  std::string unsupportedOp;
  /// The WRAM stack the spilled values of a loop are reloaded from, declared
  /// on the first loop that spills (emitSpillReloads).
  std::optional<ProgramBuilder::BufId> stackBuf;

  explicit DpuTranslator(ProgramBuilder &b) : builder(b) {}

  // ── Type helpers ──────────────────────────────────────────────────────────

  upmem_cm::DType mlirTypeToDtype(Type ty) {
    if (ty.isF32())
      return upmem_cm::DType::F32;
    if (ty.isF64())
      return upmem_cm::DType::F64;
    // F16/BF16 → F32 (UPMEM cost model has no 16-bit float type)
    if (ty.isF16() || ty.isBF16())
      return upmem_cm::DType::F32;
    if (auto it = dyn_cast<IntegerType>(ty)) {
      unsigned w = it.getWidth();
      bool s = !it.isUnsigned();
      if (w == 8)
        return s ? upmem_cm::DType::I8 : upmem_cm::DType::U8;
      if (w == 16)
        return s ? upmem_cm::DType::I16 : upmem_cm::DType::U16;
      if (w == 32)
        return s ? upmem_cm::DType::I32 : upmem_cm::DType::U32;
      if (w == 64)
        return s ? upmem_cm::DType::I64 : upmem_cm::DType::U64;
    }
    return upmem_cm::DType::I64; // index or unknown
  }

  MemSpace memSpaceOf(MemRefType mrt) {
    if (auto attr = dyn_cast_or_null<DpuMemSpaceAttr>(mrt.getMemorySpace()))
      if (attr.getValue() == DpuMemSpace::MRAM)
        return MemSpace::MRAM;
    return MemSpace::WRAM;
  }

  // ── Helpers ───────────────────────────────────────────────────────────────

  bool ivIndexedIn(ValueRange values) {
    if (iv_stack.empty())
      return false;
    Value iv = iv_stack.back();
    for (Value v : values)
      if (v == iv)
        return true;
    return false;
  }

  /// `hi - lo`, when that difference is a compile-time constant.
  ///
  /// The endpoints themselves need not be. Tiling emits loops whose bounds
  /// both move with an enclosing induction variable while their difference
  /// stays fixed -- `%ub = arith.addi %lb, %cK` -- and it is the difference,
  /// not the endpoints, that sets the trip count.
  std::optional<int64_t> constantDelta(Value hi, Value lo) {
    if (auto cHi = getConstantIntValue(hi))
      if (auto cLo = getConstantIntValue(lo))
        return *cHi - *cLo;
    if (auto add = hi.getDefiningOp<arith::AddIOp>()) {
      if (add.getLhs() == lo)
        return getConstantIntValue(add.getRhs());
      if (add.getRhs() == lo)
        return getConstantIntValue(add.getLhs());
    }
    return std::nullopt;
  }

  /// The loop's trip count, or nothing when it cannot be resolved statically.
  ///
  /// A count that cannot be resolved is refused rather than guessed. Standing
  /// in a placeholder is what makes a mispriced kernel indistinguishable from
  /// a cheap one, and the caller already has a failure path for questions the
  /// models cannot answer.
  std::optional<int64_t> getTripCount(scf::ForOp forOp) {
    std::optional<int64_t> step = getConstantIntValue(forOp.getStep());
    if (!step || *step <= 0)
      return std::nullopt;
    std::optional<int64_t> delta =
        constantDelta(forOp.getUpperBound(), forOp.getLowerBound());
    if (!delta)
      return std::nullopt;
    if (*delta <= 0)
      return 0;
    return (*delta + *step - 1) / *step;
  }

  // ── Per-op translation ────────────────────────────────────────────────────

  void translatePwramAlloc(memref::AllocaOp op) {
    auto mrt = op.getType();
    std::string name = "wram_" + std::to_string(buf_ctr++);
    buf_map[op.getResult()] = builder.addBuffer(
        name, MemSpace::WRAM, mlirTypeToDtype(mrt.getElementType()));
  }

  void translateStaticAlloc(StaticAllocOp op) {
    auto mrt = llvm::cast<MemRefType>(op.getBuffer().getType());
    std::string name = op.getSymName() ? op.getSymName()->str()
                                       : ("buf_" + std::to_string(buf_ctr++));
    buf_map[op.getBuffer()] = builder.addBuffer(
        name, memSpaceOf(mrt), mlirTypeToDtype(mrt.getElementType()));
  }

  void translateTaskletDim(TaskletDimOp op) {
    // tid is not a loop IV; store a dummy const so downstream val_map lookups
    // can still find it without crashing (e.g. when tid feeds a BinOp)
    val_map[op.getResult()] = builder.createConst(0, upmem_cm::DType::I64);
  }

  void translateSubView(memref::SubViewOp op) {
    auto srcIt = buf_map.find(op.getSource());
    if (srcIt == buf_map.end())
      return;

    bool iv_indexed = false;
    for (OpFoldResult off : op.getMixedOffsets())
      if (auto v = off.dyn_cast<Value>())
        if (ivIndexedIn({v})) {
          iv_indexed = true;
          break;
        }

    int64_t n = 1;
    for (OpFoldResult sz : op.getMixedSizes())
      if (auto cv = getConstantIntValue(sz))
        n *= *cv;

    sv_map[op.getResult()] = {srcIt->second, iv_indexed, n};
  }

  void translateExpandShape(memref::ExpandShapeOp op) {
    auto srcIt = buf_map.find(op.getSrc());
    if (srcIt != buf_map.end()) {
      bool iv_indexed = false;
      int64_t n = computeProduct(op.getStaticOutputShape());

      sv_map[op.getResult()] = {srcIt->second, iv_indexed, n};
      return;
    }

    auto subv = sv_map.find(op.getSrc());
    if (subv == sv_map.end()) {
      return;
    }

    sv_map[op.getResult()] = subv->second;
    return;
  }

  /// A collapsed buffer is the same bytes, so subviews of it address the
  /// buffer it collapses.
  void translateCollapseShape(memref::CollapseShapeOp op) {
    if (auto srcIt = buf_map.find(op.getSrc()); srcIt != buf_map.end()) {
      buf_map[op.getResult()] = srcIt->second;
      return;
    }
    if (auto subv = sv_map.find(op.getSrc()); subv != sv_map.end())
      sv_map[op.getResult()] = subv->second;
  }

  void translateReinterpretCast(memref::ReinterpretCastOp op) {
    bool iv_indexed = false;
    for (OpFoldResult off : op.getMixedOffsets())
      if (auto v = off.dyn_cast<Value>())
        if (ivIndexedIn({v})) {
          iv_indexed = true;
          break;
        }

    int64_t n = 1;
    for (OpFoldResult sz : op.getMixedSizes())
      if (auto cv = getConstantIntValue(sz))
        n *= *cv;

    if (auto srcIt = buf_map.find(op.getSource()); srcIt != buf_map.end()) {
      sv_map[op.getResult()] = {srcIt->second, iv_indexed, n};
      return;
    }

    if (auto subv = sv_map.find(op.getSource()); subv != sv_map.end()) {
      iv_indexed |= subv->second.iv_indexed;
      sv_map[op.getResult()] = {subv->second.buf_id, iv_indexed, n};
      return;
    }
  }

  void translateLocalTransfer(LocalTransferOp op) {
    Value srcVal = op.getSource();
    Value dstVal = op.getTarget();

    ProgramBuilder::BufId srcId = 0, dstId = 0;
    bool src_iv = false, dst_iv = false;
    int64_t n_elems = 1;

    if (sv_map.count(srcVal)) {
      auto &sv = sv_map.at(srcVal);
      srcId = sv.buf_id;
      src_iv = sv.iv_indexed;
      n_elems = sv.n_elems;
    } else if (buf_map.count(srcVal)) {
      srcId = buf_map.at(srcVal);
      if (auto mrt = dyn_cast<MemRefType>(srcVal.getType()))
        if (mrt.hasStaticShape())
          n_elems = mrt.getNumElements();
    } else {
      LLVM_DEBUG(llvm::dbgs() << "[upmem-cpp-sim] transfer: unknown src\n");
      op->dump();
      op->getParentOfType<DpuProgramOp>()->dump();
      return;
    }

    if (sv_map.count(dstVal)) {
      auto &sv = sv_map.at(dstVal);
      dstId = sv.buf_id;
      dst_iv = sv.iv_indexed;
    } else if (buf_map.count(dstVal)) {
      dstId = buf_map.at(dstVal);
    } else {
      LLVM_DEBUG(llvm::dbgs() << "[upmem-cpp-sim] transfer: unknown dst\n");
      return;
    }

    builder.createTransfer(srcId, dstId, n_elems, src_iv, dst_iv);
  }

  void translateConstant(arith::ConstantOp op) {
    upmem_cm::DType dtype = mlirTypeToDtype(op.getType());
    int64_t raw = 0;
    if (auto ia = dyn_cast<IntegerAttr>(op.getValue()))
      raw = ia.getInt();
    else if (auto fa = dyn_cast<FloatAttr>(op.getValue()))
      raw = static_cast<int64_t>(fa.getValueAsDouble());
    val_map[op.getResult()] = builder.createConst(raw, dtype);
  }

  void translateLoad(memref::LoadOp op) {
    auto it = buf_map.find(op.getMemRef());
    if (it == buf_map.end())
      return;
    val_map[op.getResult()] =
        builder.createLoad(it->second, ivIndexedIn(op.getIndices()));
  }

  void translateStore(memref::StoreOp op) {
    auto bufIt = buf_map.find(op.getMemRef());
    if (bufIt == buf_map.end())
      return;
    auto valIt = val_map.find(op.getValue());
    if (valIt == val_map.end())
      return;
    builder.createStore(bufIt->second, valIt->second,
                        ivIndexedIn(op.getIndices()));
  }

  void translateBinArith(Value result, Value lhs, Value rhs, ArithOp op,
                         DType dtype) {
    auto lit = val_map.find(lhs);
    auto rit = val_map.find(rhs);
    if (lit == val_map.end() || rit == val_map.end())
      return;
    val_map[result] = builder.createArith(op, dtype, lit->second, rit->second);
  }

  void translateBinArith(Value result, Value lhs, Value rhs, ArithOp op) {
    translateBinArith(result, lhs, rhs, op, mlirTypeToDtype(result.getType()));
  }

  /// A type conversion costs nothing on the DPU: a sign extension is folded
  /// into the load or the multiply (`lbs`, `mul_sl_sl`), an index cast is a
  /// no-op on a 32-bit machine. The result stands for the same value.
  void translateAlias(Value from, Value to) {
    auto it = val_map.find(from);
    if (it != val_map.end())
      val_map[to] = it->second;
  }

  /// The integer type the operand was extended from, when `v` is a sign or
  /// zero extension of a type of at most 16 bits; the operand's own type
  /// otherwise.
  static IntegerType narrowSource(Value v) {
    Value src = v;
    if (auto ext = v.getDefiningOp<arith::ExtSIOp>())
      src = ext.getIn();
    else if (auto ext = v.getDefiningOp<arith::ExtUIOp>())
      src = ext.getIn();
    auto ty = dyn_cast<IntegerType>(src.getType());
    if (ty && ty.getWidth() <= 16)
      return ty;
    return dyn_cast<IntegerType>(v.getType());
  }

  /// A 32-bit multiply is a library call on the DPU, but one whose operands
  /// are both extended from 8 or 16 bits is a single `mul_sl_sl`-class
  /// instruction: the DPU compiler sees through the extensions. Price it at
  /// the wider source type, so an i8 x i8 -> i32 kernel is not charged the
  /// call.
  DType mulDtype(arith::MulIOp op) {
    IntegerType l = narrowSource(op.getLhs()), r = narrowSource(op.getRhs());
    auto resTy = dyn_cast<IntegerType>(op.getType());
    if (!l || !r || !resTy || l.getWidth() > 16 || r.getWidth() > 16)
      return mlirTypeToDtype(op.getType());
    bool anySigned = op.getLhs().getDefiningOp<arith::ExtSIOp>() ||
                     op.getRhs().getDefiningOp<arith::ExtSIOp>() ||
                     l.isSigned() || r.isSigned();
    unsigned w = std::max(l.getWidth(), r.getWidth());
    if (w <= 8)
      return anySigned ? DType::I8 : DType::U8;
    return anySigned ? DType::I16 : DType::U16;
  }

  // Detect reduction: for iter_args(%acc = %init) { %s = addf %acc, %compute;
  // yield %s } followed immediately by memref.store %forResult, %accBuf[...].
  // If detected, emits beginLoop + body + the accumulating arith op + endLoop,
  // and maps the loop result so the following store is translated normally.
  bool tryTranslateReduction(scf::ForOp forOp, int64_t trips) {
    if (forOp.getNumRegionIterArgs() != 1)
      return false;

    auto yieldOp = dyn_cast<scf::YieldOp>(forOp.getBody()->getTerminator());
    if (!yieldOp || yieldOp.getNumOperands() != 1)
      return false;

    Value yielded = yieldOp.getOperands()[0];
    Operation *addOp = yielded.getDefiningOp();
    if (!addOp || !isa<arith::AddFOp, arith::AddIOp>(addOp))
      return false;

    BlockArgument iterArg = forOp.getRegionIterArgs()[0];
    Value addLhs = addOp->getOperand(0), addRhs = addOp->getOperand(1);
    Value computeVal;
    if (addLhs == iterArg)
      computeVal = addRhs;
    else if (addRhs == iterArg)
      computeVal = addLhs;
    else
      return false;

    Value forResult = forOp.getResult(0);
    if (!forResult.hasOneUse())
      return false;
    auto storeOp = dyn_cast<memref::StoreOp>(*forResult.user_begin());
    if (!storeOp)
      return false;

    if (!buf_map.count(storeOp.getMemRef()))
      return false;

    iv_stack.push_back(forOp.getInductionVar());
    builder.beginLoop(0, trips, 1);

    for (Operation &op : *forOp.getBody()) {
      if (&op == addOp || isa<scf::YieldOp>(&op))
        continue;
      translateOp(op);
    }

    // The accumulator is an scf.for iter_arg -- a register, not memory -- so
    // the only per-iteration cost is the arithmetic.
    auto cvIt = val_map.find(computeVal);
    if (cvIt != val_map.end()) {
      auto initIt = val_map.find(forOp.getInitArgs()[0]);
      ProgramBuilder::ValId accVal =
          initIt != val_map.end() ? initIt->second : cvIt->second;
      val_map[forResult] = builder.createArith(
          ArithOp::ADD, mlirTypeToDtype(forResult.getType()), accVal,
          cvIt->second);
    }

    builder.endLoop();
    iv_stack.pop_back();
    return true;
  }

  void translateFor(scf::ForOp forOp) {
    std::optional<int64_t> trips = getTripCount(forOp);
    if (!trips) {
      LLVM_DEBUG(llvm::dbgs() << "upmem: unresolved trip count for " << forOp
                              << "; refusing to price this kernel\n");
      unresolvedTripCount = true;
      return;
    }

    if (tryTranslateReduction(forOp, *trips))
      return;

    // Loop-carried values are registers: an iter_arg starts as its init
    // value, and after the loop each result is what the last iteration
    // yielded. Both have to be mapped, since translateBinArith skips an op
    // whose operand it does not know -- and with it everything computed from
    // that op, which for an accumulator is the whole reduction.
    for (auto [arg, init] :
         llvm::zip_equal(forOp.getRegionIterArgs(), forOp.getInitArgs())) {
      auto it = val_map.find(init);
      val_map[arg] =
          it != val_map.end()
              ? it->second
              : builder.createConst(0, mlirTypeToDtype(arg.getType()));
    }

    iv_stack.push_back(forOp.getInductionVar());
    builder.beginLoop(0, *trips, 1);
    emitSpillReloads(forOp);

    for (Operation &op : *forOp.getBody()) {
      if (isa<scf::YieldOp>(&op))
        continue;
      translateOp(op);
    }

    builder.endLoop();
    iv_stack.pop_back();

    auto yield = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
    for (auto [result, yielded] :
         llvm::zip_equal(forOp.getResults(), yield.getOperands())) {
      auto it = val_map.find(yielded);
      if (it != val_map.end())
        val_map[result] = it->second;
    }
  }

  /// The registers the values an innermost loop keeps live can occupy: the
  /// DPU's 24, less the stack pointer, the return address and the address
  /// and index temporaries of the body. On the class-20 GEMV of Llama 3.1
  /// 8B at 128 DPUs, whose row loop uses 263 values computed before it, the
  /// compiled loop reloads 240 of them from the stack every trip.
  static constexpr unsigned kValueRegisters = 16;

  /// What register pressure costs an innermost loop. The values its body
  /// uses but does not compute -- hoisted loads such as a register-tiled
  /// input slice, and its loop-carried accumulators -- are registers in the
  /// IR, and free to use. Beyond kValueRegisters of them, the register
  /// allocator spills the rest, and every use of a spilled value becomes a
  /// WRAM load from the stack. A spilled value is not chosen here: each use
  /// is charged a reload with the probability that its value is one of
  /// those spilled. With 8-bit operands a multiply-accumulate is three
  /// instructions, so a reload per use adds a third; the class-20 GEMVs of
  /// Llama 3.1 8B ran 1.3-1.6x slower than priced without it.
  void emitSpillReloads(scf::ForOp forOp) {
    bool innermost =
        !forOp.getBody()
             ->walk([](scf::ForOp) { return WalkResult::interrupt(); })
             .wasInterrupted();
    if (!innermost)
      return;
    llvm::DenseSet<Value> liveIns;
    int64_t uses = 0;
    forOp.getBody()->walk([&](Operation *op) {
      for (Value v : op->getOperands()) {
        if (forOp->isAncestor(v.getParentBlock()->getParentOp()) ||
            isa<MemRefType>(v.getType()) ||
            v.getDefiningOp<arith::ConstantOp>())
          continue;
        liveIns.insert(v);
        if (val_map.count(v))
          ++uses;
      }
    });
    uint64_t live = liveIns.size() + forOp.getNumRegionIterArgs();
    if (live <= kValueRegisters)
      return;
    int64_t reloads = std::llround(static_cast<double>(uses) *
                                   (live - kValueRegisters) / live);
    if (reloads <= 0)
      return;
    if (!stackBuf)
      stackBuf = builder.addBuffer("stack", MemSpace::WRAM, DType::I32);
    for (int64_t i = 0; i < reloads; ++i)
      builder.createLoad(*stackBuf);
  }

  void translateIf(scf::IfOp ifOp) {
    if (auto attr =
            ifOp->getAttrOfType<DenseI8ArrayAttr>("upmem_cm.const_tasklets")) {
      std::vector<int> allowedTasklets;
      allowedTasklets.reserve(attr.size());
      for (auto tid : attr.asArrayRef()) {
        allowedTasklets.push_back(tid);
      }
      builder.beginIfThread(std::move(allowedTasklets));
      for (Operation &op : ifOp.getThenRegion().front()) {
        if (isa<scf::YieldOp>(&op))
          continue;
        translateOp(op);
      }
      builder.endIfThread();
      return;
    }

    // Approximation: translate the then-block as unconditional.
    for (Operation &op : ifOp.getThenRegion().front()) {
      if (isa<scf::YieldOp>(&op))
        continue;
      translateOp(op);
    }
  }

  void translateOp(Operation &op) {
    if (auto o = dyn_cast<memref::AllocaOp>(&op))
      translatePwramAlloc(o);
    else if (auto o = dyn_cast<StaticAllocOp>(&op))
      translateStaticAlloc(o);
    else if (auto o = dyn_cast<TaskletDimOp>(&op))
      translateTaskletDim(o);
    else if (auto o = dyn_cast<memref::SubViewOp>(&op))
      translateSubView(o);
    else if (auto o = dyn_cast<memref::ExpandShapeOp>(&op))
      translateExpandShape(o);
    else if (auto o = dyn_cast<memref::CollapseShapeOp>(&op))
      translateCollapseShape(o);
    else if (auto o = dyn_cast<memref::ReinterpretCastOp>(&op))
      translateReinterpretCast(o);
    else if (auto o = dyn_cast<LocalTransferOp>(&op))
      translateLocalTransfer(o);
    else if (auto o = dyn_cast<arith::ConstantOp>(&op))
      translateConstant(o);
    else if (auto o = dyn_cast<memref::LoadOp>(&op))
      translateLoad(o);
    else if (auto o = dyn_cast<memref::StoreOp>(&op))
      translateStore(o);
    else if (auto o = dyn_cast<arith::AddFOp>(&op))
      translateBinArith(o.getResult(), o.getLhs(), o.getRhs(), ArithOp::ADD);
    else if (auto o = dyn_cast<arith::AddIOp>(&op))
      translateBinArith(o.getResult(), o.getLhs(), o.getRhs(), ArithOp::ADD);
    else if (auto o = dyn_cast<arith::MulFOp>(&op))
      translateBinArith(o.getResult(), o.getLhs(), o.getRhs(), ArithOp::MUL);
    else if (auto o = dyn_cast<arith::MulIOp>(&op))
      translateBinArith(o.getResult(), o.getLhs(), o.getRhs(), ArithOp::MUL,
                        mulDtype(o));
    else if (auto o = dyn_cast<arith::SubFOp>(&op))
      translateBinArith(o.getResult(), o.getLhs(), o.getRhs(), ArithOp::SUB);
    else if (auto o = dyn_cast<arith::SubIOp>(&op))
      translateBinArith(o.getResult(), o.getLhs(), o.getRhs(), ArithOp::SUB);
    else if (auto o = dyn_cast<arith::DivFOp>(&op))
      translateBinArith(o.getResult(), o.getLhs(), o.getRhs(), ArithOp::DIV);
    else if (auto o = dyn_cast<arith::DivUIOp>(&op))
      translateBinArith(o.getResult(), o.getLhs(), o.getRhs(), ArithOp::DIV);
    else if (auto o = dyn_cast<arith::DivSIOp>(&op))
      translateBinArith(o.getResult(), o.getLhs(), o.getRhs(), ArithOp::DIV);
    else if (auto o = dyn_cast<arith::RemUIOp>(&op))
      translateBinArith(o.getResult(), o.getLhs(), o.getRhs(), ArithOp::DIV);
    else if (auto o = dyn_cast<arith::RemSIOp>(&op))
      translateBinArith(o.getResult(), o.getLhs(), o.getRhs(), ArithOp::DIV);
    else if (isa<arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp,
                 arith::IndexCastOp, arith::IndexCastUIOp, arith::BitcastOp>(
                 &op))
      translateAlias(op.getOperand(0), op.getResult(0));
    // A compare is one ALU instruction on the operands' width; the DPU has
    // no separate flag-setting cost. The i1 result must not pick the type,
    // which would fall through to I64.
    else if (auto o = dyn_cast<arith::CmpIOp>(&op))
      translateBinArith(o.getResult(), o.getLhs(), o.getRhs(), ArithOp::SUB,
                        mlirTypeToDtype(o.getLhs().getType()));
    // A select is a conditional move: one instruction on the chosen values.
    else if (auto o = dyn_cast<arith::SelectOp>(&op))
      translateBinArith(o.getResult(), o.getTrueValue(), o.getFalseValue(),
                        ArithOp::ADD);
    // Shifts, bit operations and min/max are single ALU instructions too.
    else if (isa<arith::AndIOp, arith::OrIOp, arith::XOrIOp, arith::ShLIOp,
                 arith::ShRUIOp, arith::ShRSIOp, arith::MinSIOp, arith::MaxSIOp,
                 arith::MinUIOp, arith::MaxUIOp>(&op))
      translateBinArith(op.getResult(0), op.getOperand(0), op.getOperand(1),
                        ArithOp::ADD);
    else if (auto o = dyn_cast<scf::ForOp>(&op))
      translateFor(o);
    else if (auto o = dyn_cast<scf::IfOp>(&op))
      translateIf(o);
    else if (auto o = dyn_cast<upmem::BarrierOp>(&op))
      builder.createBarrier();
    else if (op.getNumResults() > 0 && unsupportedOp.empty()) {
      unsupportedOp = op.getName().getStringRef().str();
      LLVM_DEBUG(llvm::dbgs() << "[upmem-cpp-sim] no translation for " << op
                              << "; refusing to price this kernel\n");
    }
    // Ops without results and without a case (a yield, a free) cost nothing.
  }

  void translateProgram(DpuProgramOp prog) {
    Region &body = prog.getBody();
    if (body.empty() || body.front().empty())
      return;
    for (Operation &op : body.front())
      translateOp(op);
  }
};

// ===----------------------------------------------------------------------===//
// CppSimulator
// ===----------------------------------------------------------------------===//

enum class SimMode { FAST = 0, CYCLEACCURATE = 1, HYBRID = 2 };

/// Writes `json` to <dir>/<stem>.cnmprog.json, creating the directory if
/// needed. Failures warn rather than fail the pass: a dump is a debugging
/// aid, and losing one should never turn a working compile into a broken one.
void writeProgramDump(llvm::StringRef dir, llvm::StringRef stem,
                      llvm::StringRef json, Operation *diagOp) {
  if (auto ec = llvm::sys::fs::create_directories(dir)) {
    diagOp->emitWarning() << "upmem: could not create program dump directory '"
                          << dir << "': " << ec.message();
    return;
  }
  llvm::SmallString<128> outPath(dir);
  llvm::sys::path::append(outPath, stem + ".cnmprog.json");
  std::error_code ec;
  llvm::raw_fd_ostream out(outPath, ec);
  if (ec) {
    diagOp->emitWarning() << "upmem: could not write program dump '" << outPath
                          << "': " << ec.message();
    return;
  }
  out << json;
}

struct CppSimulator : UpmemSimulator {
  bool annotateOpCosts;
  std::chrono::milliseconds timeoutMs;
  SimMode mode;
  /// Non-empty enables the JSON program dump; see createCycleAccurateSimulator.
  std::string programDumpDir;

  explicit CppSimulator(bool annotateOpCosts,
                        std::chrono::milliseconds timeoutMs, SimMode mode,
                        llvm::StringRef programDumpDir = {})
      : annotateOpCosts(annotateOpCosts), timeoutMs(timeoutMs), mode(mode),
        programDumpDir(programDumpDir.str()) {}

  std::unique_ptr<UpmemSimulator> clone() override {
    return std::make_unique<CppSimulator>(annotateOpCosts, timeoutMs, mode,
                                          programDumpDir);
  }

  bool supportsMultithreading() const override { return true; }

  Maybe<SimCost> simulate(Region &region) override {
    std::chrono::milliseconds tms = timeoutMs;
    // Shared across the copies simulateHostRegion may make of this callback,
    // so unnamed programs still get distinct dump filenames.
    auto dumpCtr = std::make_shared<std::atomic<unsigned>>(0);
    auto waitForCb = [tms, mode = this->mode, dumpDir = this->programDumpDir,
                      dumpCtr](Operation *op, bool) -> SimCost {
      auto waitFor = llvm::cast<WaitForOp>(op);
      DpuProgramOp dpuProg = waitFor.getDpuProgram();
      if (!dpuProg)
        return {};
      int T = dpuProg.getNumTasklets();
      ProgramBuilder builder;
      DpuTranslator tr(builder);
      tr.translateProgram(dpuProg);

      // A program the translator could not finish is refused, not priced:
      // simulateHostRegionOrFail turns a non-finite cost into a failed
      // evaluation, which the search records and moves past.
      if (tr.unresolvedTripCount)
        return SimCost::forKernel(std::numeric_limits<double>::infinity(),
                                  "unresolved-trip-count");
      if (!tr.unsupportedOp.empty()) {
        waitFor.emitWarning()
            << "the kernel simulator has no translation for '"
            << tr.unsupportedOp << "'; the program is not priced";
        return SimCost::forKernel(std::numeric_limits<double>::infinity(),
                                  "unsupported-op");
      }

      if (!dumpDir.empty()) {
        llvm::StringRef name;
        if (auto sym = dpuProg->getAttrOfType<StringAttr>(
                SymbolTable::getSymbolAttrName()))
          name = sym.getValue();
        std::string stem =
            name.empty() ? ("kernel_" + std::to_string(dumpCtr->fetch_add(1)))
                         : name.str();
        writeProgramDump(dumpDir, stem, builder.emitJson(T, stem), op);
      }

      auto kernelNs = builder.simulate(T, tms, mode == SimMode::FAST);
      if (!kernelNs.has_value() && mode == SimMode::HYBRID) {
        // In hybrid mode we first try to simulate with the cycle accurate
        // simulator, and if we time out we reply with the fast simulator.
        kernelNs = builder.simulate(T, tms, true);
      }
      // A simulation that ran out of its wall-clock budget is refused the
      // same way an unresolved trip count is, but it is a different fact
      // about the configuration -- one says the program could not be
      // translated, the other only that pricing it took too long, which at
      // small device counts is most of what the search sees -- so the two
      // are labelled apart in the diagnostic.
      const bool timedOut = !kernelNs.has_value();
      auto kernelMs =
          1e3 * kernelNs.value_or(std::numeric_limits<double>::infinity());
      if (timedOut)
        return SimCost::forKernel(kernelMs, "simulation-timeout");

      auto hierarchy =
          llvm::cast<DeviceHierarchyType>(waitFor.getDpuSet().getType());
      int numDpus = hierarchy.getNumDpus();
      int numRanks = (numDpus + 63) / 64;
      double launchOverhead = 0.0389 + 0.00758 * numRanks;
      return SimCost::forKernel(kernelMs) +
             SimCost::forKernel(launchOverhead, "launchOverhead");
    };
    return simulateHostRegionOrFail(region, annotateOpCosts, waitForCb);
  }
};

} // anonymous namespace
// ===----------------------------------------------------------------------===//
// Factory
// ===----------------------------------------------------------------------===//

std::unique_ptr<mlir::upmem::UpmemSimulator>
mlir::upmem::createCycleAccurateSimulator(bool annotateOpCosts,
                                          std::chrono::milliseconds timeoutMs,
                                          llvm::StringRef programDumpDir) {
  return std::make_unique<CppSimulator>(annotateOpCosts, timeoutMs,
                                        SimMode::CYCLEACCURATE, programDumpDir);
}
std::unique_ptr<mlir::upmem::UpmemSimulator>
mlir::upmem::createFastSimulator(bool annotateOpCosts,
                                 std::chrono::milliseconds timeoutMs,
                                 llvm::StringRef programDumpDir) {
  return std::make_unique<CppSimulator>(annotateOpCosts, timeoutMs,
                                        SimMode::FAST, programDumpDir);
}
std::unique_ptr<mlir::upmem::UpmemSimulator>
mlir::upmem::createHybridSimulator(bool annotateOpCosts,
                                   std::chrono::milliseconds timeoutMs,
                                   llvm::StringRef programDumpDir) {
  return std::make_unique<CppSimulator>(annotateOpCosts, timeoutMs,
                                        SimMode::HYBRID, programDumpDir);
}
