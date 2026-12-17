// SPDX-License-Identifier: BSD-2-Clause-Patent
// Re-sign Rust LLVM IR bitcode with the Apple arm64e C function-pointer PAC ABI
// (supports both arm64e-apple-macos and arm64e-apple-ios targets).
// Rust's Darwin target emits the Apple data layout but leaves indirect call sites unsigned;
// this pass runs on optimized bitcode modules before machine-code generation.
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;

class FunctionPointers {
   DenseMap<Constant *, Constant *> values;
   ConstantInt *key;
   ConstantInt *discriminator;
   Constant *nullPointer;

public:
   unsigned addressCount = 0;
   unsigned callCount = 0;

   explicit FunctionPointers(LLVMContext &context)
       : key(ConstantInt::get(Type::getInt32Ty(context), 0)),
         discriminator(ConstantInt::get(Type::getInt64Ty(context), 0)),
         nullPointer(ConstantPointerNull::get(PointerType::getUnqual(context))) {}

   static bool isCodeAddress(const Value *v) {
      if (const auto *alias = dyn_cast<GlobalAlias>(v))
         return isa_and_nonnull<Function>(alias->getAliaseeObject());
      return isa<Function>(v);
   }

   Constant *signedValue(Constant *old) {
      if (auto it = values.find(old); it != values.end())
         return it->second;
      Constant *value = old;
      if (isCodeAddress(old)) {
         if (auto *function = dyn_cast<Function>(old); function && function->isIntrinsic())
            report_fatal_error("unexpected escaped intrinsic");
         value = ConstantPtrAuth::get(old, key, discriminator, nullPointer, nullPointer);
         ++addressCount;
      } else if (isa<ConstantExpr, ConstantStruct, ConstantArray, ConstantVector>(old)) {
         SmallVector<Constant *> fields;
         bool changed = false;
         for (auto &operand : old->operands()) {
            Constant *field = signedValue(cast<Constant>(operand.get()));
            fields.push_back(field);
            changed |= field != operand.get();
         }
         if (changed) {
            if (const auto *expr = dyn_cast<ConstantExpr>(old))
               value = expr->getWithOperands(fields);
            else if (auto *type = dyn_cast<StructType>(old->getType()))
               value = ConstantStruct::get(type, fields);
            else if (auto *type = dyn_cast<ArrayType>(old->getType()))
               value = ConstantArray::get(type, fields);
            else
               value = ConstantVector::get(fields);
         }
      }
      values.insert({old, value});
      return value;
   }

   void compile(Module &module) {
      for (auto &var : module.globals()) {
         // LLVM-owned used lists and constructors are compiler records, not application data.
         if (var.hasInitializer() && !var.getName().starts_with("llvm."))
            var.setInitializer(signedValue(var.getInitializer()));
      }
      for (auto &f : module) {
         if (f.isIntrinsic())
            continue;
         for (const char *attr : {"ptrauth-calls", "ptrauth-returns", "ptrauth-auth-traps", "ptrauth-indirect-gotos"})
            f.addFnAttr(attr);
         for (auto &block : f) {
            for (auto &inst : make_early_inc_range(block)) {
               auto *call = dyn_cast<CallBase>(&inst);
               for (auto &operand : inst.operands()) {
                  if (call && call->isCallee(&operand))
                     continue;
                  if (auto *constant = dyn_cast<Constant>(operand.get()))
                     operand.set(signedValue(constant));
               }
               if (!call || call->isInlineAsm() || isCodeAddress(call->getCalledOperand()->stripPointerCasts()))
                  continue;
               if (call->getOperandBundle(LLVMContext::OB_ptrauth))
                  continue;
               OperandBundleDef auth("ptrauth", ArrayRef<Value *>({key, discriminator}));
               auto *replacement = CallBase::Create(call, auth, call->getIterator());
               replacement->copyMetadata(*call);
               replacement->takeName(call);
               call->replaceAllUsesWith(replacement);
               call->eraseFromParent();
               ++callCount;
            }
         }
      }
      for (const char *flag : {"ptrauth-returns", "ptrauth-auth-traps", "ptrauth-indirect-gotos"})
         if (!module.getModuleFlag(flag))
            module.addModuleFlag(Module::Max, flag, 1);
   }
};

int main(int argc, char **argv) {
   if (argc != 3) {
      errs() << "Usage: rust-arm64e-pac INPUT.bc OUTPUT.bc\n";
      return 2;
   }
   LLVMContext context;
   SMDiagnostic error;
   auto module = parseIRFile(argv[1], error, context);
   if (!module) {
      error.print(argv[0], errs());
      return 1;
   }
   const std::string tripleStr = module->getTargetTriple().str();
   if (!StringRef(tripleStr).starts_with("arm64e-apple-macos") &&
       !StringRef(tripleStr).starts_with("arm64e-apple-ios")) {
      errs() << "Unexpected Rust target " << tripleStr << "\n";
      return 1;
   }
   FunctionPointers pointers(context);
   pointers.compile(*module);
   if (verifyModule(*module, &errs()))
      return 1;
   std::error_code ec;
   raw_fd_ostream output(argv[2], ec, sys::fs::OF_None);
   if (ec) {
      errs() << ec.message() << "\n";
      return 1;
   }
   WriteBitcodeToFile(*module, output);
   outs() << "Signed function addresses " << pointers.addressCount
          << ", authenticated indirect calls " << pointers.callCount << "\n";
}
