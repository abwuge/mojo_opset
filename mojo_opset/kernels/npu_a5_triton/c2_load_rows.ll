; SPDX-License-Identifier: Apache-2.0
; Ascend 950 AIV. Read FP32 rows into contiguous UB without allocating L2 lines
; on a miss. Both addresses include the element offset of the Triton subview.
target triple = "hiipu64-hisilicon-cce"

%GM = type { ptr addrspace(1), ptr addrspace(1), i64 }
%UB = type { ptr addrspace(6), ptr addrspace(6), i64 }

define void @_mlir_ciface_c2_load_rows(ptr %src, i32 %rows, i32 %width, i32 %step, ptr %dst) alwaysinline nounwind {
  %s = getelementptr %GM, ptr %src, i32 0, i32 1
  %so = getelementptr %GM, ptr %src, i32 0, i32 2
  %base = load ptr addrspace(1), ptr %s
  %off = load i64, ptr %so
  %gm = getelementptr float, ptr addrspace(1) %base, i64 %off

  %d = getelementptr %UB, ptr %dst, i32 0, i32 1
  %do = getelementptr %UB, ptr %dst, i32 0, i32 2
  %buf = load ptr addrspace(6), ptr %d
  %start = load i64, ptr %do
  %ub = getelementptr float, ptr addrspace(6) %buf, i64 %start

  ; MOV_OUT_TO_UB_ALIGN_V2 with no padding. Cache mode 4 is NOTALLOC_KEEP.
  %n = zext i32 %rows to i64
  %w = zext i32 %width to i64
  %pitch = zext i32 %step to i64
  %bytes = shl i64 %w, 2
  %count = shl i64 %n, 4
  %length = shl i64 %bytes, 25
  %extent = or i64 %count, %length
  %mode = shl i64 4, 60
  %select = shl i64 1, 58
  %ctrl = or i64 %mode, %select
  %config = or i64 %extent, %ctrl
  %src_stride = mul i64 %bytes, %pitch
  %dst_stride = shl i64 %bytes, 40
  %strides = or i64 %src_stride, %dst_stride
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f32.DV(ptr addrspace(6) %ub, ptr addrspace(1) %gm, i64 %config, i64 %strides)
  ret void
}

declare void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f32.DV(ptr addrspace(6) nocapture writeonly, ptr addrspace(1) nocapture readonly, i64, i64) argmemonly nounwind
