use core::cell::Ref;

use cubecl_core::{
    cmma::{MatrixLayout, MatrixShape, MatrixType},
    ir::{
        dialect::{
            InlineAsmOp,
            matrix::{CastOp, FillOp, LoadOp, MmaManualOp, MultiplyAccumulateOp, StoreOp},
        },
        interfaces::TypedExt,
        prelude::*,
    },
};
use pliron::{
    builtin::attributes::BoolAttr,
    dict_key,
    op::Op,
};

use crate::{
    metal::{metal_op, ty::metal_ty},
    shared::{
        CompilationOptions, CppValue, DeclareMatrixOp,
        signature::{RequiresIncludesOp, op_includes},
        ty::{TypeExtCPP, TypeToCPP},
        wmma_api_base::{self, as_scalar_ptr},
    },
    target::Metal,
};

dict_key!(ATTR_METAL_TRANSPOSE_B, "omni_metal_transpose_b");

/// Mark a [`MmaManualOp`] as having a transposed RHS (`B`) operand for Metal M5 TensorOps.
pub fn set_transpose_b(ctx: &mut Context, op: &MmaManualOp) {
    op.get_operation()
        .deref_mut(ctx)
        .attributes
        .set(ATTR_METAL_TRANSPOSE_B.clone(), BoolAttr::from(true));
}

op_includes!(Metal, [MmaManualOp] => "MetalPerformancePrimitives/MetalPerformancePrimitives.h");

#[pliron::derive::op_interface_impl]
impl RequiresIncludesOp<Metal> for InlineAsmOp {
    fn includes(&self, ctx: &Context) -> Vec<String> {
        if self.asm(ctx).as_str().contains("mpp::") {
            vec!["MetalPerformancePrimitives/MetalPerformancePrimitives.h".into()]
        } else {
            vec![]
        }
    }
}

metal_op!(InlineAsmOp, |op, ctx| {
    let mut out = op.asm(ctx).as_str().to_string();
    for (idx, input) in op.inputs(ctx).iter().enumerate() {
        out = out.replace(&format!("{{{idx}}}"), &input.name(ctx).to_string());
    }
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out
});

metal_op!(MmaManualOp, |op, ctx| {
    // Deliberately not advertised in supported_cmma_combinations_metal: callers
    // must check MTLGPUFamilyApple10 and use the documented M5 lane layout.
    let frag_a = op.registers_a(ctx);
    let frag_b = op.registers_b(ctx);
    let frag_c = op.registers_c(ctx);
    let frag_d = op.registers_d(ctx);
    let shape = op.shape(ctx).0;
    let transpose_b = op
        .get_operation()
        .deref(ctx)
        .attributes
        .get::<BoolAttr>(&ATTR_METAL_TRANSPOSE_B)
        .is_some_and(|attr| bool::from(attr.clone()));

    let a = frag_a.name(ctx);
    let b = frag_b.name(ctx);
    let c = frag_c.name(ctx);
    let d = frag_d.name(ctx);
    let a_ty = frag_a.scalar_ty(ctx).to_cpp(ctx);
    let b_ty = frag_b.scalar_ty(ctx).to_cpp(ctx);
    let c_ty = frag_c.scalar_ty(ctx).to_cpp(ctx);
    let d_ty = frag_d.scalar_ty(ctx).to_cpp(ctx);
    let shape_ok = (shape.m, shape.n, shape.k) == (16, 32, 16);

    if shape_ok && a_ty == "int32_t" && b_ty == "int32_t" && c_ty == "int32_t" && d_ty == "int32_t"
    {
        return format!(
            "{{
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 16, false, {transpose_b}, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
auto a = op.get_left_input_cooperative_tensor<int8_t, int8_t, int>();
auto b = op.get_right_input_cooperative_tensor<int8_t, int8_t, int>();
auto c = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, int>();
#pragma clang loop unroll(full)
for (ushort i = 0; i < 8; ++i) a[i] = int8_t({a}[i]);
#pragma clang loop unroll(full)
for (ushort i = 0; i < 16; ++i) {{ b[i] = int8_t({b}[i]); c[i] = {c}[i]; }}
op.run(a, b, c);
#pragma clang loop unroll(full)
for (ushort i = 0; i < 16; ++i) (*{d})[i] = c[i];
}}\n"
        );
    }

    if shape_ok && a_ty == "half" && b_ty == "half" && c_ty == "float" && d_ty == "float" {
        return format!(
            "{{
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 16, false, {transpose_b}, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
auto a = op.get_left_input_cooperative_tensor<half, half, float>();
auto b = op.get_right_input_cooperative_tensor<half, half, float>();
auto c = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();
#pragma clang loop unroll(full)
for (ushort i = 0; i < 8; ++i) a[i] = {a}[i];
#pragma clang loop unroll(full)
for (ushort i = 0; i < 16; ++i) {{ b[i] = {b}[i]; c[i] = {c}[i]; }}
op.run(a, b, c);
#pragma clang loop unroll(full)
for (ushort i = 0; i < 16; ++i) (*{d})[i] = c[i];
}}\n"
        );
    }

    "#error unsupported Metal manual MMA shape or type\n".into()
});

pub fn compile_cmma_includes_metal() -> String {
    "#include <metal_simdgroup_matrix>\n".into()
}

metal_ty!(MatrixType, |ty, ctx| {
    let MatrixShape { m, n, k } = ty.shape;
    let ty = ty.elem_ty.to_cpp(ctx);
    // currently as of Metal 3.2 only fragments of 8x8x8 are supported
    if m != 8 || n != 8 || k != 8 {
        panic!("{m}x{n}x{k} fragments not supported. Only 8x8x8 fragments are supported.");
    }
    format!("simdgroup_{ty}8x8")
});

metal_op!(DeclareMatrixOp, |op, ctx| {
    wmma_api_base::compile_matrix_declaration(
        ctx,
        op.get_result(ctx),
        op.value_ty(ctx).get_type(ctx),
    )
});

metal_op!(FillOp, |op, ctx| {
    let mat = op.matrix(ctx).name(ctx);
    let value = op.value(ctx).name(ctx);
    let ty = op.value(ctx).get_type(ctx).to_cpp(ctx);

    format!("*{mat} = make_filled_simdgroup_matrix<{ty}, 8, 8>({value});\n",)
});

metal_op!(LoadOp, |op, ctx| {
    let frag = op.matrix(ctx).name(ctx);
    let ptr = as_scalar_ptr(ctx, op.source(ctx));
    let stride = op.stride(ctx).name(ctx);
    let mat_ty = matrix_ty(ctx, op.matrix(ctx));
    let transpose = match mat_ty.layout {
        MatrixLayout::RowMajor | MatrixLayout::Undefined => false,
        MatrixLayout::ColMajor => true,
    };
    format!("simdgroup_load(*{frag}, {ptr}, {stride}, 0, {transpose});\n")
});

metal_op!(StoreOp, |op, ctx| {
    let mat = op.matrix(ctx).name(ctx);
    let destination = as_scalar_ptr(ctx, op.destination(ctx));
    let stride = op.stride(ctx).name(ctx);
    format!(
        "
simdgroup_store(*{mat}, {destination}, {stride});
simdgroup_barrier(mem_flags::mem_threadgroup);"
    )
});

metal_op!(MultiplyAccumulateOp, |op, ctx| {
    let a = op.mat_a(ctx).name(ctx);
    let b = op.mat_b(ctx).name(ctx);
    let c = op.mat_c(ctx).name(ctx);
    let d = op.mat_d(ctx).name(ctx);
    format!("simdgroup_multiply_accumulate(*{d}, *{a}, *{b}, *{c});\n")
});

metal_op!(CastOp, |op, ctx| {
    let input = op.input(ctx).name(ctx);
    let output = op.output(ctx).name(ctx);
    let output_ty = matrix_ty(ctx, op.output(ctx));
    let ty = output_ty.elem_ty.to_cpp(ctx);
    let threads_per_simdgroup = ctx.aux_ty::<CompilationOptions>().warp_size;
    let elements_held_by_each_thread =
        elements_held_by_each_thread(&output_ty.shape, threads_per_simdgroup);
    format!(
        "
simdgroup_barrier(mem_flags::mem_none);
for(int e=0; e<{elements_held_by_each_thread}; e++) {{
    {output}->thread_elements()[e] = {ty}({input}->thread_elements()[e]);
}}"
    )
});

fn elements_held_by_each_thread(shape: &MatrixShape, threads_per_simdgroup: usize) -> usize {
    (shape.m * shape.n) / threads_per_simdgroup
}

fn matrix_ty(ctx: &Context, ty: impl Typed) -> Ref<'_, MatrixType> {
    let ty = ty.unwrap_ptr(ctx).deref(ctx);
    Ref::map(ty, |ty| {
        ty.downcast_ref::<MatrixType>().expect("Should be matrix")
    })
}
