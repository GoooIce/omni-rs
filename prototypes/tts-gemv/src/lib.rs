use burn::tensor::{DType, ExecutionError, Shape, Tensor as BurnTensor, f16};
use burn_cubecl::{CubeBackend, fusion::FusionCubeRuntime, tensor::CubeTensor};
use burn_dispatch::{BackendTensor, DispatchAutodiffContext, DispatchTensor, DispatchTensorKind};
use burn_fusion::{
    FusionRuntime, FusionTensor,
    stream::{Operation, StreamId},
};
use burn_ir::{CustomOpIr, HandleContainer, OperationIr, TensorIr};
use cubecl::prelude::*;

pub type Raw = CubeBackend;

// One SIMD group reduces one output channel. The original Linear's transposed
// view still stores each output row contiguously. No weight rearrange or copy.
#[cube(launch_unchecked)]
fn gemv_kernel(
    x: &Tensor<f16>,
    w: &Tensor<f16>,
    out: &mut Tensor<f16>,
    #[comptime] k: usize,
    #[comptime] n: usize,
) {
    let lane = UNIT_POS % PLANE_DIM;
    let row = (CUBE_POS_X * 4 + UNIT_POS / PLANE_DIM) as usize;
    let batch = CUBE_POS_Y as usize;
    let mut sum = 0.0f32;
    if row < n {
        for i in 0..k / 32 {
            let col = i * 32 + lane as usize;
            sum += f32::cast_from(x[batch * k + col]) * f32::cast_from(w[row * k + col]);
        }
    }
    sum = plane_sum(sum);
    if lane == 0 && row < n {
        out[batch * n + row] = f16::cast_from(sum);
    }
}

pub fn raw_gemv(x: CubeTensor, w: CubeTensor) -> CubeTensor {
    let m = x.meta.shape()[0];
    let k = x.meta.shape()[1];
    let n = w.meta.shape()[1];
    assert_eq!(x.dtype, DType::F16);
    assert_eq!(w.dtype, DType::F16);
    assert_eq!(x.meta.strides()[1], 1);
    assert_eq!(x.meta.strides()[0], k);
    assert_eq!(w.meta.strides()[0], 1);
    assert_eq!(w.meta.strides()[1], k);
    assert_eq!(k % 32, 0);
    let out = CubeTensor::new_contiguous(
        x.client.clone(),
        x.device.clone(),
        Shape::new([m, n]),
        x.client.empty(m * n * 2),
        DType::F16,
    );
    unsafe {
        gemv_kernel::launch_unchecked(
            &x.client,
            CubeCount::Static(n.div_ceil(4) as u32, m as u32, 1),
            CubeDim::new_1d(128),
            x.clone().into_tensor_arg(),
            w.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            k,
            n,
        );
    }
    out
}

#[derive(Clone, Debug)]
struct GemvOp(CustomOpIr);
impl Operation<FusionCubeRuntime> for GemvOp {
    fn execute(
        &self,
        handles: &mut HandleContainer<<FusionCubeRuntime as FusionRuntime>::FusionHandle>,
    ) -> Result<(), ExecutionError> {
        let ([x, w], [out]) = self.0.as_fixed();
        let output = raw_gemv(
            handles.get_float_tensor::<Raw>(x),
            handles.get_float_tensor::<Raw>(w),
        );
        handles.register_float_tensor::<Raw>(&out.id, output);
        Ok(())
    }
}

fn unwrap_fusion(tensor: DispatchTensor) -> FusionTensor<FusionCubeRuntime> {
    assert_eq!(tensor.autodiff, DispatchAutodiffContext::Disabled);
    match tensor.kind {
        DispatchTensorKind::Cube(BackendTensor::Float(tensor)) => tensor,
        other => panic!("expected Cube float FusionTensor, got {other:?}"),
    }
}

pub fn gemv(x: BurnTensor<2>, w: BurnTensor<2>) -> BurnTensor<2> {
    let x = unwrap_fusion(x.into_dispatch());
    let w = unwrap_fusion(w.into_dispatch());
    let client = x.client.clone();
    let out = TensorIr::uninit(
        client.create_empty_handle(),
        Shape::new([x.shape[0], w.shape[1]]),
        x.dtype,
    );
    let desc = CustomOpIr::new("breeze_f16_gemv", &[x.into_ir(), w.into_ir()], &[out]);
    let output = client
        .register(
            StreamId::current(),
            OperationIr::Custom(desc.clone()),
            GemvOp(desc),
        )
        .pop()
        .expect("single-output custom op");
    BurnTensor::from_dispatch(DispatchTensor {
        kind: DispatchTensorKind::Cube(BackendTensor::Float(output)),
        autodiff: DispatchAutodiffContext::Disabled,
    })
}
