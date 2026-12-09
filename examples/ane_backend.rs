//! A normal Burn model on the ANE backend. No checkpoint or export tool is needed.
use burn::{
    backend::{AneDevice, AneOptions, CubeDevice, FallbackPolicy, WgpuBackend, WgpuDevice},
    module::Param,
    nn::Linear,
    tensor::{Device, Tensor, TensorData, activation},
};

fn network(device: &Device) -> Linear {
    Linear {
        weight: Param::from_tensor(Tensor::from_data(
            TensorData::new(
                (0..512 * 512)
                    .map(|i| (i as f32 * 0.031).cos() * 0.025)
                    .collect::<Vec<_>>(),
                [512, 512],
            ),
            device,
        )),
        bias: Some(Param::from_tensor(Tensor::from_data(
            TensorData::new(vec![0.01; 512], [512]),
            device,
        ))),
    }
}
fn main() {
    let ane = AneDevice::new(
        CubeDevice::Wgpu(WgpuDevice::default().on(WgpuBackend::Metal)),
        AneOptions {
            fallback: FallbackPolicy::Error,
            ..Default::default()
        },
    );
    let device = Device::new(ane.clone());
    let cpu = Device::flex();
    let model = network(&device);
    let reference = network(&cpu);
    let mut times = Vec::new();
    let mut max_error = 0f32;
    for step in 0..3 {
        let data = TensorData::new(
            (0..128 * 512)
                .map(|i| (i as f32 * 0.017 + step as f32 * 0.2).sin())
                .collect::<Vec<_>>(),
            [1, 128, 512],
        );
        let start = std::time::Instant::now();
        let output = activation::relu(model.forward(Tensor::<3>::from_data(data.clone(), &device)))
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        times.push(start.elapsed().as_secs_f64() * 1000.);
        let expected = activation::relu(reference.forward(Tensor::<3>::from_data(data, &cpu)))
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        for (a, b) in output.iter().zip(&expected) {
            assert!(a.is_finite());
            max_error = max_error.max((a - b).abs());
        }
    }
    let stats = ane.stats();
    assert!(max_error < 0.008);
    assert_eq!(stats.compiled_graphs, 1);
    assert_eq!(stats.cache_hits, 2);
    assert_eq!(stats.ane_graph_executions, 3);
    assert!(stats.ane_operations_planned > 0);
    assert_eq!(stats.ane_compute_operations_planned, 3);
    assert_eq!(stats.fallback_operations, 0);
    println!("{}",serde_json::to_string_pretty(&serde_json::json!({"backend":format!("{device:?}"),"max_absolute_error":max_error,"inference_ms_cold_then_warm":times,"stats":stats})).unwrap());
    ane.clear_cache();
}
