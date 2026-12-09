use burn_ane::{AneOptions, FallbackPolicy};
use burn_dispatch::{backends::Ane, devices::AneDevice};
use burn_tensor::{Device, Int, Tensor};

fn ane(options: AneOptions) -> (AneDevice, Device) {
    let raw = AneDevice::new(Default::default(), options);
    let device = Device::new(raw.clone());
    (raw, device)
}

fn execute(device: &Device) -> Vec<f32> {
    (Tensor::<1>::from_floats([1.0, 2.0, 3.0], device) + 2.0)
        .into_data()
        .try_to_vec()
        .unwrap()
}

#[test]
fn fallback_scopes_are_thread_and_device_local_and_restore_after_unwind() {
    let (first_raw, first) = ane(AneOptions::default());
    let (second_raw, second) = ane(AneOptions::default());
    let scope = first_raw.fallback_scope().unwrap();
    assert_eq!(execute(&first), [3., 4., 5.]);
    let initial = first_raw.stats().fallback_scope_operations;
    assert!(initial > 0);
    std::thread::scope(|threads| {
        threads
            .spawn(|| assert_eq!(execute(&first), [3., 4., 5.]))
            .join()
            .unwrap();
    });
    assert_eq!(first_raw.stats().fallback_scope_operations, initial);
    execute(&second);
    assert_eq!(second_raw.stats().fallback_scope_operations, 0);
    let inner = first_raw.fallback_scope().unwrap();
    execute(&first);
    drop(inner);
    execute(&first);
    assert_eq!(first_raw.stats().fallback_scope_operations, initial + 2);
    drop(scope);
    execute(&first);
    assert_eq!(first_raw.stats().fallback_scope_operations, initial + 2);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _scope = first_raw.fallback_scope().unwrap();
        panic!("test unwind");
    }));
    assert!(result.is_err());
    execute(&first);
    assert_eq!(first_raw.stats().fallback_scope_operations, initial + 2);
}

#[test]
fn custom_fallback_rejects_cross_session_and_strict_calls_without_consuming_live_inputs() {
    let (_, first) = ane(AneOptions::default());
    let (_, second) = ane(AneOptions::default());
    let x = Tensor::<1>::from_floats([1.0, 2.0], &first);
    let y = Tensor::<1>::from_floats([3.0, 4.0], &second);
    let xp = x.clone().try_into_primitive::<Ane>().unwrap();
    let yp = y.clone().try_into_primitive::<Ane>().unwrap();
    assert!(
        xp.client
            .clone()
            .fallback_float("wrong session", [xp, yp], |_| panic!("must not run"))
            .is_err()
    );
    assert_eq!(x.into_data().try_to_vec::<f32>().unwrap(), [1., 2.]);
    assert_eq!(y.into_data().try_to_vec::<f32>().unwrap(), [3., 4.]);
    let integers = Tensor::<1, Int>::from_ints([1, 2], &first);
    let primitive = integers.clone().try_into_primitive::<Ane>().unwrap();
    assert!(
        primitive
            .client
            .clone()
            .fallback_float("wrong dtype", [primitive], |_| panic!("must not run"))
            .is_err()
    );
    assert_eq!(
        integers
            .into_data()
            .convert::<i64>()
            .try_to_vec::<i64>()
            .unwrap(),
        [1, 2]
    );
    let (strict_raw, strict) = ane(AneOptions {
        fallback: FallbackPolicy::Error,
        ..Default::default()
    });
    assert!(strict_raw.fallback_scope().is_err());
    let x = Tensor::<1>::from_floats([1.0, 2.0], &strict);
    let xp = x.clone().try_into_primitive::<Ane>().unwrap();
    assert!(
        xp.client
            .clone()
            .fallback_float("strict", [xp], |_| panic!("must not run"))
            .is_err()
    );
    assert_eq!(x.into_data().try_to_vec::<f32>().unwrap(), [1., 2.]);
    strict.sync().unwrap();
}
