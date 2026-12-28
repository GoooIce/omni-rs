//! Append/rewind attention history with optional Metal page storage.
//! The page atlas never escapes this module. A dependency on the preceding
//! reader orders in-place writes even when callers defer GPU readback.
use super::{AttentionOptions, KvCache, attention};
use burn::tensor::Tensor;

pub struct DecodeCache {
    dense: KvCache,
    paged: bool,
    len: usize,
    #[cfg(any(feature = "wgpu", feature = "metal"))]
    store: Option<Store>,
}
impl DecodeCache {
    pub fn new(paged: bool) -> Self {
        Self {
            dense: KvCache::default(),
            paged,
            len: 0,
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            store: None,
        }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn clear(&mut self) {
        *self = Self::new(self.paged);
    }
    /// Deep-copy this cache into an independent instance with no shared mutable
    /// backing storage (`Conversation checkpoint`, ADR-0022).
    ///
    /// On paged Metal/WGPU stores, active pages are copied into a freshly
    /// allocated atlas and `reader` is cleared to `None` so subsequent
    /// `omni_kernel::paged::write` calls never alias or corrupt the snapshot.
    pub fn deep_clone(&self) -> Self {
        Self {
            dense: self.dense.copy_range(0, self.dense.len()),
            paged: self.paged,
            len: self.len,
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            store: if self.len == 0 {
                None
            } else {
                self.store.as_ref().map(|store| store.deep_clone(self.len))
            },
        }
    }
    pub fn forward(
        &mut self,
        q: Tensor<4>,
        k: Tensor<4>,
        v: Tensor<4>,
        options: AttentionOptions,
    ) -> Tensor<4> {
        assert!(
            options.offset <= self.len,
            "cannot skip uninitialized history"
        );
        let [b, h, n, d] = q.dims();
        assert!(b > 0 && n > 0 && d > 0);
        assert_eq!(k.dims(), v.dims());
        assert_eq!(q.dtype(), k.dtype());
        assert_eq!(k.dtype(), v.dtype());
        assert_eq!(q.device(), k.device());
        assert_eq!(k.device(), v.device());
        assert_eq!((k.dims()[0], k.dims()[2], k.dims()[3]), (b, n, d));
        assert!(h.is_multiple_of(k.dims()[1]));
        self.len = options.offset + n;
        #[cfg(any(feature = "wgpu", feature = "metal"))]
        if self.paged
            && (self.store.is_some() || options.offset == 0)
            && options.causal
            && options.window.is_none()
            && omni_kernel::paged::supported(&q.device(), q.dtype())
        {
            return self
                .store
                .get_or_insert_with(Store::default)
                .forward(q, k, v, options);
        }
        #[cfg(any(feature = "wgpu", feature = "metal"))]
        assert!(
            self.store.is_none(),
            "clear a paged history before changing its attention policy"
        );
        let (k, v) = self.dense.append(k, v, options.offset);
        attention(q, k, v, options)
    }
}

#[cfg(any(feature = "wgpu", feature = "metal"))]
#[derive(Default)]
struct Store {
    atlas: Option<Tensor<5>>,
    reader: Option<Tensor<3>>,
    pages: usize,
}
#[cfg(any(feature = "wgpu", feature = "metal"))]
impl Store {
    fn deep_clone(&self, len: usize) -> Self {
        const PAGE: usize = 16;
        let Some(atlas) = &self.atlas else {
            return Self::default();
        };
        let needed = len.div_ceil(PAGE);
        if needed == 0 || self.pages == 0 {
            return Self::default();
        }
        let [total_pages, two, page, kv, d] = atlas.dims();
        assert_eq!(two, 2);
        assert_eq!(page, PAGE);
        assert!(
            total_pages.is_multiple_of(self.pages),
            "paged atlas rows must be a multiple of pages per batch"
        );
        let b = total_pages / self.pages;
        let active_pages = needed.min(self.pages);
        let mut next = Tensor::empty(
            [b * active_pages, 2, PAGE, kv, d],
            (&atlas.device(), atlas.dtype()),
        );
        for i in 0..b {
            next = next.slice_assign(
                [
                    i * active_pages..(i + 1) * active_pages,
                    0..2,
                    0..PAGE,
                    0..kv,
                    0..d,
                ],
                atlas.clone().slice([
                    i * self.pages..i * self.pages + active_pages,
                    0..2,
                    0..PAGE,
                    0..kv,
                    0..d,
                ]),
            );
        }
        Self {
            atlas: Some(next),
            reader: None,
            pages: active_pages,
        }
    }
    fn forward(
        &mut self,
        q: Tensor<4>,
        k: Tensor<4>,
        v: Tensor<4>,
        options: AttentionOptions,
    ) -> Tensor<4> {
        const PAGE: usize = 16;
        let [b, heads, n, d] = q.dims();
        let kv = k.dims()[1];
        let len = options.offset + n;
        let needed = len.div_ceil(PAGE);
        // Geometric growth bounds allocation/copy overhead. Rewinds overwrite
        // a private suffix; no stale position is included in the causal range.
        if needed > self.pages {
            let pages = needed.next_power_of_two();
            let mut next = Tensor::empty([b * pages, 2, PAGE, kv, d], (&q.device(), q.dtype()));
            if let Some(previous) = self.atlas.take() {
                assert_eq!(previous.dims(), [b * self.pages, 2, PAGE, kv, d]);
                for i in 0..b {
                    next = next.slice_assign(
                        [
                            i * pages..i * pages + self.pages,
                            0..2,
                            0..PAGE,
                            0..kv,
                            0..d,
                        ],
                        previous.clone().slice([
                            i * self.pages..(i + 1) * self.pages,
                            0..2,
                            0..PAGE,
                            0..kv,
                            0..d,
                        ]),
                    );
                }
            }
            self.atlas = Some(next);
            self.pages = pages;
        }
        let atlas = self.atlas.take().unwrap();
        assert_eq!(atlas.dims(), [b * self.pages, 2, PAGE, kv, d]);
        assert_eq!(atlas.dtype(), q.dtype());
        assert_eq!(atlas.device(), q.device());
        let table: Vec<u32> = (0..b * self.pages).map(|v| v as u32).collect();
        let pages = self.pages;
        let rows: Vec<u32> = (0..b)
            .flat_map(|i| {
                (options.offset..len).flat_map(move |p| {
                    [p as u32, (i * pages) as u32, (i * pages * PAGE + p) as u32]
                })
            })
            .collect();
        let queries = q.clone().swap_dims(1, 2).reshape([b * n, heads, d]);
        // SAFETY: this private atlas has no external aliases; the old reader is
        // an explicit dependency, and each disjoint slot is within its capacity.
        let atlas = unsafe {
            omni_kernel::paged::write(
                atlas,
                k.swap_dims(1, 2).reshape([b * n, kv, d]),
                v.swap_dims(1, 2).reshape([b * n, kv, d]),
                rows.clone(),
                Vec::new(),
                self.reader.take(),
            )
        };
        let output = if n <= 8 {
            // SAFETY: all causal positions were written, including any rewind.
            unsafe { omni_kernel::paged::attend(queries, &atlas, rows, table) }
        } else {
            // Dense prefill uses the optimized matrix attention path. Only the
            // bounded prefill reads gather history; token decoding reads pages.
            let histories = |which| {
                Tensor::cat(
                    (0..b)
                        .map(|i| {
                            atlas
                                .clone()
                                .slice([
                                    i * self.pages..i * self.pages + needed,
                                    which..which + 1,
                                    0..PAGE,
                                    0..kv,
                                    0..d,
                                ])
                                .reshape([1, needed * PAGE, kv, d])
                                .slice([0..1, 0..len, 0..kv, 0..d])
                                .swap_dims(1, 2)
                        })
                        .collect(),
                    0,
                )
            };
            attention(q, histories(0), histories(1), options)
                .swap_dims(1, 2)
                .reshape([b * n, heads, d])
        };
        self.reader = Some(output.clone());
        self.atlas = Some(atlas);
        output.reshape([b, n, heads, d]).swap_dims(1, 2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, FloatDType, TensorData};
    fn run(device: &Device, precision: FloatDType, tolerance: f32) {
        let cpu = Device::flex();
        for (b, d) in [(1, 8), (2, 128)] {
            let mut tested = DecodeCache::new(true);
            let mut reference = DecodeCache::new(false);
            let mut outputs = Vec::new();
            for (step, (offset, n)) in [
                (0, 17),
                (17, 1),
                (18, 15),
                (33, 1),
                (7, 3),
                (10, 70),
                (80, 1),
            ]
            .into_iter()
            .enumerate()
            {
                let data = |h: usize, seed: usize| {
                    TensorData::new(
                        (0..b * h * n * d)
                            .map(|i| ((i * 13 + seed + step * 149) as f32 * 0.071).sin() * 0.7)
                            .collect::<Vec<_>>(),
                        [b, h, n, d],
                    )
                };
                let q = data(4, 11);
                let k = data(2, 23);
                let v = data(2, 37);
                let options = AttentionOptions {
                    causal: true,
                    offset,
                    ..Default::default()
                };
                let expected = reference.forward(
                    Tensor::from_data(q.clone(), &cpu),
                    Tensor::from_data(k.clone(), &cpu),
                    Tensor::from_data(v.clone(), &cpu),
                    options,
                );
                let actual = tested.forward(
                    Tensor::<4>::from_data(q, device).cast(precision),
                    Tensor::<4>::from_data(k, device).cast(precision),
                    Tensor::<4>::from_data(v, device).cast(precision),
                    options,
                );
                // Deliberately defer every readback until after rewinding and
                // overwriting the atlas, exercising the production lazy seam.
                outputs.push((actual, expected));
            }
            for (actual, expected) in outputs {
                let actual = actual
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .unwrap();
                let expected = expected.into_data().try_to_vec::<f32>().unwrap();
                let error = actual
                    .iter()
                    .zip(expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                assert!(
                    actual.iter().all(|x| x.is_finite()) && error < tolerance,
                    "error={error}"
                );
            }
            tested.clear();
            assert!(tested.is_empty());
        }
    }
    #[test]
    fn paged_cache_cpu_fallback_rewinds_and_grows() {
        run(&Device::flex(), FloatDType::F32, 1e-6);
    }
    #[test]
    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    fn paged_cache_metal_orders_lazy_readers_before_rewind_and_growth() {
        let device = crate::tensor::tests::metal_device();
        run(&device, FloatDType::F32, 3e-5);
        run(&device, FloatDType::F16, 2e-3);
    }

    fn run_deep_clone_isolation(
        device: &Device,
        precision: FloatDType,
        paged: bool,
        tolerance: f32,
    ) {
        let cpu = Device::flex();
        let make_qkv = |b: usize, n: usize, d: usize, seed: usize| {
            let data = |h: usize, salt: usize| {
                TensorData::new(
                    (0..b * h * n * d)
                        .map(|i| ((i * 17 + salt + seed * 193) as f32 * 0.053).sin() * 0.65)
                        .collect::<Vec<_>>(),
                    [b, h, n, d],
                )
            };
            (data(4, 11), data(2, 23), data(2, 37))
        };
        let to_vec = |t: Tensor<4>| t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        let assert_close = |actual: &[f32], expected: &[f32], tol: f32| {
            assert_eq!(actual.len(), expected.len());
            let error = actual
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                actual.iter().all(|x| x.is_finite()) && error <= tol,
                "max abs error {error} > {tol}"
            );
        };

        // Empty cache deep_clone stays empty and reusable.
        let empty = DecodeCache::new(paged);
        let empty_clone = empty.deep_clone();
        assert!(empty_clone.is_empty());

        for (b, d) in [(1, 8), (2, 64)] {
            // Prefix crosses the 16-token page boundary (20 tokens = 2 pages).
            let (pq, pk, pv) = make_qkv(b, 20, d, 1);
            // Suffix A (18 tokens + 1 decode token) forces page growth 2 -> 4 pages.
            let (aq1, ak1, av1) = make_qkv(b, 18, d, 2);
            let (aq2, ak2, av2) = make_qkv(b, 1, d, 3);
            // Suffix B (22 tokens + 1 decode token) takes a different branch and grows 2 -> 4 pages.
            let (bq1, bk1, bv1) = make_qkv(b, 22, d, 4);
            let (bq2, bk2, bv2) = make_qkv(b, 1, d, 5);
            // Overwrite payload that rewinds the live cache to offset 0 to try to clobber page 0..2.
            let (oq, ok, ov) = make_qkv(b, 40, d, 99);

            let opts = |offset: usize| AttentionOptions {
                causal: true,
                offset,
                ..Default::default()
            };

            // Reference outputs on CPU dense cache.
            let mut ref_a = DecodeCache::new(false);
            let _ = ref_a.forward(
                Tensor::from_data(pq.clone(), &cpu),
                Tensor::from_data(pk.clone(), &cpu),
                Tensor::from_data(pv.clone(), &cpu),
                opts(0),
            );
            let exp_a1 = to_vec(ref_a.forward(
                Tensor::from_data(aq1.clone(), &cpu),
                Tensor::from_data(ak1.clone(), &cpu),
                Tensor::from_data(av1.clone(), &cpu),
                opts(20),
            ));
            let exp_a2 = to_vec(ref_a.forward(
                Tensor::from_data(aq2.clone(), &cpu),
                Tensor::from_data(ak2.clone(), &cpu),
                Tensor::from_data(av2.clone(), &cpu),
                opts(38),
            ));

            let mut ref_b = DecodeCache::new(false);
            let _ = ref_b.forward(
                Tensor::from_data(pq.clone(), &cpu),
                Tensor::from_data(pk.clone(), &cpu),
                Tensor::from_data(pv.clone(), &cpu),
                opts(0),
            );
            let exp_b1 = to_vec(ref_b.forward(
                Tensor::from_data(bq1.clone(), &cpu),
                Tensor::from_data(bk1.clone(), &cpu),
                Tensor::from_data(bv1.clone(), &cpu),
                opts(20),
            ));
            let exp_b2 = to_vec(ref_b.forward(
                Tensor::from_data(bq2.clone(), &cpu),
                Tensor::from_data(bk2.clone(), &cpu),
                Tensor::from_data(bv2.clone(), &cpu),
                opts(42),
            ));

            let run_step = |cache: &mut DecodeCache,
                            q: &TensorData,
                            k: &TensorData,
                            v: &TensorData,
                            offset: usize| {
                cache.forward(
                    Tensor::<4>::from_data(q.clone(), device).cast(precision),
                    Tensor::<4>::from_data(k.clone(), device).cast(precision),
                    Tensor::<4>::from_data(v.clone(), device).cast(precision),
                    opts(offset),
                )
            };

            // Live cache prefills prefix, takes snapshot (without reading back!),
            // then immediately grows, rewinds to 0, and overwrites all slots in place.
            let mut live = DecodeCache::new(paged);
            let _live_prefix = run_step(&mut live, &pq, &pk, &pv, 0);
            let snap = live.deep_clone();
            assert_eq!(snap.len(), 20);

            let live_a1 = run_step(&mut live, &aq1, &ak1, &av1, 20);
            let live_a2 = run_step(&mut live, &aq2, &ak2, &av2, 38);
            // Rewind live cache to 0 and overwrite with unrelated values (tests zero aliasing).
            let _live_overwrite = run_step(&mut live, &oq, &ok, &ov, 0);

            // Restore #1 -> branch B (cross-page write + growth).
            let mut r1 = snap.deep_clone();
            assert_eq!(r1.len(), 20);
            let r1_b1 = run_step(&mut r1, &bq1, &bk1, &bv1, 20);
            let r1_b2 = run_step(&mut r1, &bq2, &bk2, &bv2, 42);

            // Restore #2 -> branch A again (verifies snapshot stayed unpolluted across restores).
            let mut r2 = snap.deep_clone();
            assert_eq!(r2.len(), 20);
            let r2_a1 = run_step(&mut r2, &aq1, &ak1, &av1, 20);
            let r2_a2 = run_step(&mut r2, &aq2, &ak2, &av2, 38);

            // Defer all GPU readbacks until after every write/overwrite/restore has been queued.
            let live_a1_vec = to_vec(live_a1);
            let live_a2_vec = to_vec(live_a2);
            let r1_b1_vec = to_vec(r1_b1);
            let r1_b2_vec = to_vec(r1_b2);
            let r2_a1_vec = to_vec(r2_a1);
            let r2_a2_vec = to_vec(r2_a2);

            assert_close(&live_a1_vec, &exp_a1, tolerance);
            assert_close(&live_a2_vec, &exp_a2, tolerance);
            assert_close(&r1_b1_vec, &exp_b1, tolerance);
            assert_close(&r1_b2_vec, &exp_b2, tolerance);
            assert_close(&r2_a1_vec, &exp_a1, tolerance);
            assert_close(&r2_a2_vec, &exp_a2, tolerance);
            // Bitwise equality between live branch A and second-restore branch A.
            assert_eq!(live_a1_vec, r2_a1_vec);
            assert_eq!(live_a2_vec, r2_a2_vec);
        }
    }

    #[test]
    fn decode_cache_deep_clone_isolates_dense_and_cpu_paged() {
        run_deep_clone_isolation(&Device::flex(), FloatDType::F32, false, 1e-6);
        run_deep_clone_isolation(&Device::flex(), FloatDType::F32, true, 1e-6);
    }

    #[test]
    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    fn decode_cache_deep_clone_isolates_metal_dense_and_paged() {
        let device = crate::tensor::tests::metal_device();
        run_deep_clone_isolation(&device, FloatDType::F32, false, 3e-5);
        run_deep_clone_isolation(&device, FloatDType::F32, true, 3e-5);
        run_deep_clone_isolation(&device, FloatDType::F16, false, 2e-3);
        run_deep_clone_isolation(&device, FloatDType::F16, true, 2e-3);
    }
}
