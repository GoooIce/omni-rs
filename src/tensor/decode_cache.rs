//! Append/rewind attention history with optional Metal page storage.
//! The page atlas never escapes this module. A dependency on the preceding
//! reader orders in-place writes even when callers defer GPU readback.
use super::{AttentionOptions, KvCache, attention};
use burn::tensor::Tensor;
#[cfg(any(feature = "wgpu", feature = "metal"))]
use burn::tensor::{DType, Device};
#[cfg(any(feature = "wgpu", feature = "metal"))]
use std::sync::{Arc, Mutex};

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
    /// O(1) copy-on-write clone of this cache (`Conversation checkpoint`, ADR-0022).
    ///
    /// On paged Metal/WGPU stores, immutable prefix pages are shared via `Arc`
    /// and per-page reference counts with zero GPU buffer copies; only a shared
    /// page that is actually written (`refcount > 1`) is copy-on-written on demand.
    /// Dense `KvCache` storage is immutable (append allocates via `Tensor::cat`),
    /// so handle cloning is also O(1) and write-isolated.
    pub fn cow_clone(&self) -> Self {
        Self {
            dense: self.dense.clone(),
            paged: self.paged,
            len: self.len,
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            store: if self.len == 0 {
                None
            } else {
                self.store.as_ref().map(|store| store.cow_clone(self.len))
            },
        }
    }
    /// Deep-copy this cache into an independent instance with no shared backing
    /// storage (`Conversation checkpoint`, ADR-0022).
    ///
    /// On paged Metal/WGPU stores, active pages are copied into a freshly
    /// allocated private atlas so subsequent writes never touch the original pool.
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
    #[cfg(any(feature = "wgpu", feature = "metal"))]
    /// Number of GPU page copies performed by copy-on-write on this cache's backing pool.
    pub fn cow_page_copies(&self) -> u64 {
        self.store
            .as_ref()
            .map_or(0, |s| s.pool.lock().unwrap().cow_page_copies)
    }
    #[cfg(any(feature = "wgpu", feature = "metal"))]
    /// Reference count of the shared paged-KV pool backing this cache (0 if unallocated or dense).
    pub fn paged_pool_refcount(&self) -> usize {
        self.store
            .as_ref()
            .map_or(0, |s| Arc::strong_count(&s.pool))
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
            let kv = k.dims()[1];
            let needed = self.len.div_ceil(PAGE);
            let store = self
                .store
                .get_or_insert_with(|| Store::new_for(b, needed, kv, d, &q.device(), q.dtype()));
            return store.forward(q, k, v, options);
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
const PAGE: usize = 16;

#[cfg(any(feature = "wgpu", feature = "metal"))]
struct SharedPool {
    atlas: Option<Tensor<5>>,
    capacity: usize,
    refcounts: Vec<usize>,
    free_pages: Vec<usize>,
    last_reader: Option<Tensor<3>>,
    kv: usize,
    d: usize,
    cow_page_copies: u64,
}

#[cfg(any(feature = "wgpu", feature = "metal"))]
impl SharedPool {
    fn new(initial_pages: usize, kv: usize, d: usize, device: &Device, dtype: DType) -> Self {
        let capacity = initial_pages.max(1).next_power_of_two();
        let atlas = Tensor::empty([capacity, 2, PAGE, kv, d], (device, dtype));
        let refcounts = vec![0; capacity];
        let free_pages = (0..capacity).rev().collect();
        Self {
            atlas: Some(atlas),
            capacity,
            refcounts,
            free_pages,
            last_reader: None,
            kv,
            d,
            cow_page_copies: 0,
        }
    }

    fn ensure_free(&mut self, count: usize) {
        if self.free_pages.len() >= count {
            return;
        }
        let deficit = count - self.free_pages.len();
        let new_cap = (self.capacity + deficit).next_power_of_two();
        let old = self.atlas.as_ref().expect("atlas must exist");
        let next = Tensor::empty(
            [new_cap, 2, PAGE, self.kv, self.d],
            (&old.device(), old.dtype()),
        )
        .slice_assign(
            [0..self.capacity, 0..2, 0..PAGE, 0..self.kv, 0..self.d],
            old.clone(),
        );
        self.atlas = Some(next);
        self.refcounts.resize(new_cap, 0);
        for p in (self.capacity..new_cap).rev() {
            self.free_pages.push(p);
        }
        self.capacity = new_cap;
    }

    fn alloc_page(&mut self) -> usize {
        let phys = self.free_pages.pop().expect("caller ensured free pages");
        debug_assert_eq!(self.refcounts[phys], 0);
        self.refcounts[phys] = 1;
        phys
    }

    fn retain_page(&mut self, phys: usize) {
        debug_assert!(self.refcounts[phys] >= 1);
        self.refcounts[phys] += 1;
    }

    fn release_page(&mut self, phys: usize) {
        debug_assert!(self.refcounts[phys] >= 1);
        self.refcounts[phys] -= 1;
        if self.refcounts[phys] == 0 {
            self.free_pages.push(phys);
        }
    }
}

#[cfg(any(feature = "wgpu", feature = "metal"))]
fn gather_batch_history(
    atlas: &Tensor<5>,
    pages: &[usize],
    which: usize,
    len: usize,
    kv: usize,
    d: usize,
) -> Tensor<4> {
    debug_assert!(!pages.is_empty());
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut run_start = pages[0];
    let mut run_len = 1usize;
    for &p in &pages[1..] {
        if p == run_start + run_len {
            run_len += 1;
        } else {
            runs.push((run_start, run_len));
            run_start = p;
            run_len = 1;
        }
    }
    runs.push((run_start, run_len));
    let gathered = if runs.len() == 1 {
        let (s, c) = runs[0];
        atlas
            .clone()
            .slice([s..s + c, which..which + 1, 0..PAGE, 0..kv, 0..d])
    } else {
        let parts: Vec<Tensor<5>> = runs
            .into_iter()
            .map(|(s, c)| {
                atlas
                    .clone()
                    .slice([s..s + c, which..which + 1, 0..PAGE, 0..kv, 0..d])
            })
            .collect();
        Tensor::cat(parts, 0)
    };
    gathered
        .reshape([1, pages.len() * PAGE, kv, d])
        .slice([0..1, 0..len, 0..kv, 0..d])
        .swap_dims(1, 2)
}

#[cfg(any(feature = "wgpu", feature = "metal"))]
struct Store {
    pool: Arc<Mutex<SharedPool>>,
    tables: Vec<Vec<usize>>,
}

#[cfg(any(feature = "wgpu", feature = "metal"))]
impl Drop for Store {
    fn drop(&mut self) {
        if let Ok(mut pool) = self.pool.lock() {
            for batch_table in &self.tables {
                for &phys in batch_table {
                    pool.release_page(phys);
                }
            }
        }
    }
}

#[cfg(any(feature = "wgpu", feature = "metal"))]
impl Store {
    fn new_for(
        b: usize,
        needed: usize,
        kv: usize,
        d: usize,
        device: &Device,
        dtype: DType,
    ) -> Self {
        let pool = SharedPool::new(b * needed, kv, d, device, dtype);
        Self {
            pool: Arc::new(Mutex::new(pool)),
            tables: vec![Vec::new(); b],
        }
    }

    fn cow_clone(&self, len: usize) -> Self {
        let active_pages = len.div_ceil(PAGE);
        let mut pool = self.pool.lock().unwrap();
        let tables: Vec<Vec<usize>> = self
            .tables
            .iter()
            .map(|t| {
                let slice = &t[..active_pages.min(t.len())];
                for &phys in slice {
                    pool.retain_page(phys);
                }
                slice.to_vec()
            })
            .collect();
        Self {
            pool: Arc::clone(&self.pool),
            tables,
        }
    }

    fn deep_clone(&self, len: usize) -> Self {
        let needed = len.div_ceil(PAGE);
        let pool = self.pool.lock().unwrap();
        let atlas = pool.atlas.as_ref().expect("atlas must exist");
        let b = self.tables.len();
        let active_pages = self.tables.first().map_or(0, |t| needed.min(t.len()));
        if active_pages == 0 || b == 0 {
            return Self::new_for(b, 1, pool.kv, pool.d, &atlas.device(), atlas.dtype());
        }
        let total = b * active_pages;
        let capacity = total.next_power_of_two();
        let mut next = Tensor::empty(
            [capacity, 2, PAGE, pool.kv, pool.d],
            (&atlas.device(), atlas.dtype()),
        );
        let mut new_tables = Vec::with_capacity(b);
        let mut dst = 0usize;
        for batch_table in &self.tables {
            let mut nt = Vec::with_capacity(active_pages);
            for &src in &batch_table[..active_pages] {
                next = next.slice_assign(
                    [dst..dst + 1, 0..2, 0..PAGE, 0..pool.kv, 0..pool.d],
                    atlas
                        .clone()
                        .slice([src..src + 1, 0..2, 0..PAGE, 0..pool.kv, 0..pool.d]),
                );
                nt.push(dst);
                dst += 1;
            }
            new_tables.push(nt);
        }
        let mut refcounts = vec![0; capacity];
        for rc in &mut refcounts[..total] {
            *rc = 1;
        }
        let free_pages = (total..capacity).rev().collect();
        let new_pool = SharedPool {
            atlas: Some(next),
            capacity,
            refcounts,
            free_pages,
            last_reader: None,
            kv: pool.kv,
            d: pool.d,
            cow_page_copies: 0,
        };
        Self {
            pool: Arc::new(Mutex::new(new_pool)),
            tables: new_tables,
        }
    }

    fn forward(
        &mut self,
        q: Tensor<4>,
        k: Tensor<4>,
        v: Tensor<4>,
        options: AttentionOptions,
    ) -> Tensor<4> {
        let [b, heads, n, d] = q.dims();
        let kv = k.dims()[1];
        let len = options.offset + n;
        let needed = len.div_ceil(PAGE);
        assert_eq!(self.tables.len(), b, "paged cache batch size changed");

        let mut pool = self.pool.lock().unwrap();
        assert_eq!(pool.kv, kv);
        assert_eq!(pool.d, d);
        {
            let atlas_ref = pool.atlas.as_ref().expect("atlas must exist");
            assert_eq!(atlas_ref.dtype(), q.dtype());
            assert_eq!(atlas_ref.device(), q.device());
        }

        let first_lp = options.offset / PAGE;
        let last_lp = (len - 1) / PAGE;
        let pool_shared = Arc::strong_count(&self.pool) > 1;

        // Count fresh physical pages required (COW splits + newly appended pages).
        let mut alloc_needed = 0usize;
        for batch_table in &self.tables {
            let existing = batch_table.len();
            alloc_needed += needed.saturating_sub(existing);
            if pool_shared && first_lp < existing {
                let cow_end = last_lp.min(existing - 1);
                for &phys in &batch_table[first_lp..=cow_end] {
                    if pool.refcounts[phys] > 1 {
                        alloc_needed += 1;
                    }
                }
            }
        }
        pool.ensure_free(alloc_needed);

        let mut copies: Vec<u32> = Vec::new();
        let mut to_release: Vec<usize> = Vec::new();
        for batch_table in &mut self.tables {
            let existing = batch_table.len();
            if pool_shared && first_lp < existing {
                let cow_end = last_lp.min(existing - 1);
                for (lp, slot_ref) in batch_table
                    .iter_mut()
                    .enumerate()
                    .take(cow_end + 1)
                    .skip(first_lp)
                {
                    let old_phys = *slot_ref;
                    if pool.refcounts[old_phys] > 1 {
                        let new_phys = pool.alloc_page();
                        // Only copy the old page if tokens strictly before `options.offset`
                        // inside this page must be preserved.
                        if options.offset > lp * PAGE {
                            copies.push(old_phys as u32);
                            copies.push(new_phys as u32);
                            pool.cow_page_copies += 1;
                        }
                        *slot_ref = new_phys;
                        to_release.push(old_phys);
                    }
                }
            }
            while batch_table.len() < needed {
                batch_table.push(pool.alloc_page());
            }
            while batch_table.len() > needed {
                if let Some(old_phys) = batch_table.pop() {
                    to_release.push(old_phys);
                }
            }
        }

        let mut table: Vec<u32> = Vec::with_capacity(b * needed);
        for batch_table in &self.tables {
            for &phys in batch_table {
                table.push(phys as u32);
            }
        }
        let mut rows: Vec<u32> = Vec::with_capacity(b * n * 3);
        for (i, batch_table) in self.tables.iter().enumerate() {
            let table_start = (i * needed) as u32;
            for p in options.offset..len {
                let phys = batch_table[p / PAGE];
                let slot = phys * PAGE + (p % PAGE);
                rows.push(p as u32);
                rows.push(table_start);
                rows.push(slot as u32);
            }
        }

        let atlas = pool.atlas.take().expect("atlas must exist");
        let queries = q.clone().swap_dims(1, 2).reshape([b * n, heads, d]);
        // SAFETY: every written destination page has refcount == 1 (private to this Store),
        // copy sources are disjoint from destinations, and `last_reader` orders earlier readers.
        let atlas = unsafe {
            omni_kernel::paged::write(
                atlas,
                k.swap_dims(1, 2).reshape([b * n, kv, d]),
                v.swap_dims(1, 2).reshape([b * n, kv, d]),
                rows.clone(),
                copies,
                pool.last_reader.take(),
            )
        };
        let output = if n <= 8 {
            // SAFETY: all causal positions 0..len were written and mapped via `table`.
            unsafe { omni_kernel::paged::attend(queries, &atlas, rows, table) }
        } else {
            // Dense prefill gathers active logical pages in order for matrix attention.
            let histories = |which| {
                Tensor::cat(
                    (0..b)
                        .map(|i| gather_batch_history(&atlas, &self.tables[i], which, len, kv, d))
                        .collect(),
                    0,
                )
            };
            attention(q, histories(0), histories(1), options)
                .swap_dims(1, 2)
                .reshape([b * n, heads, d])
        };

        for old_phys in to_release {
            pool.release_page(old_phys);
        }
        pool.last_reader = Some(output.clone());
        pool.atlas = Some(atlas);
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

    fn run_cow_clone_isolation(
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
                        .map(|i| ((i * 19 + salt + seed * 197) as f32 * 0.049).sin() * 0.6)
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
        let opts = |offset: usize| AttentionOptions {
            causal: true,
            offset,
            ..Default::default()
        };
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

        // Empty cache cow_clone stays empty and reusable.
        let empty = DecodeCache::new(paged);
        assert!(empty.cow_clone().is_empty());

        for (b, d) in [(1, 8), (2, 64)] {
            // Case 1: Partial tail page (prefix_len = 20 = 16 + 4).
            // Only the 1 shared tail page per batch element should be COW-copied on first write.
            let (pq, pk, pv) = make_qkv(b, 20, d, 1);
            let (aq1, ak1, av1) = make_qkv(b, 18, d, 2);
            let (aq2, ak2, av2) = make_qkv(b, 1, d, 3);
            let (bq1, bk1, bv1) = make_qkv(b, 22, d, 4);
            let (bq2, bk2, bv2) = make_qkv(b, 1, d, 5);
            let (oq, ok, ov) = make_qkv(b, 40, d, 99);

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

            let mut live = DecodeCache::new(paged);
            let _ = run_step(&mut live, &pq, &pk, &pv, 0);
            let snap = live.cow_clone();
            assert_eq!(snap.len(), 20);
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            if paged && omni_kernel::paged::supported(device, precision.into()) {
                assert_eq!(snap.paged_pool_refcount(), 2);
                assert_eq!(snap.cow_page_copies(), 0);
            }

            let live_a1 = run_step(&mut live, &aq1, &ak1, &av1, 20);
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            if paged && omni_kernel::paged::supported(device, precision.into()) {
                // Prefix page 0 stays shared; only the 1 partial tail page per batch is copied.
                assert_eq!(live.cow_page_copies(), b as u64);
            }
            let live_a2 = run_step(&mut live, &aq2, &ak2, &av2, 38);
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            if paged && omni_kernel::paged::supported(device, precision.into()) {
                // Private tail page writes in-place without extra COW copies.
                assert_eq!(live.cow_page_copies(), b as u64);
            }
            // Rewind live to 0 and overwrite all slots (must not touch `snap`).
            let _ = run_step(&mut live, &oq, &ok, &ov, 0);
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            if paged && omni_kernel::paged::supported(device, precision.into()) {
                // Full-page rewind at offset=0 allocates fresh page 0 without copying old page 0.
                assert_eq!(live.cow_page_copies(), b as u64);
            }

            let mut r1 = snap.cow_clone();
            let r1_b1 = run_step(&mut r1, &bq1, &bk1, &bv1, 20);
            let r1_b2 = run_step(&mut r1, &bq2, &bk2, &bv2, 42);

            let mut r2 = snap.cow_clone();
            let r2_a1 = run_step(&mut r2, &aq1, &ak1, &av1, 20);
            let r2_a2 = run_step(&mut r2, &aq2, &ak2, &av2, 38);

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
            assert_eq!(live_a1_vec, r2_a1_vec);
            assert_eq!(live_a2_vec, r2_a2_vec);

            // Case 2: Exact page boundary (prefix_len = 16). Appending copies ZERO pages!
            let (pq16, pk16, pv16) = make_qkv(b, 16, d, 10);
            let (sq1, sk1, sv1) = make_qkv(b, 2, d, 11);
            let (sq2, sk2, sv2) = make_qkv(b, 2, d, 12);
            let mut exact = DecodeCache::new(paged);
            let _ = run_step(&mut exact, &pq16, &pk16, &pv16, 0);
            let exact_snap = exact.cow_clone();
            let mut e1 = exact_snap.cow_clone();
            let mut e2 = exact_snap.cow_clone();
            let out_e1 = run_step(&mut e1, &sq1, &sk1, &sv1, 16);
            let out_e2 = run_step(&mut e2, &sq2, &sk2, &sv2, 16);
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            if paged && omni_kernel::paged::supported(device, precision.into()) {
                assert_eq!(
                    exact_snap.cow_page_copies(),
                    0,
                    "exact page-boundary append must perform zero COW page copies"
                );
            }
            let _ = (to_vec(out_e1), to_vec(out_e2));
            // Drop diverged branches and confirm refcount drops back to 2 (exact + exact_snap).
            drop(e1);
            drop(e2);
            #[cfg(any(feature = "wgpu", feature = "metal"))]
            if paged && omni_kernel::paged::supported(device, precision.into()) {
                assert_eq!(exact_snap.paged_pool_refcount(), 2);
            }
        }
    }

    #[test]
    fn decode_cache_deep_clone_isolates_dense_and_cpu_paged() {
        run_deep_clone_isolation(&Device::flex(), FloatDType::F32, false, 1e-6);
        run_deep_clone_isolation(&Device::flex(), FloatDType::F32, true, 1e-6);
        run_cow_clone_isolation(&Device::flex(), FloatDType::F32, false, 1e-6);
        run_cow_clone_isolation(&Device::flex(), FloatDType::F32, true, 1e-6);
    }

    #[test]
    #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
    fn decode_cache_deep_clone_isolates_metal_dense_and_paged() {
        let device = crate::tensor::tests::metal_device();
        run_deep_clone_isolation(&device, FloatDType::F32, false, 3e-5);
        run_deep_clone_isolation(&device, FloatDType::F32, true, 3e-5);
        run_deep_clone_isolation(&device, FloatDType::F16, false, 2e-3);
        run_deep_clone_isolation(&device, FloatDType::F16, true, 2e-3);
        run_cow_clone_isolation(&device, FloatDType::F32, false, 3e-5);
        run_cow_clone_isolation(&device, FloatDType::F32, true, 3e-5);
        run_cow_clone_isolation(&device, FloatDType::F16, false, 2e-3);
        run_cow_clone_isolation(&device, FloatDType::F16, true, 2e-3);
    }
}
