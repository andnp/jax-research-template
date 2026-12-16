//! The fused boxes kernels, SIMD across samples; pulp picks the instruction set at run time.

use pulp::{bytemuck, Arch, Simd, WithSimd};
use std::sync::OnceLock;

use crate::boxes::Boxes;

/// Runs op on the best instruction set this CPU has, or on SPARSE_FEATURES_SIMD (scalar, v3, v4) for benchmarking.
pub fn run<Op: WithSimd>(op: Op) -> Op::Output {
    static CHOICE: OnceLock<String> = OnceLock::new();
    let choice = CHOICE.get_or_init(|| std::env::var("SPARSE_FEATURES_SIMD").unwrap_or_default());
    match choice.as_str() {
        "scalar" => Simd::vectorize(pulp::Scalar, op),
        #[cfg(target_arch = "x86_64")]
        "v3" => Simd::vectorize(pulp::x86::V3::try_new().expect("no AVX2"), op),
        #[cfg(target_arch = "x86_64")]
        "v4" => Simd::vectorize(pulp::x86::V4::try_new().expect("no AVX-512"), op),
        _ => {
            static ARCH: OnceLock<Arch> = OnceLock::new();
            ARCH.get_or_init(Arch::new).dispatch(op)
        }
    }
}

/// The widest vector pulp uses: 16 f32 lanes (AVX-512).
const MAX_LANES: usize = 16;

/// 1.5 · 2^23: adding then subtracting it rounds a small float to the nearest integer.
const MAGIC: f32 = 12_582_912.0;

#[inline(always)]
fn lanes_f32<S: Simd>(v: &S::f32s) -> &[f32] {
    bytemuck::cast_slice(core::slice::from_ref(v))
}

#[inline(always)]
fn lanes_i32<S: Simd>(v: &S::i32s) -> &[i32] {
    bytemuck::cast_slice(core::slice::from_ref(v))
}

/// W bin indices, values and d value / dz, one lane per sample.
type Bins<S, const W: usize> = ([<S as Simd>::i32s; W], [<S as Simd>::f32s; W], [<S as Simd>::f32s; W]);

/// FuzzyTiling.active for every lane.
#[inline(always)]
fn active<S: Simd, const W: usize>(simd: S, bx: &Boxes, z: S::f32s, offset: f32) -> Bins<S, W> {
    let zero = simd.splat_f32s(0.0);
    let one = simd.splat_f32s(1.0);
    let delta = simd.splat_f32s(bx.delta);
    let position = simd.div_f32s(simd.add_f32s(simd.add_f32s(z, one), simd.splat_f32s(offset)), delta);

    // floor(position), as a float and as an integer, by rounding to nearest and stepping down where that overshot.
    let magic = simd.splat_f32s(MAGIC);
    let shifted = simd.add_f32s(position, magic);
    let nearest = simd.sub_f32s(shifted, magic);
    let over = simd.greater_than_f32s(nearest, position);
    let floor = simd.select_f32s(over, simd.sub_f32s(nearest, one), nearest);
    let nearest_i = simd.sub_i32s(simd.transmute_i32s_f32s(shifted), simd.transmute_i32s_f32s(magic));
    let own = simd.select_i32s(over, simd.sub_i32s(nearest_i, simd.splat_i32s(1)), nearest_i);
    let within = simd.sub_f32s(position, floor);

    let eta = simd.splat_f32s(bx.fuzziness * bx.delta);
    let scale = simd.splat_f32s(bx.scale);
    let top = simd.splat_i32s(bx.bins as i32);
    let zero_i = simd.splat_i32s(0);
    let mut index = [zero_i; W];
    let mut value = [zero; W];
    let mut slope = [zero; W];
    for w in 0..W {
        let step = w as i32 - bx.reach;
        let stepf = simd.splat_f32s(step as f32);
        let i = simd.add_i32s(own, simd.splat_i32s(step));
        let low = simd.sub_f32s(stepf, within);
        let high = simd.sub_f32s(simd.sub_f32s(within, stepf), one);
        let distance = simd.mul_f32s(delta, simd.add_f32s(simd.max_f32s(low, zero), simd.max_f32s(high, zero)));
        let live = simd.and_m32s(
            simd.and_m32s(simd.greater_than_or_equal_i32s(i, zero_i), simd.less_than_or_equal_i32s(i, top)),
            simd.less_than_f32s(distance, eta),
        );
        index[w] = simd.max_i32s(simd.min_i32s(i, top), zero_i);
        value[w] = simd.select_f32s(live, simd.sub_f32s(one, simd.mul_f32s(distance, scale)), zero);
        // d distance / dz = [high > 0] - [low > 0]; relu's gradient is 0 at 0, as in JAX.
        let dd = simd.sub_f32s(
            simd.select_f32s(simd.greater_than_f32s(high, zero), one, zero),
            simd.select_f32s(simd.greater_than_f32s(low, zero), one, zero),
        );
        slope[w] = simd.select_f32s(live, simd.mul_f32s(simd.sub_f32s(zero, dd), scale), zero);
    }
    (index, value, slope)
}

/// z transposed to (U, B) so a run of samples is one contiguous load.
fn transpose(z: &[f32], b: usize, u: usize) -> Vec<f32> {
    let mut out = vec![0f32; b * u];
    for bi in 0..b {
        for ui in 0..u {
            out[ui * b + bi] = z[bi * u + ui];
        }
    }
    out
}

/// Eight independent partial sums so the reduction vectorises without reordering any one sum.
#[inline(always)]
fn dot(x: &[f32], y: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let (xc, xr) = x.as_chunks::<8>();
    let (yc, yr) = y.as_chunks::<8>();
    for (cx, cy) in xc.iter().zip(yc) {
        for k in 0..8 {
            acc[k] += cx[k] * cy[k];
        }
    }
    for (p, q) in xr.iter().zip(yr) {
        acc[0] += p * q;
    }
    acc.iter().sum()
}

pub struct Read<'a, const A: usize, const W: usize> {
    pub bx: &'a Boxes,
    pub table: &'a [f32],
    pub z: &'a [f32],
    pub q: &'a mut [f32],
    pub b: usize,
    pub u: usize,
}

impl<const A: usize, const W: usize> WithSimd for Read<'_, A, W> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let Read { bx, table, z, q, b, u } = self;
        if rows_fit::<S, A, W>(bx) {
            q.fill(0.0);
            return read_rows::<S, A, W>(simd, bx, table, z, q, b, u);
        }
        let zt = transpose(z, b, u);
        let lanes = S::F32_LANES;
        let side = simd.splat_i32s(bx.bins as i32 + 1);
        let cells = bx.cells();
        let mut b0 = 0;
        while b0 < b {
            let live = lanes.min(b - b0);
            // Per-lane sums in scalar registers: the SIMD work is the bin arithmetic, the reads are scalar.
            let mut acc = [[0.0f32; A]; MAX_LANES];
            for g in 0..u / 2 {
                let za = simd.partial_load_f32s(&zt[2 * g * b + b0..2 * g * b + b0 + live]);
                let zb = simd.partial_load_f32s(&zt[(2 * g + 1) * b + b0..(2 * g + 1) * b + b0 + live]);
                for t in 0..bx.tilings {
                    let (i0, v0, _) = active::<S, W>(simd, bx, za, bx.offsets[0][t]);
                    let (i1, v1, _) = active::<S, W>(simd, bx, zb, bx.offsets[1][t]);
                    let base = simd.splat_i32s(((g * bx.tilings + t) * cells) as i32);
                    for w1 in 0..W {
                        let line = simd.add_i32s(base, simd.mul_i32s(i1[w1], side));
                        for w0 in 0..W {
                            let v = simd.mul_f32s(v1[w1], v0[w0]);
                            let row = simd.add_i32s(line, i0[w0]);
                            let (rows, vs) = (lanes_i32::<S>(&row), lanes_f32::<S>(&v));
                            for s in 0..live {
                                let at = rows[s] as usize * A;
                                for a in 0..A {
                                    acc[s][a] += vs[s] * unsafe { *table.get_unchecked(at + a) };
                                }
                            }
                        }
                    }
                }
            }
            for s in 0..live {
                for a in 0..A {
                    q[(b0 + s) * A + a] = acc[s][a];
                }
            }
            b0 += lanes;
        }
    }
}


/// Read for a head wider than the eight actions Read is monomorphised over.
pub struct ReadWide<'a, const W: usize> {
    pub bx: &'a Boxes,
    pub table: &'a [f32],
    pub z: &'a [f32],
    pub q: &'a mut [f32],
    pub a: usize,
    pub b: usize,
    pub u: usize,
}

impl<const W: usize> WithSimd for ReadWide<'_, W> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let ReadWide { bx, table, z, q, a, b, u } = self;
        let zt = transpose(z, b, u);
        let lanes = S::F32_LANES;
        let side = simd.splat_i32s(bx.bins as i32 + 1);
        let cells = bx.cells();
        let mut acc = vec![0.0f32; MAX_LANES * a];
        let mut b0 = 0;
        while b0 < b {
            let live = lanes.min(b - b0);
            acc.fill(0.0);
            for g in 0..u / 2 {
                let za = simd.partial_load_f32s(&zt[2 * g * b + b0..2 * g * b + b0 + live]);
                let zb = simd.partial_load_f32s(&zt[(2 * g + 1) * b + b0..(2 * g + 1) * b + b0 + live]);
                for t in 0..bx.tilings {
                    let (i0, v0, _) = active::<S, W>(simd, bx, za, bx.offsets[0][t]);
                    let (i1, v1, _) = active::<S, W>(simd, bx, zb, bx.offsets[1][t]);
                    let base = simd.splat_i32s(((g * bx.tilings + t) * cells) as i32);
                    for w1 in 0..W {
                        let line = simd.add_i32s(base, simd.mul_i32s(i1[w1], side));
                        for w0 in 0..W {
                            let v = simd.mul_f32s(v1[w1], v0[w0]);
                            let row = simd.add_i32s(line, i0[w0]);
                            let (rows, vs) = (lanes_i32::<S>(&row), lanes_f32::<S>(&v));
                            for s in 0..live {
                                let at = rows[s] as usize * a;
                                for (dst, t) in acc[s * a..(s + 1) * a].iter_mut().zip(&table[at..at + a]) {
                                    *dst += vs[s] * t;
                                }
                            }
                        }
                    }
                }
            }
            for s in 0..live {
                q[(b0 + s) * a..(b0 + s + 1) * a].copy_from_slice(&acc[s * a..(s + 1) * a]);
            }
            b0 += lanes;
        }
    }
}

pub struct Grad<'a, const A: usize, const W: usize> {
    pub bx: &'a Boxes,
    pub table: &'a [f32],
    pub dtable: &'a mut [f32],
    pub z: &'a [f32],
    pub g: &'a [f32],
    pub dz: &'a mut [f32],
    pub b: usize,
    pub u: usize,
}

impl<const A: usize, const W: usize> WithSimd for Grad<'_, A, W> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        if rows_fit::<S, A, W>(self.bx) {
            return grad_rows::<S, A, W>(simd, self);
        }
        let Grad { bx, table, dtable, z, g, dz, b, u } = self;
        let zt = transpose(z, b, u);
        let lanes = S::F32_LANES;
        let side = simd.splat_i32s(bx.bins as i32 + 1);
        let cells = bx.cells();
        let zero = simd.splat_f32s(0.0);
        let mut b0 = 0;
        while b0 < b {
            let live = lanes.min(b - b0);
            let mut gl = [[0.0f32; A]; MAX_LANES];
            for s in 0..live {
                for a in 0..A {
                    gl[s][a] = g[(b0 + s) * A + a];
                }
            }
            for gi in 0..u / 2 {
                let za = simd.partial_load_f32s(&zt[2 * gi * b + b0..2 * gi * b + b0 + live]);
                let zb = simd.partial_load_f32s(&zt[(2 * gi + 1) * b + b0..(2 * gi + 1) * b + b0 + live]);
                let (mut dza, mut dzb) = (zero, zero);
                for t in 0..bx.tilings {
                    let (i0, v0, s0) = active::<S, W>(simd, bx, za, bx.offsets[0][t]);
                    let (i1, v1, s1) = active::<S, W>(simd, bx, zb, bx.offsets[1][t]);
                    let base = simd.splat_i32s(((gi * bx.tilings + t) * cells) as i32);
                    let mut dv0 = [zero; W];
                    let mut dv1 = [zero; W];
                    for w1 in 0..W {
                        let line = simd.add_i32s(base, simd.mul_i32s(i1[w1], side));
                        for w0 in 0..W {
                            let v = simd.mul_f32s(v1[w1], v0[w0]);
                            let row = simd.add_i32s(line, i0[w0]);
                            let (rows, vs) = (lanes_i32::<S>(&row), lanes_f32::<S>(&v));
                            // Per lane: the cell's gradient, and its scatter (lanes may share a row, so it is scalar).
                            let mut dcell = zero;
                            let cell: &mut [f32] = bytemuck::cast_slice_mut(core::slice::from_mut(&mut dcell));
                            for s in 0..live {
                                let at = rows[s] as usize * A;
                                let mut d = 0.0f32;
                                for a in 0..A {
                                    let ga = gl[s][a];
                                    unsafe {
                                        d += *table.get_unchecked(at + a) * ga;
                                        *dtable.get_unchecked_mut(at + a) += vs[s] * ga;
                                    }
                                }
                                cell[s] = d;
                            }
                            dv1[w1] = simd.mul_add_f32s(dcell, v0[w0], dv1[w1]);
                            dv0[w0] = simd.mul_add_f32s(dcell, v1[w1], dv0[w0]);
                        }
                    }
                    for w in 0..W {
                        dza = simd.mul_add_f32s(dv0[w], s0[w], dza);
                        dzb = simd.mul_add_f32s(dv1[w], s1[w], dzb);
                    }
                }
                let (da, db) = (lanes_f32::<S>(&dza), lanes_f32::<S>(&dzb));
                for s in 0..live {
                    dz[(b0 + s) * u + 2 * gi] = da[s];
                    dz[(b0 + s) * u + 2 * gi + 1] = db[s];
                }
            }
            b0 += lanes;
        }
    }
}

/// Grad for a head wider than the eight actions Grad is monomorphised over.
pub struct GradWide<'a, const W: usize> {
    pub bx: &'a Boxes,
    pub table: &'a [f32],
    pub dtable: &'a mut [f32],
    pub z: &'a [f32],
    pub g: &'a [f32],
    pub dz: &'a mut [f32],
    pub a: usize,
    pub b: usize,
    pub u: usize,
}

impl<const W: usize> WithSimd for GradWide<'_, W> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let GradWide { bx, table, dtable, z, g, dz, a, b, u } = self;
        let zt = transpose(z, b, u);
        let lanes = S::F32_LANES;
        let side = simd.splat_i32s(bx.bins as i32 + 1);
        let cells = bx.cells();
        let zero = simd.splat_f32s(0.0);
        let mut gl = vec![0.0f32; MAX_LANES * a];
        let mut b0 = 0;
        while b0 < b {
            let live = lanes.min(b - b0);
            for s in 0..live {
                gl[s * a..(s + 1) * a].copy_from_slice(&g[(b0 + s) * a..(b0 + s + 1) * a]);
            }
            for gi in 0..u / 2 {
                let za = simd.partial_load_f32s(&zt[2 * gi * b + b0..2 * gi * b + b0 + live]);
                let zb = simd.partial_load_f32s(&zt[(2 * gi + 1) * b + b0..(2 * gi + 1) * b + b0 + live]);
                let (mut dza, mut dzb) = (zero, zero);
                for t in 0..bx.tilings {
                    let (i0, v0, s0) = active::<S, W>(simd, bx, za, bx.offsets[0][t]);
                    let (i1, v1, s1) = active::<S, W>(simd, bx, zb, bx.offsets[1][t]);
                    let base = simd.splat_i32s(((gi * bx.tilings + t) * cells) as i32);
                    let mut dv0 = [zero; W];
                    let mut dv1 = [zero; W];
                    for w1 in 0..W {
                        let line = simd.add_i32s(base, simd.mul_i32s(i1[w1], side));
                        for w0 in 0..W {
                            let v = simd.mul_f32s(v1[w1], v0[w0]);
                            let row = simd.add_i32s(line, i0[w0]);
                            let (rows, vs) = (lanes_i32::<S>(&row), lanes_f32::<S>(&v));
                            let mut dcell = zero;
                            let cell: &mut [f32] = bytemuck::cast_slice_mut(core::slice::from_mut(&mut dcell));
                            for s in 0..live {
                                let at = rows[s] as usize * a;
                                let ga_s = &gl[s * a..(s + 1) * a];
                                let d = dot(&table[at..at + a], ga_s);
                                for (dt, ga) in dtable[at..at + a].iter_mut().zip(ga_s) {
                                    *dt += vs[s] * ga;
                                }
                                cell[s] = d;
                            }
                            dv1[w1] = simd.mul_add_f32s(dcell, v0[w0], dv1[w1]);
                            dv0[w0] = simd.mul_add_f32s(dcell, v1[w1], dv0[w0]);
                        }
                    }
                    for w in 0..W {
                        dza = simd.mul_add_f32s(dv0[w], s0[w], dza);
                        dzb = simd.mul_add_f32s(dv1[w], s1[w], dzb);
                    }
                }
                let (da, db) = (lanes_f32::<S>(&dza), lanes_f32::<S>(&dzb));
                for s in 0..live {
                    dz[(b0 + s) * u + 2 * gi] = da[s];
                    dz[(b0 + s) * u + 2 * gi + 1] = db[s];
                }
            }
            b0 += lanes;
        }
    }
}

/// GradWide's units gradient alone, for a table that is updated in place rather than gradded.
pub struct UnitsGrad<'a, const W: usize> {
    pub bx: &'a Boxes,
    pub table: &'a [f32],
    pub z: &'a [f32],
    pub g: &'a [f32],
    pub dz: &'a mut [f32],
    pub a: usize,
    pub b: usize,
    pub u: usize,
}

impl<const W: usize> WithSimd for UnitsGrad<'_, W> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let UnitsGrad { bx, table, z, g, dz, a, b, u } = self;
        let zt = transpose(z, b, u);
        let lanes = S::F32_LANES;
        let side = simd.splat_i32s(bx.bins as i32 + 1);
        let cells = bx.cells();
        let zero = simd.splat_f32s(0.0);
        let mut gl = vec![0.0f32; MAX_LANES * a];
        let mut b0 = 0;
        while b0 < b {
            let live = lanes.min(b - b0);
            for s in 0..live {
                gl[s * a..(s + 1) * a].copy_from_slice(&g[(b0 + s) * a..(b0 + s + 1) * a]);
            }
            for gi in 0..u / 2 {
                let za = simd.partial_load_f32s(&zt[2 * gi * b + b0..2 * gi * b + b0 + live]);
                let zb = simd.partial_load_f32s(&zt[(2 * gi + 1) * b + b0..(2 * gi + 1) * b + b0 + live]);
                let (mut dza, mut dzb) = (zero, zero);
                for t in 0..bx.tilings {
                    let (i0, v0, s0) = active::<S, W>(simd, bx, za, bx.offsets[0][t]);
                    let (i1, v1, s1) = active::<S, W>(simd, bx, zb, bx.offsets[1][t]);
                    let base = simd.splat_i32s(((gi * bx.tilings + t) * cells) as i32);
                    let mut dv0 = [zero; W];
                    let mut dv1 = [zero; W];
                    for w1 in 0..W {
                        let line = simd.add_i32s(base, simd.mul_i32s(i1[w1], side));
                        for w0 in 0..W {
                            let row = simd.add_i32s(line, i0[w0]);
                            let rows = lanes_i32::<S>(&row);
                            let mut dcell = zero;
                            let cell: &mut [f32] = bytemuck::cast_slice_mut(core::slice::from_mut(&mut dcell));
                            for s in 0..live {
                                let at = rows[s] as usize * a;
                                cell[s] = dot(&table[at..at + a], &gl[s * a..(s + 1) * a]);
                            }
                            dv1[w1] = simd.mul_add_f32s(dcell, v0[w0], dv1[w1]);
                            dv0[w0] = simd.mul_add_f32s(dcell, v1[w1], dv0[w0]);
                        }
                    }
                    for w in 0..W {
                        dza = simd.mul_add_f32s(dv0[w], s0[w], dza);
                        dzb = simd.mul_add_f32s(dv1[w], s1[w], dzb);
                    }
                }
                let (da, db) = (lanes_f32::<S>(&dza), lanes_f32::<S>(&dzb));
                for s in 0..live {
                    dz[(b0 + s) * u + 2 * gi] = da[s];
                    dz[(b0 + s) * u + 2 * gi + 1] = db[s];
                }
            }
            b0 += lanes;
        }
    }
}

/// Subtracts Σ v · g from the cells the batch activates; the caller has already scaled g by the step.
pub struct Sgd<'a, const W: usize> {
    pub bx: &'a Boxes,
    pub table: &'a mut [f32],
    pub z: &'a [f32],
    pub g: &'a [f32],
    pub a: usize,
    pub b: usize,
    pub u: usize,
}

impl<const W: usize> WithSimd for Sgd<'_, W> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let Sgd { bx, table, z, g, a, b, u } = self;
        let zt = transpose(z, b, u);
        let lanes = S::F32_LANES;
        let side = simd.splat_i32s(bx.bins as i32 + 1);
        let cells = bx.cells();
        let mut gl = vec![0.0f32; MAX_LANES * a];
        let mut b0 = 0;
        while b0 < b {
            let live = lanes.min(b - b0);
            for s in 0..live {
                gl[s * a..(s + 1) * a].copy_from_slice(&g[(b0 + s) * a..(b0 + s + 1) * a]);
            }
            for gi in 0..u / 2 {
                let za = simd.partial_load_f32s(&zt[2 * gi * b + b0..2 * gi * b + b0 + live]);
                let zb = simd.partial_load_f32s(&zt[(2 * gi + 1) * b + b0..(2 * gi + 1) * b + b0 + live]);
                for t in 0..bx.tilings {
                    let (i0, v0, _) = active::<S, W>(simd, bx, za, bx.offsets[0][t]);
                    let (i1, v1, _) = active::<S, W>(simd, bx, zb, bx.offsets[1][t]);
                    let base = simd.splat_i32s(((gi * bx.tilings + t) * cells) as i32);
                    for w1 in 0..W {
                        let line = simd.add_i32s(base, simd.mul_i32s(i1[w1], side));
                        for w0 in 0..W {
                            let v = simd.mul_f32s(v1[w1], v0[w0]);
                            let row = simd.add_i32s(line, i0[w0]);
                            let (rows, vs) = (lanes_i32::<S>(&row), lanes_f32::<S>(&v));
                            for s in 0..live {
                                let at = rows[s] as usize * a;
                                for (dst, ga) in table[at..at + a].iter_mut().zip(&gl[s * a..(s + 1) * a]) {
                                    *dst -= vs[s] * ga;
                                }
                            }
                        }
                    }
                }
            }
            b0 += lanes;
        }
    }
}

/// One tiling of one pair, for every lane, laid out by window row.
/// starts[w1]: the table offset of row w1's first cell; member 0's W cells follow it contiguously.
/// The window is shifted inward at the grid's edges so all W cells exist, so cells[k] / cell_slopes[k]
/// are member 0's value / slope for the k-th cell of the row (0 for a cell outside the window).
struct Rows<S: Simd, const W: usize> {
    starts: [S::i32s; W],
    values: [S::f32s; W],
    slopes: [S::f32s; W],
    cells: [S::f32s; W],
    cell_slopes: [S::f32s; W],
}

impl<S: Simd, const W: usize> Clone for Rows<S, W> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<S: Simd, const W: usize> Copy for Rows<S, W> {}

#[inline(always)]
fn rows<S: Simd, const A: usize, const W: usize, const GRAD: bool>(simd: S, bx: &Boxes, za: S::f32s, zb: S::f32s, t: usize, base: i32) -> Rows<S, W> {
    let (i0, v0, s0) = active::<S, W>(simd, bx, za, bx.offsets[0][t]);
    let (i1, v1, s1) = active::<S, W>(simd, bx, zb, bx.offsets[1][t]);
    let reach = simd.splat_i32s(bx.reach);
    let first = simd.sub_i32s(i0[bx.reach as usize], reach);
    let start = simd.max_i32s(simd.min_i32s(first, simd.splat_i32s(bx.bins as i32 + 1 - W as i32)), simd.splat_i32s(0));
    let shift = simd.sub_i32s(start, first);
    let zero = simd.splat_f32s(0.0);
    let mut cells = [zero; W];
    let mut cell_slopes = [zero; W];
    // Cell k of the row is window position k + shift, with shift in -reach..=reach and 0 away from the edges.
    for d in -bx.reach..=bx.reach {
        let hit = simd.equal_i32s(shift, simd.splat_i32s(d));
        for k in 0..W {
            let w = k as i32 + d;
            if w < 0 || w >= W as i32 {
                continue;
            }
            cells[k] = simd.select_f32s(hit, v0[w as usize], cells[k]);
            if GRAD {
                cell_slopes[k] = simd.select_f32s(hit, s0[w as usize], cell_slopes[k]);
            }
        }
    }
    let side = simd.splat_i32s(bx.bins as i32 + 1);
    let width = simd.splat_i32s(A as i32);
    let mut starts = [simd.splat_i32s(0); W];
    for w1 in 0..W {
        let row = simd.add_i32s(simd.add_i32s(simd.splat_i32s(base), simd.mul_i32s(i1[w1], side)), start);
        starts[w1] = simd.mul_i32s(row, width);
    }
    // The forward pass never reads slopes, so it skips selecting them.
    let slopes = if GRAD { s1 } else { [zero; W] };
    Rows { starts, values: v1, slopes, cells, cell_slopes }
}

#[inline(always)]
fn lane_i<S: Simd>(v: &S::i32s, s: usize) -> usize {
    unsafe { *lanes_i32::<S>(v).get_unchecked(s) as usize }
}

#[inline(always)]
fn lane_f<S: Simd>(v: &S::f32s, s: usize) -> f32 {
    unsafe { *lanes_f32::<S>(v).get_unchecked(s) }
}

/// A window row as at most two vectors: one on AVX-512, two on AVX2.
type Vecs<S> = [<S as Simd>::f32s; 2];

/// The chunks of a row a kernel touches: W·A floats, in vectors of the running instruction set.
#[inline(always)]
fn chunks<S: Simd, const A: usize, const W: usize>() -> usize {
    (W * A).div_ceil(S::F32_LANES)
}

/// Whether the vector row kernels apply: a row must fit in two vectors.
pub fn rows_fit<S: Simd, const A: usize, const W: usize>(bx: &Boxes) -> bool {
    S::F32_LANES >= 8 && W * A <= 2 * S::F32_LANES && bx.bins + 1 >= W
}

#[inline(always)]
fn load_row<S: Simd, const A: usize, const W: usize>(simd: S, table: &[f32], at: usize) -> Vecs<S> {
    let lanes = S::F32_LANES;
    let n = chunks::<S, A, W>();
    let mut out = [simd.splat_f32s(0.0); 2];
    if at + n * lanes <= table.len() {
        for c in 0..n {
            out[c] = unsafe { (table.as_ptr().add(at + c * lanes) as *const S::f32s).read_unaligned() };
        }
        return out;
    }
    for c in 0..n {
        out[c] = simd.partial_load_f32s(&table[(at + c * lanes).min(table.len())..]);
    }
    out
}

/// Whether cell k of a row has any lanes in vector c; known at compile time, so the skipped work disappears.
#[inline(always)]
fn overlaps<S: Simd, const A: usize>(k: usize, c: usize) -> bool {
    k * A < (c + 1) * S::F32_LANES && (k + 1) * A > c * S::F32_LANES
}

/// masks[k]: 1 on the lanes of a row's k-th cell, 0 elsewhere.
#[inline(always)]
fn cell_masks<S: Simd, const A: usize, const W: usize>(simd: S) -> [Vecs<S>; W] {
    let lanes = S::F32_LANES;
    let mut masks = [[simd.splat_f32s(0.0); 2]; W];
    for k in 0..W {
        for c in 0..chunks::<S, A, W>() {
            let slots: &mut [f32] = bytemuck::cast_slice_mut(core::slice::from_mut(&mut masks[k][c]));
            for (l, slot) in slots.iter_mut().enumerate() {
                let j = c * lanes + l;
                *slot = if j >= k * A && j < (k + 1) * A { 1.0 } else { 0.0 };
            }
        }
    }
    masks
}

#[inline(always)]
pub fn read_rows<S: Simd, const A: usize, const W: usize>(simd: S, bx: &Boxes, table: &[f32], z: &[f32], q: &mut [f32], b: usize, u: usize) {
    let zt = transpose(z, b, u);
    let lanes = S::F32_LANES;
    let n = chunks::<S, A, W>();
    let cells = bx.cells();
    let zero = simd.splat_f32s(0.0);
    let mut tiles: Vec<Rows<S, W>> = Vec::with_capacity(bx.tilings);
    let mut b0 = 0;
    while b0 < b {
        let live = lanes.min(b - b0);
        // sums[s][k]: row lanes weighted by cell k's member-0 value, folded to actions at the end.
        let mut sums = vec![[[zero; 2]; W]; live];
        for g in 0..u / 2 {
            let za = simd.partial_load_f32s(&zt[2 * g * b + b0..2 * g * b + b0 + live]);
            let zb = simd.partial_load_f32s(&zt[(2 * g + 1) * b + b0..(2 * g + 1) * b + b0 + live]);
            tiles.clear();
            for t in 0..bx.tilings {
                tiles.push(rows::<S, A, W, false>(simd, bx, za, zb, t, ((g * bx.tilings + t) * cells) as i32));
            }
            for s in 0..live {
                let mut sum = sums[s];
                for tile in &tiles {
                    let mut r = [zero; 2];
                    for w1 in 0..W {
                        let row = load_row::<S, A, W>(simd, table, lane_i::<S>(&tile.starts[w1], s));
                        let v = simd.splat_f32s(lane_f::<S>(&tile.values[w1], s));
                        for c in 0..n {
                            r[c] = simd.mul_add_f32s(v, row[c], r[c]);
                        }
                    }
                    for k in 0..W {
                        let e = simd.splat_f32s(lane_f::<S>(&tile.cells[k], s));
                        for c in 0..n {
                            if overlaps::<S, A>(k, c) {
                                sum[k][c] = simd.mul_add_f32s(e, r[c], sum[k][c]);
                            }
                        }
                    }
                }
                sums[s] = sum;
            }
        }
        for s in 0..live {
            for k in 0..W {
                let mut flat = [0.0f32; 2 * MAX_LANES];
                for c in 0..n {
                    flat[c * lanes..(c + 1) * lanes].copy_from_slice(lanes_f32::<S>(&sums[s][k][c]));
                }
                for a in 0..A {
                    q[(b0 + s) * A + a] += flat[k * A + a];
                }
            }
        }
        b0 += lanes;
    }
}

#[inline(always)]
pub fn grad_rows<S: Simd, const A: usize, const W: usize>(simd: S, op: Grad<'_, A, W>) {
    let Grad { bx, table, dtable, z, g, dz, b, u } = op;
    let zt = transpose(z, b, u);
    let lanes = S::F32_LANES;
    let n = chunks::<S, A, W>();
    let cells = bx.cells();
    let zero = simd.splat_f32s(0.0);
    let masks = cell_masks::<S, A, W>(simd);
    let mut inside = [simd.less_than_f32s(zero, zero); 2];
    for c in 0..n {
        let mut covered = zero;
        for k in 0..W {
            covered = simd.add_f32s(covered, masks[k][c]);
        }
        inside[c] = simd.less_than_f32s(zero, covered);
    }
    let mut tiles: Vec<Rows<S, W>> = Vec::with_capacity(bx.tilings);
    let mut b0 = 0;
    while b0 < b {
        let live = lanes.min(b - b0);
        for gi in 0..u / 2 {
            let za = simd.partial_load_f32s(&zt[2 * gi * b + b0..2 * gi * b + b0 + live]);
            let zb = simd.partial_load_f32s(&zt[(2 * gi + 1) * b + b0..(2 * gi + 1) * b + b0 + live]);
            tiles.clear();
            for t in 0..bx.tilings {
                tiles.push(rows::<S, A, W, true>(simd, bx, za, zb, t, ((gi * bx.tilings + t) * cells) as i32));
            }
            for s in 0..live {
                // gs: the sample's action gradients repeated for each cell of a row.
                let mut flat = [0.0f32; 2 * MAX_LANES];
                for k in 0..W {
                    flat[k * A..(k + 1) * A].copy_from_slice(&g[(b0 + s) * A..(b0 + s + 1) * A]);
                }
                let mut gs = [zero; 2];
                for c in 0..n {
                    gs[c] = simd.partial_load_f32s(&flat[c * lanes..(c + 1) * lanes]);
                }
                // dz0 = Σ (cell slopes · gs) ⊙ r and dz1 = Σ (cell values · gs) ⊙ q1, over the row's lanes, reduced once per pair.
                let (mut d0, mut d1) = ([zero; 2], [zero; 2]);
                for tile in &tiles {
                    let (mut e, mut es) = ([zero; 2], [zero; 2]);
                    for k in 0..W {
                        let c_k = simd.splat_f32s(lane_f::<S>(&tile.cells[k], s));
                        let s_k = simd.splat_f32s(lane_f::<S>(&tile.cell_slopes[k], s));
                        for c in 0..n {
                            if overlaps::<S, A>(k, c) {
                                e[c] = simd.mul_add_f32s(c_k, masks[k][c], e[c]);
                                es[c] = simd.mul_add_f32s(s_k, masks[k][c], es[c]);
                            }
                        }
                    }
                    let (mut eg, mut esg) = ([zero; 2], [zero; 2]);
                    for c in 0..n {
                        eg[c] = simd.mul_f32s(e[c], gs[c]);
                        esg[c] = simd.mul_f32s(es[c], gs[c]);
                    }
                    let (mut r, mut q1) = ([zero; 2], [zero; 2]);
                    for w1 in 0..W {
                        let at = lane_i::<S>(&tile.starts[w1], s);
                        let row = load_row::<S, A, W>(simd, table, at);
                        let v = simd.splat_f32s(lane_f::<S>(&tile.values[w1], s));
                        let sl = simd.splat_f32s(lane_f::<S>(&tile.slopes[w1], s));
                        for c in 0..n {
                            r[c] = simd.mul_add_f32s(v, row[c], r[c]);
                            q1[c] = simd.mul_add_f32s(sl, row[c], q1[c]);
                        }
                        // eg is 0 past the row's W·A lanes, so a full-width update adds exactly 0 to the next cells.
                        let len = dtable.len();
                        if at + n * lanes <= len {
                            for c in 0..n {
                                let p = unsafe { dtable.as_mut_ptr().add(at + c * lanes) as *mut S::f32s };
                                unsafe { p.write_unaligned(simd.mul_add_f32s(v, eg[c], p.read_unaligned())) };
                            }
                        } else {
                            for c in 0..n {
                                let tail = &mut dtable[(at + c * lanes).min(len)..];
                                let old = simd.partial_load_f32s(tail);
                                simd.partial_store_f32s(tail, simd.mul_add_f32s(v, eg[c], old));
                            }
                        }
                    }
                    for c in 0..n {
                        d0[c] = simd.mul_add_f32s(esg[c], r[c], d0[c]);
                        d1[c] = simd.mul_add_f32s(eg[c], q1[c], d1[c]);
                    }
                }
                // Lanes past W·A hold other cells' values, possibly non-finite, so they are selected away, not multiplied by 0.
                let (mut dz0, mut dz1) = (0.0f32, 0.0f32);
                for c in 0..n {
                    dz0 += simd.reduce_sum_f32s(simd.select_f32s(inside[c], d0[c], zero));
                    dz1 += simd.reduce_sum_f32s(simd.select_f32s(inside[c], d1[c], zero));
                }
                dz[(b0 + s) * u + 2 * gi] = dz0;
                dz[(b0 + s) * u + 2 * gi + 1] = dz1;
            }
        }
        b0 += lanes;
    }
}
