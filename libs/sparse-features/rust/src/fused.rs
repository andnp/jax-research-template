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
        value[w] = simd.select_f32s(live, simd.sub_f32s(one, distance), zero);
        // d distance / dz = [high > 0] - [low > 0]; relu's gradient is 0 at 0, as in JAX.
        let dd = simd.sub_f32s(
            simd.select_f32s(simd.greater_than_f32s(high, zero), one, zero),
            simd.select_f32s(simd.greater_than_f32s(low, zero), one, zero),
        );
        slope[w] = simd.select_f32s(live, simd.sub_f32s(zero, dd), zero);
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
