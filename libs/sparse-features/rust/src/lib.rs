// Index loops over the fixed window and action counts read like the maths they implement.
#![allow(clippy::needless_range_loop)]

mod boxes;
mod ffi;
mod fused;

use boxes::Boxes;
use ffi::*;
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict};
use std::ffi::{c_void, CStr};
use std::ptr::NonNull;
use std::ptr::null_mut;
use std::slice;

/// Monomorphises a kernel over the actions A and the window W, which fix its loop bounds.
macro_rules! simd_dispatch {
    ($a:expr, $w:expr, $op:ident { $($field:ident: $val:expr),* }) => {
        match ($a, $w) {
            (1, 1) => fused::run(fused::$op::<1, 1> { $($field: $val),* }),
            (1, 3) => fused::run(fused::$op::<1, 3> { $($field: $val),* }),
            (1, _) => fused::run(fused::$op::<1, 5> { $($field: $val),* }),
            (2, 1) => fused::run(fused::$op::<2, 1> { $($field: $val),* }),
            (2, 3) => fused::run(fused::$op::<2, 3> { $($field: $val),* }),
            (2, _) => fused::run(fused::$op::<2, 5> { $($field: $val),* }),
            (3, 1) => fused::run(fused::$op::<3, 1> { $($field: $val),* }),
            (3, 3) => fused::run(fused::$op::<3, 3> { $($field: $val),* }),
            (3, _) => fused::run(fused::$op::<3, 5> { $($field: $val),* }),
            (4, 1) => fused::run(fused::$op::<4, 1> { $($field: $val),* }),
            (4, 3) => fused::run(fused::$op::<4, 3> { $($field: $val),* }),
            (4, _) => fused::run(fused::$op::<4, 5> { $($field: $val),* }),
            (5, 1) => fused::run(fused::$op::<5, 1> { $($field: $val),* }),
            (5, 3) => fused::run(fused::$op::<5, 3> { $($field: $val),* }),
            (5, _) => fused::run(fused::$op::<5, 5> { $($field: $val),* }),
            (6, 1) => fused::run(fused::$op::<6, 1> { $($field: $val),* }),
            (6, 3) => fused::run(fused::$op::<6, 3> { $($field: $val),* }),
            (6, _) => fused::run(fused::$op::<6, 5> { $($field: $val),* }),
            (7, 1) => fused::run(fused::$op::<7, 1> { $($field: $val),* }),
            (7, 3) => fused::run(fused::$op::<7, 3> { $($field: $val),* }),
            (7, _) => fused::run(fused::$op::<7, 5> { $($field: $val),* }),
            (_, 1) => fused::run(fused::$op::<8, 1> { $($field: $val),* }),
            (_, 3) => fused::run(fused::$op::<8, 3> { $($field: $val),* }),
            (_, _) => fused::run(fused::$op::<8, 5> { $($field: $val),* }),
        }
    };
}

/// Monomorphises a wide-cell kernel over the window W, which fixes its loop bounds.
macro_rules! wide_dispatch {
    ($w:expr, $op:ident { $($field:ident: $val:expr),* }) => {
        match $w {
            1 => fused::run(fused::$op::<1> { $($field: $val),* }),
            3 => fused::run(fused::$op::<3> { $($field: $val),* }),
            _ => fused::run(fused::$op::<5> { $($field: $val),* }),
        }
    };
}

/// Leading dims, B, U from z (..., B, U); N, A from head (..., N, A).
fn boxes_shape(head: &Buf, z: &Buf) -> Option<(usize, usize, usize, usize, usize)> {
    let (h, zd) = (&head.dims, &z.dims);
    if h.len() < 2 || h.len() != zd.len() || h[..h.len() - 2] != zd[..zd.len() - 2] {
        return None;
    }
    let runs: i64 = h[..h.len() - 2].iter().product();
    Some((runs as usize, zd[zd.len() - 2] as usize, zd[zd.len() - 1] as usize, h[h.len() - 2] as usize, h[h.len() - 1] as usize))
}

/// q = sparse head read through the fuzzy boxes of z. Args: head, z, config. Returns q (..., B, A).
///
/// # Safety
/// XLA calls it with a valid call frame whose buffers match their declared shapes.
unsafe extern "C" fn boxes_read(frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
    if metadata(frame) {
        return null_mut();
    }
    if (*frame).args.size != 3 || (*frame).rets.size != 1 {
        return error(frame, b"boxes_read takes head, z, config and returns q\0");
    }
    let (head, z, config, q) = (arg(frame, 0), arg(frame, 1), arg(frame, 2), ret(frame, 0));
    if [&head, &z, &config].iter().any(|buf| buf.dtype != XLA_FFI_DataType_F32) {
        return error(frame, b"boxes_read: head, z and config must be float32\0");
    }
    let Some((runs, b, u, n, a)) = boxes_shape(&head, &z) else {
        return error(frame, b"boxes_read: head and z disagree on leading dims\0");
    };
    let Some(bx) = Boxes::from(config.data as *const f32) else {
        return error(frame, b"boxes_read: only pairs, with windows of at most 5 bins\0");
    };
    if u % 2 != 0 || n != u / 2 * bx.tilings * bx.cells() {
        return error(frame, b"boxes_read: head rows must be units/2 * tilings * (bins+1)^2\0");
    }
    let (head, z, q) = (head.data as *const f32, z.data as *const f32, q.data as *mut f32);
    for run in 0..runs {
        let table = slice::from_raw_parts(head.add(run * n * a), n * a);
        let zs = slice::from_raw_parts(z.add(run * b * u), b * u);
        let out = slice::from_raw_parts_mut(q.add(run * b * a), b * a);
        if a > 8 {
            wide_dispatch!(bx.window, ReadWide { bx: &bx, table: table, z: zs, q: out, a: a, b: b, u: u });
        } else {
            simd_dispatch!(a, bx.window, Read { bx: &bx, table: table, z: zs, q: out, b: b, u: u });
        }
    }
    null_mut()
}

/// The read's VJP. Args: head, z, config, g = dL/dq. Returns dhead, dz.
///
/// # Safety
/// XLA calls it with a valid call frame whose buffers match their declared shapes.
unsafe extern "C" fn boxes_read_grad(frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
    if metadata(frame) {
        return null_mut();
    }
    if (*frame).args.size != 4 || (*frame).rets.size != 2 {
        return error(frame, b"boxes_read_grad takes head, z, config, g and returns dhead, dz\0");
    }
    let (head, z, config, g) = (arg(frame, 0), arg(frame, 1), arg(frame, 2), arg(frame, 3));
    let (dhead, dz) = (ret(frame, 0), ret(frame, 1));
    if [&head, &z, &config, &g].iter().any(|buf| buf.dtype != XLA_FFI_DataType_F32) {
        return error(frame, b"boxes_read_grad: head, z, config and g must be float32\0");
    }
    let Some((runs, b, u, n, a)) = boxes_shape(&head, &z) else {
        return error(frame, b"boxes_read_grad: head and z disagree on leading dims\0");
    };
    let Some(bx) = Boxes::from(config.data as *const f32) else {
        return error(frame, b"boxes_read_grad: only pairs, with windows of at most 5 bins\0");
    };
    if u % 2 != 0 || n != u / 2 * bx.tilings * bx.cells() {
        return error(frame, b"boxes_read_grad: bad head shape\0");
    }
    let (head, z, g) = (head.data as *const f32, z.data as *const f32, g.data as *const f32);
    let (dhead, dz) = (dhead.data as *mut f32, dz.data as *mut f32);
    std::ptr::write_bytes(dhead, 0, runs * n * a);
    for run in 0..runs {
        let table = slice::from_raw_parts(head.add(run * n * a), n * a);
        let dtable = slice::from_raw_parts_mut(dhead.add(run * n * a), n * a);
        let zs = slice::from_raw_parts(z.add(run * b * u), b * u);
        let gs = slice::from_raw_parts(g.add(run * b * a), b * a);
        let dzs = slice::from_raw_parts_mut(dz.add(run * b * u), b * u);
        if a > 8 {
            wide_dispatch!(bx.window, GradWide { bx: &bx, table: table, dtable: dtable, z: zs, g: gs, dz: dzs, a: a, b: b, u: u });
        } else {
            simd_dispatch!(a, bx.window, Grad { bx: &bx, table: table, dtable: dtable, z: zs, g: gs, dz: dzs, b: b, u: u });
        }
    }
    null_mut()
}

/// The read's units gradient alone. Args: head, z, config, g = dL/dq. Returns dz.
///
/// # Safety
/// XLA calls it with a valid call frame whose buffers match their declared shapes.
unsafe extern "C" fn boxes_units_grad(frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
    if metadata(frame) {
        return null_mut();
    }
    if (*frame).args.size != 4 || (*frame).rets.size != 1 {
        return error(frame, b"boxes_units_grad takes head, z, config, g and returns dz\0");
    }
    let (head, z, config, g) = (arg(frame, 0), arg(frame, 1), arg(frame, 2), arg(frame, 3));
    let dz = ret(frame, 0);
    if [&head, &z, &config, &g].iter().any(|buf| buf.dtype != XLA_FFI_DataType_F32) {
        return error(frame, b"boxes_units_grad: head, z, config and g must be float32\0");
    }
    let Some((runs, b, u, n, a)) = boxes_shape(&head, &z) else {
        return error(frame, b"boxes_units_grad: head and z disagree on leading dims\0");
    };
    let Some(bx) = Boxes::from(config.data as *const f32) else {
        return error(frame, b"boxes_units_grad: only pairs, with windows of at most 5 bins\0");
    };
    if u % 2 != 0 || n != u / 2 * bx.tilings * bx.cells() {
        return error(frame, b"boxes_units_grad: bad head shape\0");
    }
    let (head, z, g, dz) = (head.data as *const f32, z.data as *const f32, g.data as *const f32, dz.data as *mut f32);
    for run in 0..runs {
        let table = slice::from_raw_parts(head.add(run * n * a), n * a);
        let zs = slice::from_raw_parts(z.add(run * b * u), b * u);
        let gs = slice::from_raw_parts(g.add(run * b * a), b * a);
        let dzs = slice::from_raw_parts_mut(dz.add(run * b * u), b * u);
        wide_dispatch!(bx.window, UnitsGrad { bx: &bx, table: table, z: zs, g: gs, dz: dzs, a: a, b: b, u: u });
    }
    null_mut()
}

/// The head with Σ v · g subtracted from the cells the batch activates, in place. Args: head, z, config, g. Returns the head.
///
/// # Safety
/// XLA calls it with a valid call frame whose buffers match their declared shapes.
unsafe extern "C" fn boxes_sgd(frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
    if metadata(frame) {
        return null_mut();
    }
    if (*frame).args.size != 4 || (*frame).rets.size != 1 {
        return error(frame, b"boxes_sgd takes head, z, config, g and returns the head\0");
    }
    let (head, z, config, g) = (arg(frame, 0), arg(frame, 1), arg(frame, 2), arg(frame, 3));
    let out = ret(frame, 0);
    if [&head, &z, &config, &g].iter().any(|buf| buf.dtype != XLA_FFI_DataType_F32) {
        return error(frame, b"boxes_sgd: head, z, config and g must be float32\0");
    }
    let Some((runs, b, u, n, a)) = boxes_shape(&head, &z) else {
        return error(frame, b"boxes_sgd: head and z disagree on leading dims\0");
    };
    let Some(bx) = Boxes::from(config.data as *const f32) else {
        return error(frame, b"boxes_sgd: only pairs, with windows of at most 5 bins\0");
    };
    if u % 2 != 0 || n != u / 2 * bx.tilings * bx.cells() {
        return error(frame, b"boxes_sgd: bad head shape\0");
    }
    let (head, z, g, out) = (head.data as *const f32, z.data as *const f32, g.data as *const f32, out.data as *mut f32);
    if !std::ptr::eq(head, out) {
        std::ptr::copy_nonoverlapping(head, out, runs * n * a);
    }
    for run in 0..runs {
        let table = slice::from_raw_parts_mut(out.add(run * n * a), n * a);
        let zs = slice::from_raw_parts(z.add(run * b * u), b * u);
        let gs = slice::from_raw_parts(g.add(run * b * a), b * a);
        wide_dispatch!(bx.window, Sgd { bx: &bx, table: table, z: zs, g: gs, a: a, b: b, u: u });
    }
    null_mut()
}

type Handler = unsafe extern "C" fn(*mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error;

/// The XLA FFI targets by name, each as the bare function pointer in a capsule, as jax.ffi.pycapsule makes.
#[pyfunction]
fn targets(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let handlers: [(&str, Handler, &'static CStr); 4] = [
        ("sparse_features_boxes_read", boxes_read, c"sparse_features_boxes_read"),
        ("sparse_features_boxes_read_grad", boxes_read_grad, c"sparse_features_boxes_read_grad"),
        ("sparse_features_boxes_units_grad", boxes_units_grad, c"sparse_features_boxes_units_grad"),
        ("sparse_features_boxes_sgd", boxes_sgd, c"sparse_features_boxes_sgd"),
    ];
    let out = PyDict::new(py);
    for (name, handler, tag) in handlers {
        let pointer = NonNull::new(handler as *mut c_void).expect("a function pointer is never null");
        // SAFETY: the pointer is a static function, valid for the life of the process.
        out.set_item(name, unsafe { PyCapsule::new_with_pointer(py, pointer, tag) }?)?;
    }
    Ok(out)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(targets, m)?)
}
