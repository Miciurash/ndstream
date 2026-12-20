//! C interface to the engine.
//!
//! Other languages build a pipeline by passing opaque stream handles through
//! these functions, then pull result chunks from a runner. The Python package
//! uses this through `ctypes`.
//!
//! # Contract
//!
//! * A function that returns a pointer returns null on failure; the reason is
//!   then available from [`nds_last_error`] on the same thread.
//! * Stream handles are freed with [`nds_free`] and runners with
//!   [`nds_runner_free`]. A handle may be freed as soon as nothing more will
//!   be built from it; streams built from it stay valid.
//! * A source callback is only ever called on the thread that calls
//!   [`nds_next`]. It, and its `ctx`, must stay valid until every runner that
//!   can reach the source has been freed.
//! * Pointers passed in must be valid for the stated lengths.
#![allow(clippy::missing_safety_doc)]

use std::cell::RefCell;
use std::ffi::{c_char, c_void, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use crate::{BinOp, Chunk, ChunkIter, Len, NdStream, Result, UnOp};

/// Produces the next chunk of a source.
///
/// Sets `*data` to `*frames` frames of row-major values and returns 1, or
/// returns 0 when the source has ended. The data only needs to stay valid
/// until the callback returns; the engine copies it.
pub type SourceFn =
    unsafe extern "C" fn(ctx: *mut c_void, data: *mut *const f64, frames: *mut usize) -> i32;

/// A running pipeline. Owns the chunk most recently returned by [`nds_next`].
pub struct Runner {
    it: ChunkIter,
    current: Option<Arc<Chunk>>,
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_error(message: impl ToString) {
    let text = message.to_string().replace('\0', " ");
    LAST_ERROR.with(|e| *e.borrow_mut() = CString::new(text).unwrap_or_default());
}

fn boxed(result: Result<NdStream>) -> *mut NdStream {
    match result {
        Ok(stream) => Box::into_raw(Box::new(stream)),
        Err(error) => {
            set_error(error);
            std::ptr::null_mut()
        }
    }
}

fn unary_op(code: u32) -> Option<UnOp> {
    Some(match code {
        0 => UnOp::Neg,
        1 => UnOp::Abs,
        2 => UnOp::Sqrt,
        3 => UnOp::Exp,
        4 => UnOp::Ln,
        _ => return None,
    })
}

fn binary_op(code: u32) -> Option<BinOp> {
    Some(match code {
        0 => BinOp::Add,
        1 => BinOp::Sub,
        2 => BinOp::Mul,
        3 => BinOp::Div,
        4 => BinOp::Pow,
        5 => BinOp::Min,
        6 => BinOp::Max,
        _ => return None,
    })
}

fn unknown<T>(what: &str, code: u32) -> *mut T {
    set_error(format!("unknown {what} code {code}"));
    std::ptr::null_mut()
}

struct Callback {
    next: SourceFn,
    ctx: *mut c_void,
}

// The callback is only invoked on the thread that pulls from the runner; the
// engine's worker threads never touch it.
unsafe impl Send for Callback {}
unsafe impl Sync for Callback {}

/// The message for the most recent failure on this thread.
#[no_mangle]
pub extern "C" fn nds_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

/// Number of worker threads the engine uses for large chunks.
#[no_mangle]
pub extern "C" fn nds_threads() -> usize {
    crate::threads()
}

/// A stream fed by `next`. `length` is the number of frames, or negative for
/// an unbounded stream. The source can be run once.
#[no_mangle]
pub unsafe extern "C" fn nds_source(
    cell: *const usize,
    rank: usize,
    length: i64,
    next: SourceFn,
    ctx: *mut c_void,
) -> *mut NdStream {
    let cell: Vec<usize> =
        if rank == 0 { Vec::new() } else { std::slice::from_raw_parts(cell, rank).to_vec() };
    let cell_size: usize = cell.iter().product();
    let len = if length < 0 { Len::Unbounded } else { Len::Bounded(length as usize) };
    let callback = Arc::new(Callback { next, ctx });
    boxed(NdStream::from_chunks(
        &cell,
        len,
        Box::new(move || {
            let callback = callback.clone();
            Box::new(std::iter::from_fn(move || {
                let mut data: *const f64 = std::ptr::null();
                let mut frames = 0usize;
                let status = unsafe { (callback.next)(callback.ctx, &mut data, &mut frames) };
                if status != 1 || data.is_null() {
                    return None;
                }
                let values = unsafe { std::slice::from_raw_parts(data, frames * cell_size) };
                Some(Chunk { frames, data: values.to_vec() })
            }))
        }),
    ))
}

#[no_mangle]
pub unsafe extern "C" fn nds_free(stream: *mut NdStream) {
    if !stream.is_null() {
        drop(Box::from_raw(stream));
    }
}

/// Number of cell axes.
#[no_mangle]
pub unsafe extern "C" fn nds_cell_rank(stream: *const NdStream) -> usize {
    (*stream).cell_shape().len()
}

/// Writes the cell shape into `out`, which must hold `nds_cell_rank` values.
#[no_mangle]
pub unsafe extern "C" fn nds_cell_shape(stream: *const NdStream, out: *mut usize) {
    let cell = (*stream).cell_shape();
    std::ptr::copy_nonoverlapping(cell.as_ptr(), out, cell.len());
}

/// Length of the stream axis, or -1 if unbounded.
#[no_mangle]
pub unsafe extern "C" fn nds_length(stream: *const NdStream) -> i64 {
    match (*stream).length() {
        Len::Bounded(n) => n as i64,
        Len::Unbounded => -1,
    }
}

/// Number of elementwise steps fused into this stream's kernel.
#[no_mangle]
pub unsafe extern "C" fn nds_fused_ops(stream: *const NdStream) -> usize {
    (*stream).fused_ops()
}

/// `op`: 0 neg, 1 abs, 2 sqrt, 3 exp, 4 ln.
#[no_mangle]
pub unsafe extern "C" fn nds_unary(stream: *const NdStream, op: u32) -> *mut NdStream {
    match unary_op(op) {
        Some(op) => boxed(Ok((*stream).unary_op(op))),
        None => unknown("unary operation", op),
    }
}

/// `a op b`. `op`: 0 add, 1 sub, 2 mul, 3 div, 4 pow, 5 min, 6 max.
#[no_mangle]
pub unsafe extern "C" fn nds_binary(
    a: *const NdStream,
    b: *const NdStream,
    op: u32,
) -> *mut NdStream {
    match binary_op(op) {
        Some(op) => boxed((*a).binary_op(op, &*b)),
        None => unknown("binary operation", op),
    }
}

/// `stream op scalar`, or `scalar op stream` when `scalar_left` is non-zero.
#[no_mangle]
pub unsafe extern "C" fn nds_binary_scalar(
    stream: *const NdStream,
    scalar: f64,
    op: u32,
    scalar_left: i32,
) -> *mut NdStream {
    match binary_op(op) {
        Some(op) if scalar_left != 0 => boxed(Ok((*stream).scalar_op(scalar, op))),
        Some(op) => boxed((*stream).binary_op(op, scalar)),
        None => unknown("binary operation", op),
    }
}

/// Reduce a cell axis. `op`: 0 sum, 1 mean, 2 std, 3 var, 4 min, 5 max.
#[no_mangle]
pub unsafe extern "C" fn nds_reduce(stream: *const NdStream, axis: usize, op: u32) -> *mut NdStream {
    let s = &*stream;
    boxed(match op {
        0 => s.sum(axis),
        1 => s.mean(axis),
        2 => s.std(axis),
        3 => s.var(axis),
        4 => s.min(axis),
        5 => s.max(axis),
        _ => return unknown("reduction", op),
    })
}

#[no_mangle]
pub unsafe extern "C" fn nds_index(stream: *const NdStream, axis: usize, i: usize) -> *mut NdStream {
    boxed((*stream).index(axis, i))
}

#[no_mangle]
pub unsafe extern "C" fn nds_window(
    stream: *const NdStream,
    size: usize,
    step: usize,
) -> *mut NdStream {
    boxed((*stream).window(size, step))
}

#[no_mangle]
pub unsafe extern "C" fn nds_take(stream: *const NdStream, n: usize) -> *mut NdStream {
    boxed(Ok((*stream).take(n)))
}

#[no_mangle]
pub unsafe extern "C" fn nds_skip(stream: *const NdStream, n: usize) -> *mut NdStream {
    boxed(Ok((*stream).skip(n)))
}

#[no_mangle]
pub unsafe extern "C" fn nds_cumsum(stream: *const NdStream) -> *mut NdStream {
    boxed(Ok((*stream).cumsum()))
}

/// Start evaluating a stream.
#[no_mangle]
pub unsafe extern "C" fn nds_run(stream: *const NdStream) -> *mut Runner {
    let it: ChunkIter = Box::new((*stream).chunks());
    Box::into_raw(Box::new(Runner { it, current: None }))
}

/// Start evaluating `count` streams together and write one runner per stream
/// into `runners`. Whatever the streams share, a single-pass source included,
/// is computed once, so every runner sees the same data. Pull from the runners
/// in step with each other: a runner that falls behind makes the engine hold
/// the chunks it has not read yet.
#[no_mangle]
pub unsafe extern "C" fn nds_run_many(
    streams: *const *const NdStream,
    count: usize,
    runners: *mut *mut Runner,
) {
    let roots: Vec<&NdStream> =
        std::slice::from_raw_parts(streams, count).iter().map(|s| &**s).collect();
    for (i, it) in NdStream::run_many(&roots).into_iter().enumerate() {
        *runners.add(i) = Box::into_raw(Box::new(Runner { it, current: None }));
    }
}

/// Pull the next chunk. Returns 1 and sets `*data` and `*frames`, 0 at the end
/// of the stream, or -1 on failure. `*data` stays valid until the next call on
/// this runner or until the runner is freed.
#[no_mangle]
pub unsafe extern "C" fn nds_next(
    runner: *mut Runner,
    data: *mut *const f64,
    frames: *mut usize,
) -> i32 {
    let runner = &mut *runner;
    match catch_unwind(AssertUnwindSafe(|| runner.it.next())) {
        Ok(Some(chunk)) => {
            *data = chunk.data.as_ptr();
            *frames = chunk.frames;
            runner.current = Some(chunk);
            1
        }
        Ok(None) => {
            runner.current = None;
            0
        }
        Err(payload) => {
            let message = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "the engine panicked".to_string());
            set_error(message);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn nds_runner_free(runner: *mut Runner) {
    if !runner.is_null() {
        drop(Box::from_raw(runner));
    }
}
