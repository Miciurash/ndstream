use std::sync::{Arc, Mutex};

use ndstream::{BinOp, Error, Len, NdStream, Result};

/// Deterministic pseudo-random values in [-1, 1).
fn noise(n: usize) -> Vec<f64> {
    let mut state: u64 = 0x2545_F491_4F6C_DD1D;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}

/// Rolling z-score of the newest reading in each 5-step window.
fn zscore(x: &NdStream) -> Result<NdStream> {
    let w = x.window(5, 1)?;
    let spread = w.std(1)?.add(1e-9)?;
    w.index(1, 4)?.sub(&w.mean(1)?)?.div(&spread)
}

fn assert_close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < 1e-12, "{x} != {y}");
    }
}

#[test]
fn same_function_on_history_and_live_feed() {
    let data = noise(50 * 3);

    let batch = zscore(&NdStream::from_vec(&[50, 3], data.clone()).unwrap()).unwrap();
    let (shape, expect) = batch.collect().unwrap();
    assert_eq!(shape, vec![46, 3]);

    let frames: Vec<Vec<f64>> = data.chunks(3).map(<[f64]>::to_vec).collect();
    let live = zscore(&NdStream::from_frames(&[3], frames.into_iter()).unwrap()).unwrap();
    assert_eq!(live.length(), Len::Unbounded);
    let (shape, got) = live.take(46).collect().unwrap();
    assert_eq!(shape, vec![46, 3]);
    assert_close(&got, &expect);
}

#[test]
fn shapes_are_known_before_data_flows() {
    let z = zscore(&NdStream::spec(&[3]).unwrap()).unwrap();
    assert_eq!(z.to_string(), "NdStream(∞, 3)");
    assert_eq!(z.cell_shape(), &[3]);
    assert_eq!(z.rank(), 2);
}

#[test]
fn mismatches_are_errors_when_building() {
    let a = NdStream::spec(&[3]).unwrap();
    let b = NdStream::spec(&[4]).unwrap();
    assert!(matches!(a.add(&b), Err(Error::Shape(m)) if m.contains("do not broadcast")));

    let x = NdStream::from_vec(&[3, 2], vec![0.0; 6]).unwrap();
    let y = NdStream::from_vec(&[4, 2], vec![0.0; 8]).unwrap();
    assert!(matches!(x.add(&y), Err(Error::Shape(m)) if m.contains("different lengths")));
    assert!(matches!(x.sum(2), Err(Error::Shape(_))));
    assert!(matches!(x.window(5, 1), Err(Error::Shape(_))));
    assert!(matches!(x.index(1, 2), Err(Error::Shape(_))));
    assert!(matches!(NdStream::from_vec(&[3, 2], vec![0.0; 5]), Err(Error::Shape(_))));
}

#[test]
fn an_endless_axis_cannot_be_collected_or_reduced() {
    let s = NdStream::spec(&[3]).unwrap();
    assert!(matches!(s.collect(), Err(Error::Unbounded(_))));
    assert!(matches!(s.sum(0), Err(Error::Unbounded(_))));
}

#[test]
fn take_never_pulls_more_than_asked() {
    let pulled = Arc::new(Mutex::new(Vec::new()));
    let log = pulled.clone();
    let source = (0..).map(move |i| {
        log.lock().unwrap().push(i);
        vec![i as f64]
    });
    let s = NdStream::from_frames(&[1], source).unwrap();
    let (_, data) = s.mul(2.0).unwrap().take(3).collect().unwrap();
    assert_eq!(data, vec![0.0, 2.0, 4.0]);
    assert_eq!(*pulled.lock().unwrap(), vec![0, 1, 2]);
}

#[test]
fn cells_broadcast_between_streams() {
    let a = NdStream::from_vec(&[2, 2, 1], vec![1., 2., 3., 4.]).unwrap();
    let b = NdStream::from_vec(&[2, 3], vec![10., 20., 30., 40., 50., 60.]).unwrap();
    let (shape, data) = a.mul(&b).unwrap().collect().unwrap();
    assert_eq!(shape, vec![2, 2, 3]);
    assert_eq!(data, vec![10., 20., 30., 20., 40., 60., 120., 150., 180., 160., 200., 240.]);
}

#[test]
fn streams_with_different_chunking_stay_aligned() {
    let values: Vec<f64> = (0..8).map(f64::from).collect();
    let a = NdStream::from_vec(&[8], values.clone()).unwrap();
    let b = NdStream::from_fn(&[], || (0..8).map(|i| vec![f64::from(i)])).unwrap();
    let (_, data) = a.add(&b).unwrap().collect().unwrap();
    assert_eq!(data, values.iter().map(|v| v * 2.0).collect::<Vec<_>>());
}

#[test]
fn one_single_pass_source_can_be_used_twice() {
    let s = NdStream::from_frames(&[], (0..).map(|i| vec![f64::from(i)])).unwrap();
    let expr = s.mul(&s).unwrap().sub(&s).unwrap();
    let (_, data) = expr.take(5).collect().unwrap();
    assert_eq!(data, vec![0., 0., 2., 6., 12.]);
}

#[test]
fn lift_maps_a_vector_function_over_every_outer_axis() {
    let data = noise(6 * 4 * 3);
    let x = NdStream::from_vec(&[6, 4, 3], data.clone()).unwrap();
    let norm = x
        .lift(1, &[], |v, out| out[0] = v.iter().map(|a| a * a).sum::<f64>().sqrt())
        .unwrap();
    let (shape, got) = norm.collect().unwrap();
    assert_eq!(shape, vec![6, 4]);
    let expect: Vec<f64> =
        data.chunks(3).map(|v| v.iter().map(|a| a * a).sum::<f64>().sqrt()).collect();
    assert_close(&got, &expect);

    let outer = NdStream::spec(&[2, 3]).unwrap().lift(1, &[3, 3], |_, _| {}).unwrap();
    assert_eq!(outer.to_string(), "NdStream(∞, 2, 3, 3)");

    let too_deep = NdStream::spec(&[3]).unwrap().lift(2, &[], |_, _| {});
    assert!(matches!(too_deep, Err(Error::Shape(m)) if m.contains("window()")));
}

#[test]
fn reductions_follow_the_chosen_axis() {
    let x = NdStream::from_vec(&[1, 2, 3], vec![1., 2., 3., 4., 5., 6.]).unwrap();
    assert_eq!(x.sum(1).unwrap().collect().unwrap(), (vec![1, 3], vec![5., 7., 9.]));
    assert_eq!(x.sum(2).unwrap().collect().unwrap(), (vec![1, 2], vec![6., 15.]));
    assert_eq!(x.max(2).unwrap().collect().unwrap().1, vec![3., 6.]);
    assert_eq!(x.min(1).unwrap().collect().unwrap().1, vec![1., 2., 3.]);
    assert_eq!(x.index(2, 1).unwrap().collect().unwrap().1, vec![2., 5.]);
}

#[test]
fn window_is_the_same_for_every_chunking_and_step() {
    let values: Vec<f64> = (0..20).map(f64::from).collect();
    for step in [1, 2, 3, 6] {
        let batch = NdStream::from_vec(&[10, 2], values.clone()).unwrap().window(4, step).unwrap();
        let (shape, expect) = batch.collect().unwrap();
        assert_eq!(shape, vec![(10 - 4) / step + 1, 4, 2]);
        assert_eq!(&expect[..8], &values[..8]);

        let v = values.clone();
        let live = NdStream::from_fn(&[2], move || {
            v.chunks(2).map(<[f64]>::to_vec).collect::<Vec<_>>().into_iter()
        })
        .unwrap();
        let windows = live.window(4, step).unwrap().take(shape[0]);
        assert_eq!(windows.collect().unwrap(), (shape, expect));
    }
}

#[test]
fn scan_skip_and_frames() {
    let x = NdStream::from_vec(&[6], (1..=6).map(f64::from).collect()).unwrap();
    let running = x.scan(&[], vec![0.0], |s, f| s[0] += f[0]).unwrap();
    assert_eq!(running.collect().unwrap().1, vec![1., 3., 6., 10., 15., 21.]);
    assert_eq!(x.skip(4).collect().unwrap(), (vec![2], vec![5., 6.]));
    assert_eq!(x.skip(4).take(1).length(), Len::Bounded(1));
    assert_eq!(x.frames().count(), 6);
    assert_eq!(x.map(|v| v * 10.0).frames().last(), Some(vec![60.0]));
}

#[test]
fn elementwise_chains_fuse_into_one_kernel() {
    let x = NdStream::spec(&[3]).unwrap();
    let y = x.mul(2.0).unwrap().add(1.0).unwrap().sqrt().map(|v| v + 1.0);
    assert_eq!(y.fused_ops(), 4);

    // A stream used twice is still read once, and both sides fuse.
    let both = y.sub(&x.abs()).unwrap();
    assert_eq!(both.fused_ops(), 6);

    // A reduction ends the kernel; elementwise work after it starts a new one.
    let after = both.sum(1).unwrap().neg();
    assert_eq!(after.fused_ops(), 1);

    // Broadcasting an input does not stop fusion of what follows.
    let wide = NdStream::spec(&[2, 3]).unwrap().add(&x).unwrap().mul(3.0).unwrap();
    assert_eq!(wide.cell_shape(), &[2, 3]);
    assert_eq!(wide.fused_ops(), 2);
}

#[test]
fn fused_and_broadcast_values_are_correct() {
    let x = NdStream::from_vec(&[2, 3], vec![1., 4., 9., 16., 25., 36.]).unwrap();
    let y = x.sqrt().mul(2.0).unwrap().sub(&x).unwrap().neg().abs();
    assert_eq!(y.collect().unwrap().1, vec![1., 0., 3., 8., 15., 24.]);

    let row = NdStream::from_vec(&[2, 1], vec![10., 100.]).unwrap();
    let z = x.add(&row).unwrap().scalar_op(1000.0, BinOp::Sub);
    assert_eq!(z.collect().unwrap().1, vec![989., 986., 981., 884., 875., 864.]);

    assert_eq!(x.pow(0.5).unwrap().collect().unwrap().1, vec![1., 2., 3., 4., 5., 6.]);
    assert_eq!(x.minimum(9.0).unwrap().collect().unwrap().1, vec![1., 4., 9., 9., 9., 9.]);
    assert_eq!(x.cumsum().collect().unwrap().1, vec![1., 4., 9., 17., 29., 45.]);
    assert_eq!(x.var(1).unwrap().collect().unwrap().0, vec![2]);
}

#[test]
fn nan_propagates_through_min_and_max() {
    let x = NdStream::from_vec(&[1, 3], vec![1.0, f64::NAN, 3.0]).unwrap();
    assert!(x.min(1).unwrap().collect().unwrap().1[0].is_nan());
    assert!(x.max(1).unwrap().collect().unwrap().1[0].is_nan());
    assert!(x.maximum(2.0).unwrap().collect().unwrap().1[1].is_nan());
}

#[test]
fn large_chunks_run_in_parallel_with_the_same_result() {
    // Big enough to cross the parallel threshold in every operation.
    let (frames, width) = (40_000, 8);
    let data = noise(frames * width);
    let x = NdStream::from_vec(&[frames, width], data.clone()).unwrap();

    let (_, got) = x.mul(3.0).unwrap().add(&x).unwrap().abs().collect().unwrap();
    let expect: Vec<f64> = data.iter().map(|v| (v * 3.0 + v).abs()).collect();
    assert_eq!(got, expect);

    let (_, got) = x.sum(1).unwrap().collect().unwrap();
    let expect: Vec<f64> = data.chunks(width).map(|r| r.iter().sum()).collect();
    assert_eq!(got, expect);

    let (_, got) = x.lift(1, &[], |v, out| out[0] = v[0] - v[7]).unwrap().collect().unwrap();
    let expect: Vec<f64> = data.chunks(width).map(|r| r[0] - r[7]).collect();
    assert_eq!(got, expect);

    let (shape, got) = x.window(4, 1).unwrap().index(1, 3).unwrap().collect().unwrap();
    assert_eq!(shape, vec![frames - 3, width]);
    assert_eq!(got, data[3 * width..]);

    let batch = zscore(&NdStream::from_vec(&[frames, 3], data[..frames * 3].to_vec()).unwrap());
    let rows: Vec<Vec<f64>> = data[..frames * 3].chunks(3).map(<[f64]>::to_vec).collect();
    let live = zscore(&NdStream::from_frames(&[3], rows.into_iter()).unwrap()).unwrap();
    assert_close(&live.take(frames - 4).collect().unwrap().1, &batch.unwrap().collect().unwrap().1);
}

#[test]
fn streams_can_cross_threads() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<NdStream>();

    let x = NdStream::from_vec(&[4], vec![1., 2., 3., 4.]).unwrap();
    let doubled = x.mul(2.0).unwrap();
    let worker = std::thread::spawn(move || doubled.collect().unwrap().1);
    assert_eq!(worker.join().unwrap(), vec![2., 4., 6., 8.]);
    assert!(ndstream::threads() >= 1);
}

mod c_interface {
    use std::ffi::{c_void, CStr};

    use ndstream::ffi::*;

    struct Feed {
        chunks: Vec<Vec<f64>>,
        next: usize,
    }

    unsafe extern "C" fn feed(ctx: *mut c_void, data: *mut *const f64, frames: *mut usize) -> i32 {
        let feed = &mut *(ctx as *mut Feed);
        let Some(chunk) = feed.chunks.get(feed.next) else { return 0 };
        feed.next += 1;
        *data = chunk.as_ptr();
        *frames = chunk.len() / 2;
        1
    }

    #[test]
    fn a_pipeline_built_through_the_c_interface_runs() {
        let mut source = Feed { chunks: vec![vec![1., 2., 3., 4.], vec![5., 6.]], next: 0 };
        unsafe {
            let cell = [2usize];
            let ctx = &mut source as *mut Feed as *mut c_void;
            let x = nds_source(cell.as_ptr(), 1, -1, feed, ctx);
            assert_eq!(nds_length(x), -1);
            let scaled = nds_binary_scalar(x, 10.0, 2, 0); // x * 10
            let shifted = nds_binary_scalar(scaled, 1.0, 1, 1); // 1 - x * 10
            assert_eq!(nds_fused_ops(shifted), 2);
            let total = nds_reduce(shifted, 1, 0); // sum over the cell axis
            assert_eq!(nds_cell_rank(total), 0);

            let runner = nds_run(total);
            let (mut data, mut frames) = (std::ptr::null(), 0usize);
            let mut out = Vec::new();
            while nds_next(runner, &mut data, &mut frames) == 1 {
                out.extend_from_slice(std::slice::from_raw_parts(data, frames));
            }
            assert_eq!(out, vec![-28., -68., -108.]);

            // Failures return null and leave a message behind.
            assert!(nds_reduce(total, 3, 0).is_null());
            let message = CStr::from_ptr(nds_last_error()).to_str().unwrap();
            assert!(message.contains("out of range"), "{message}");
            assert!(nds_unary(total, 99).is_null());

            nds_runner_free(runner);
            for handle in [x, scaled, shifted, total] {
                nds_free(handle);
            }
        }
    }
}

#[test]
fn several_outputs_share_one_single_pass_source() {
    let pulled = Arc::new(Mutex::new(0usize));
    let log = pulled.clone();
    let source = (0..6).map(move |i| {
        *log.lock().unwrap() += 1;
        vec![f64::from(i)]
    });
    let x = NdStream::from_frames(&[1], source).unwrap();
    let doubled = x.mul(2.0).unwrap();
    let squared = x.mul(&x).unwrap();

    let mut runs = NdStream::run_many(&[&doubled, &squared]);
    let (mut a, mut b) = (Vec::new(), Vec::new());
    // Read the first output to the end before touching the second.
    for c in runs.remove(0) {
        a.extend_from_slice(&c.data);
    }
    for c in runs.remove(0) {
        b.extend_from_slice(&c.data);
    }
    assert_eq!(a, vec![0., 2., 4., 6., 8., 10.]);
    assert_eq!(b, vec![0., 1., 4., 9., 16., 25.]);
    assert_eq!(*pulled.lock().unwrap(), 6);

    // An output that is dropped stops being buffered for.
    let y = NdStream::from_fn(&[], || (0..1000).map(|i| vec![f64::from(i)])).unwrap();
    let mut runs = NdStream::run_many(&[&y, &y]);
    drop(runs.remove(1));
    assert_eq!(runs.remove(0).count(), 1000);
}
