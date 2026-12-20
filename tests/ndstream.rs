use std::cell::RefCell;
use std::rc::Rc;

use ndstream::{Error, Len, NdStream, Result};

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
    let pulled = Rc::new(RefCell::new(Vec::new()));
    let log = pulled.clone();
    let source = (0..).map(move |i| {
        log.borrow_mut().push(i);
        vec![i as f64]
    });
    let s = NdStream::from_frames(&[1], source).unwrap();
    let (_, data) = s.mul(2.0).unwrap().take(3).collect().unwrap();
    assert_eq!(data, vec![0.0, 2.0, 4.0]);
    assert_eq!(*pulled.borrow(), vec![0, 1, 2]);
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
