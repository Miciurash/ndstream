//! One function, run on stored history and on a live feed.
//!
//!     cargo run --example anomaly

use ndstream::{NdStream, Result};

/// How unusual is the newest reading, compared with the last 5?
fn zscore(x: &NdStream) -> Result<NdStream> {
    let w = x.window(5, 1)?; // (T, sensors) -> (T', 5, sensors)
    let spread = w.std(1)?.add(1e-9)?;
    w.index(1, 4)?.sub(&w.mean(1)?)?.div(&spread)
}

/// Pretend sensor readings: three sensors per frame.
fn reading(t: usize) -> Vec<f64> {
    (0..3).map(|s| ((t * 7 + s * 13) % 17) as f64 / 17.0).collect()
}

fn main() -> Result<()> {
    // 1. Check the pipeline before any data exists.
    println!("pipeline shape: {}", zscore(&NdStream::spec(&[3])?)?);

    // 2. Stored history.
    let history: Vec<f64> = (0..1000).flat_map(reading).collect();
    let (shape, _) = zscore(&NdStream::from_vec(&[1000, 3], history)?)?.collect()?;
    println!("history: {shape:?}");

    // 3. Live feed: same function, frames arrive one by one, forever.
    let live = zscore(&NdStream::from_frames(&[3], (0..).map(reading))?)?;
    for (i, frame) in live.frames().take(3).enumerate() {
        println!("live frame {i}: {frame:.2?}");
    }

    // 4. A shape bug is an error when the expression is built.
    let wrong = NdStream::spec(&[4])?;
    if let Err(err) = zscore(&NdStream::spec(&[3])?)?.mul(&wrong) {
        println!("caught before running: {err}");
    }
    Ok(())
}
