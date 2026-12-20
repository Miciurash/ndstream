//! N-dimensional arrays whose first axis may never end.
//!
//! An [`NdStream`] has a shape like `(T, 4, 3)`. Axis 0 is the *stream axis*:
//! a known length for stored data, or unbounded for a live feed. The remaining
//! axes are the *cell shape* of one frame.
//!
//! Data moves through the graph in [`Chunk`]s of `k` frames. Stored data is one
//! large chunk and a live feed is many small ones, so the same code path serves
//! both. Shapes are checked when an expression is built, before any data is
//! pulled, and every building method returns a [`Result`].
//!
//! ```
//! use ndstream::NdStream;
//!
//! let x = NdStream::from_vec(&[2, 3], vec![1., 2., 3., 4., 5., 6.]).unwrap();
//! let total = x.mul(2.0).unwrap().sum(1).unwrap();
//! assert_eq!(total.collect().unwrap(), (vec![2], vec![12., 30.]));
//! ```

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::rc::Rc;

/// Length of the stream axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Len {
    Bounded(usize),
    Unbounded,
}

/// What can go wrong while building or collecting a stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// Shapes do not agree.
    Shape(String),
    /// The operation needs the whole stream axis, and it never ends.
    Unbounded(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Shape(m) => write!(f, "shape error: {m}"),
            Error::Unbounded(m) => write!(f, "unbounded stream: {m}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// `frames` consecutive frames, stored row-major in `data`.
#[derive(Debug, Clone, PartialEq)]
pub struct Chunk {
    pub frames: usize,
    pub data: Vec<f64>,
}

type ChunkIter = Box<dyn Iterator<Item = Rc<Chunk>>>;
type FrameSource = Box<dyn Fn() -> Box<dyn Iterator<Item = Vec<f64>>>>;

struct Node {
    parents: Vec<NdStream>,
    make: Box<dyn Fn(Vec<ChunkIter>) -> ChunkIter>,
}

/// An N-dimensional array whose first axis is a bounded or unbounded stream.
#[derive(Clone)]
pub struct NdStream {
    len: Len,
    cell: Vec<usize>,
    node: Rc<Node>,
}

/// Right-hand side of an arithmetic method: another stream or a scalar.
pub enum Operand<'a> {
    Stream(&'a NdStream),
    Scalar(f64),
}

impl<'a> From<&'a NdStream> for Operand<'a> {
    fn from(s: &'a NdStream) -> Self {
        Operand::Stream(s)
    }
}

impl From<f64> for Operand<'_> {
    fn from(x: f64) -> Self {
        Operand::Scalar(x)
    }
}

impl fmt::Display for NdStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "NdStream{}", fmt_shape(self.len, &self.cell))
    }
}

impl fmt::Debug for NdStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

fn fmt_shape(len: Len, cell: &[usize]) -> String {
    let mut parts = vec![match len {
        Len::Bounded(n) => n.to_string(),
        Len::Unbounded => "∞".to_string(),
    }];
    parts.extend(cell.iter().map(|d| d.to_string()));
    format!("({})", parts.join(", "))
}

fn size(shape: &[usize]) -> usize {
    shape.iter().product()
}

fn check_cell(cell: &[usize]) -> Result<()> {
    if cell.contains(&0) {
        return Err(Error::Shape(format!("cell shape {cell:?} has a zero-length axis")));
    }
    Ok(())
}

fn broadcast_shapes(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut out = vec![0; rank];
    for i in 0..rank {
        let da = if i < rank - a.len() { 1 } else { a[i - (rank - a.len())] };
        let db = if i < rank - b.len() { 1 } else { b[i - (rank - b.len())] };
        out[i] = match (da, db) {
            (x, y) if x == y => x,
            (1, y) => y,
            (x, 1) => x,
            _ => return None,
        };
    }
    Some(out)
}

/// For every flat index of `out`, the flat index of `src` it reads from.
fn index_map(src: &[usize], out: &[usize]) -> Vec<usize> {
    let n = size(out);
    let off = out.len() - src.len();
    let mut idx = vec![0usize; out.len()];
    let mut map = Vec::with_capacity(n);
    for _ in 0..n {
        let mut flat = 0;
        for (d, &dim) in src.iter().enumerate() {
            flat = flat * dim + if dim == 1 { 0 } else { idx[d + off] };
        }
        map.push(flat);
        for d in (0..out.len()).rev() {
            idx[d] += 1;
            if idx[d] < out[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    map
}

// ------------------------------------------------------------------ evaluation

struct TeeShared {
    src: ChunkIter,
    queues: Vec<VecDeque<Rc<Chunk>>>,
    done: bool,
}

struct TeeHandle {
    shared: Rc<RefCell<TeeShared>>,
    idx: usize,
}

impl Iterator for TeeHandle {
    type Item = Rc<Chunk>;

    fn next(&mut self) -> Option<Rc<Chunk>> {
        let mut s = self.shared.borrow_mut();
        if let Some(c) = s.queues[self.idx].pop_front() {
            return Some(c);
        }
        if s.done {
            return None;
        }
        match s.src.next() {
            Some(c) => {
                for (i, q) in s.queues.iter_mut().enumerate() {
                    if i != self.idx {
                        q.push_back(c.clone());
                    }
                }
                Some(c)
            }
            None => {
                s.done = true;
                None
            }
        }
    }
}

fn tee(src: ChunkIter, n: usize) -> Vec<ChunkIter> {
    let shared = Rc::new(RefCell::new(TeeShared {
        src,
        queues: (0..n).map(|_| VecDeque::new()).collect(),
        done: false,
    }));
    (0..n)
        .map(|idx| Box::new(TeeHandle { shared: shared.clone(), idx }) as ChunkIter)
        .collect()
}

fn count(s: &NdStream, counts: &mut HashMap<usize, usize>) {
    let c = counts.entry(s.id()).or_insert(0);
    *c += 1;
    if *c == 1 {
        for p in &s.node.parents {
            count(p, counts);
        }
    }
}

fn get(
    s: &NdStream,
    counts: &HashMap<usize, usize>,
    pool: &mut HashMap<usize, Vec<ChunkIter>>,
) -> ChunkIter {
    let id = s.id();
    if !pool.contains_key(&id) {
        let parents = s.node.parents.iter().map(|p| get(p, counts, pool)).collect();
        let it = (s.node.make)(parents);
        let n = counts[&id];
        pool.insert(id, if n > 1 { tee(it, n) } else { vec![it] });
    }
    pool.get_mut(&id).and_then(Vec::pop).expect("one iterator per consumer")
}

impl NdStream {
    fn new(
        len: Len,
        cell: Vec<usize>,
        parents: Vec<NdStream>,
        make: impl Fn(Vec<ChunkIter>) -> ChunkIter + 'static,
    ) -> NdStream {
        NdStream { len, cell, node: Rc::new(Node { parents, make: Box::new(make) }) }
    }

    fn id(&self) -> usize {
        Rc::as_ptr(&self.node) as usize
    }

    fn run(&self) -> ChunkIter {
        let mut counts = HashMap::new();
        count(self, &mut counts);
        get(self, &counts, &mut HashMap::new())
    }

    /// A node with one parent whose chunks are transformed independently.
    fn unary(
        &self,
        cell: Vec<usize>,
        f: impl Fn(&Chunk) -> Chunk + 'static,
    ) -> NdStream {
        let f = Rc::new(f);
        NdStream::new(self.len, cell, vec![self.clone()], move |mut its| {
            let f = f.clone();
            Box::new(its.remove(0).map(move |c| Rc::new(f(&c))))
        })
    }

    fn from_source(cell: &[usize], len: Len, source: FrameSource) -> Result<NdStream> {
        check_cell(cell)?;
        let cs = size(cell);
        let shape = cell.to_vec();
        Ok(NdStream::new(len, cell.to_vec(), vec![], move |_| {
            let shape = shape.clone();
            Box::new(source().map(move |frame| {
                assert_eq!(
                    frame.len(),
                    cs,
                    "source produced a frame of {} values for cell shape {:?}",
                    frame.len(),
                    shape
                );
                Rc::new(Chunk { frames: 1, data: frame })
            }))
        }))
    }

    // ---------------------------------------------------------------- sources

    /// A bounded stream over stored data. `shape[0]` is the stream axis.
    pub fn from_vec(shape: &[usize], data: Vec<f64>) -> Result<NdStream> {
        let Some((&frames, cell)) = shape.split_first() else {
            return Err(Error::Shape("from_vec needs at least one axis; axis 0 is the stream axis".into()));
        };
        check_cell(cell)?;
        if data.len() != frames * size(cell) {
            return Err(Error::Shape(format!(
                "{} values cannot fill shape {:?}",
                data.len(),
                shape
            )));
        }
        let chunk = Rc::new(Chunk { frames, data });
        Ok(NdStream::new(Len::Bounded(frames), cell.to_vec(), vec![], move |_| {
            Box::new(Some(chunk.clone()).filter(|c| c.frames > 0).into_iter())
        }))
    }

    /// An unbounded stream fed one frame at a time. It can be run once.
    ///
    /// # Panics
    /// While running, if a frame does not have the declared number of values,
    /// or if the stream is run a second time.
    pub fn from_frames<I>(cell: &[usize], frames: I) -> Result<NdStream>
    where
        I: Iterator<Item = Vec<f64>> + 'static,
    {
        let slot: RefCell<Option<Box<dyn Iterator<Item = Vec<f64>>>>> =
            RefCell::new(Some(Box::new(frames)));
        NdStream::from_source(
            cell,
            Len::Unbounded,
            Box::new(move || {
                slot.borrow_mut().take().expect("a from_frames stream can be run only once")
            }),
        )
    }

    /// An unbounded stream that asks `source` for a fresh iterator on every run.
    pub fn from_fn<F, I>(cell: &[usize], source: F) -> Result<NdStream>
    where
        F: Fn() -> I + 'static,
        I: Iterator<Item = Vec<f64>> + 'static,
    {
        NdStream::from_source(cell, Len::Unbounded, Box::new(move || Box::new(source())))
    }

    /// A stream with a shape and no data, for checking a pipeline before it runs.
    pub fn spec(cell: &[usize]) -> Result<NdStream> {
        NdStream::from_source(
            cell,
            Len::Unbounded,
            Box::new(|| panic!("a spec stream carries no data; it exists only for shape checks")),
        )
    }

    // ------------------------------------------------------------------ shape

    /// Length of the stream axis.
    pub fn length(&self) -> Len {
        self.len
    }

    /// Shape of one frame.
    pub fn cell_shape(&self) -> &[usize] {
        &self.cell
    }

    /// Number of axes, counting the stream axis.
    pub fn rank(&self) -> usize {
        1 + self.cell.len()
    }

    fn shape_str(&self) -> String {
        fmt_shape(self.len, &self.cell)
    }

    // ------------------------------------------------------------ elementwise

    /// Apply `f` to every value.
    pub fn map(&self, f: impl Fn(f64) -> f64 + 'static) -> NdStream {
        self.unary(self.cell.clone(), move |c| Chunk {
            frames: c.frames,
            data: c.data.iter().map(|&x| f(x)).collect(),
        })
    }

    /// Combine with another stream or a scalar; cells broadcast like NumPy.
    pub fn zip_with<'a>(
        &self,
        rhs: impl Into<Operand<'a>>,
        f: impl Fn(f64, f64) -> f64 + 'static,
    ) -> Result<NdStream> {
        let other = match rhs.into() {
            Operand::Scalar(s) => return Ok(self.map(move |x| f(x, s))),
            Operand::Stream(o) => o,
        };
        let len = match (self.len, other.len) {
            (Len::Bounded(a), Len::Bounded(b)) if a != b => {
                return Err(Error::Shape(format!(
                    "stream axes have different lengths: {} and {}",
                    self.shape_str(),
                    other.shape_str()
                )))
            }
            (Len::Bounded(a), _) | (_, Len::Bounded(a)) => Len::Bounded(a),
            _ => Len::Unbounded,
        };
        let cell = broadcast_shapes(&self.cell, &other.cell).ok_or_else(|| {
            Error::Shape(format!(
                "cell shapes {:?} and {:?} do not broadcast",
                self.cell, other.cell
            ))
        })?;
        let (sa, sb, so) = (size(&self.cell), size(&other.cell), size(&cell));
        let ia = Rc::new(index_map(&self.cell, &cell));
        let ib = Rc::new(index_map(&other.cell, &cell));
        let f = Rc::new(f);
        Ok(NdStream::new(len, cell, vec![self.clone(), other.clone()], move |mut its| {
            let mut b = its.pop().expect("two parents");
            let mut a = its.pop().expect("two parents");
            let (ia, ib, f) = (ia.clone(), ib.clone(), f.clone());
            let mut ba: Option<(Rc<Chunk>, usize)> = None;
            let mut bb: Option<(Rc<Chunk>, usize)> = None;
            Box::new(std::iter::from_fn(move || {
                if ba.is_none() {
                    ba = Some((a.next()?, 0));
                }
                if bb.is_none() {
                    bb = Some((b.next()?, 0));
                }
                let (ca, oa) = ba.take()?;
                let (cb, ob) = bb.take()?;
                let k = (ca.frames - oa).min(cb.frames - ob);
                let mut out = Vec::with_capacity(k * so);
                for t in 0..k {
                    let fa = &ca.data[(oa + t) * sa..(oa + t + 1) * sa];
                    let fb = &cb.data[(ob + t) * sb..(ob + t + 1) * sb];
                    out.extend((0..so).map(|j| f(fa[ia[j]], fb[ib[j]])));
                }
                if oa + k < ca.frames {
                    ba = Some((ca, oa + k));
                }
                if ob + k < cb.frames {
                    bb = Some((cb, ob + k));
                }
                Some(Rc::new(Chunk { frames: k, data: out }))
            }))
        }))
    }

    pub fn add<'a>(&self, rhs: impl Into<Operand<'a>>) -> Result<NdStream> {
        self.zip_with(rhs, |a, b| a + b)
    }

    pub fn sub<'a>(&self, rhs: impl Into<Operand<'a>>) -> Result<NdStream> {
        self.zip_with(rhs, |a, b| a - b)
    }

    pub fn mul<'a>(&self, rhs: impl Into<Operand<'a>>) -> Result<NdStream> {
        self.zip_with(rhs, |a, b| a * b)
    }

    pub fn div<'a>(&self, rhs: impl Into<Operand<'a>>) -> Result<NdStream> {
        self.zip_with(rhs, |a, b| a / b)
    }

    // ------------------------------------------------------------------- lift

    /// Lift a function written for rank-`rank` cells over every outer axis.
    ///
    /// `f` reads one cell (the trailing `rank` axes, row-major) and writes one
    /// output cell of shape `out_shape`. All outer axes, including the stream
    /// axis, are mapped over.
    pub fn lift(
        &self,
        rank: usize,
        out_shape: &[usize],
        f: impl Fn(&[f64], &mut [f64]) + 'static,
    ) -> Result<NdStream> {
        if rank > self.cell.len() {
            return Err(Error::Shape(format!(
                "lift needs rank-{rank} cells but frames of {} have rank {}; the stream \
                 axis cannot be part of a cell, use window() to bring time into the cell",
                self.shape_str(),
                self.cell.len()
            )));
        }
        check_cell(out_shape)?;
        let split = self.cell.len() - rank;
        let (n_in, n_out) = (size(&self.cell[split..]), size(out_shape));
        let per_frame = size(&self.cell[..split]);
        let mut cell = self.cell[..split].to_vec();
        cell.extend_from_slice(out_shape);
        Ok(self.unary(cell, move |c| {
            let n = c.frames * per_frame;
            let mut data = vec![0.0; n * n_out];
            for j in 0..n {
                f(&c.data[j * n_in..(j + 1) * n_in], &mut data[j * n_out..(j + 1) * n_out]);
            }
            Chunk { frames: c.frames, data }
        }))
    }

    // ------------------------------------------------------------- reductions

    /// Reduce one cell axis with `f`, which receives each lane along that axis.
    ///
    /// `axis` counts from the stream axis, so the first cell axis is 1.
    pub fn reduce(&self, axis: usize, f: impl Fn(&[f64]) -> f64 + 'static) -> Result<NdStream> {
        if axis == 0 {
            return Err(match self.len {
                Len::Unbounded => Error::Unbounded(format!(
                    "axis 0 of {} never ends; reduce a window instead (window(n) then \
                     axis 1) or use scan()",
                    self.shape_str()
                )),
                Len::Bounded(_) => Error::Shape(
                    "reducing the stream axis gives a constant, not a stream; \
                     collect() it, or use scan() for a running value"
                        .into(),
                ),
            });
        }
        if axis > self.cell.len() {
            return Err(Error::Shape(format!(
                "axis {axis} is out of range for shape {}",
                self.shape_str()
            )));
        }
        let j = axis - 1;
        let (outer, n, inner) = (size(&self.cell[..j]), self.cell[j], size(&self.cell[j + 1..]));
        let cs = outer * n * inner;
        let mut cell = self.cell.clone();
        cell.remove(j);
        Ok(self.unary(cell, move |c| {
            let mut data = Vec::with_capacity(c.frames * outer * inner);
            let mut lane = vec![0.0; n];
            for t in 0..c.frames {
                let frame = &c.data[t * cs..(t + 1) * cs];
                for o in 0..outer {
                    for i in 0..inner {
                        for (q, slot) in lane.iter_mut().enumerate() {
                            *slot = frame[(o * n + q) * inner + i];
                        }
                        data.push(f(&lane));
                    }
                }
            }
            Chunk { frames: c.frames, data }
        }))
    }

    pub fn sum(&self, axis: usize) -> Result<NdStream> {
        self.reduce(axis, |lane| lane.iter().sum())
    }

    pub fn mean(&self, axis: usize) -> Result<NdStream> {
        self.reduce(axis, |lane| lane.iter().sum::<f64>() / lane.len() as f64)
    }

    pub fn min(&self, axis: usize) -> Result<NdStream> {
        self.reduce(axis, |lane| lane.iter().copied().fold(f64::INFINITY, f64::min))
    }

    pub fn max(&self, axis: usize) -> Result<NdStream> {
        self.reduce(axis, |lane| lane.iter().copied().fold(f64::NEG_INFINITY, f64::max))
    }

    /// Population standard deviation along a cell axis.
    pub fn std(&self, axis: usize) -> Result<NdStream> {
        self.reduce(axis, |lane| {
            let n = lane.len() as f64;
            let mean = lane.iter().sum::<f64>() / n;
            (lane.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n).sqrt()
        })
    }

    /// Select position `i` along a cell axis, removing that axis.
    pub fn index(&self, axis: usize, i: usize) -> Result<NdStream> {
        if axis == 0 {
            return Err(Error::Shape(
                "axis 0 is the stream axis; use take() or skip() to cut it".into(),
            ));
        }
        if axis <= self.cell.len() && i >= self.cell[axis - 1] {
            return Err(Error::Shape(format!(
                "index {i} is out of range for axis {axis} of {}",
                self.shape_str()
            )));
        }
        self.reduce(axis, move |lane| lane[i])
    }

    // ------------------------------------------------------------ stream axis

    /// Sliding windows over the stream axis: `(T, cell..)` becomes
    /// `(T', size, cell..)`. This is how time is reduced on an endless stream.
    pub fn window(&self, size_: usize, step: usize) -> Result<NdStream> {
        if size_ == 0 || step == 0 {
            return Err(Error::Shape("window needs size >= 1 and step >= 1".into()));
        }
        let len = match self.len {
            Len::Bounded(n) if n < size_ => {
                return Err(Error::Shape(format!(
                    "window of {size_} is longer than the stream axis of {}",
                    self.shape_str()
                )))
            }
            Len::Bounded(n) => Len::Bounded((n - size_) / step + 1),
            Len::Unbounded => Len::Unbounded,
        };
        let cs = size(&self.cell);
        let mut cell = vec![size_];
        cell.extend_from_slice(&self.cell);
        Ok(NdStream::new(len, cell, vec![self.clone()], move |mut its| {
            let mut it = its.remove(0);
            let mut buf: Vec<f64> = Vec::new();
            let mut skip = 0usize;
            Box::new(std::iter::from_fn(move || loop {
                let c = it.next()?;
                let mut start = 0;
                if skip > 0 {
                    if skip >= c.frames {
                        skip -= c.frames;
                        continue;
                    }
                    start = skip;
                    skip = 0;
                }
                buf.extend_from_slice(&c.data[start * cs..]);
                let n = buf.len() / cs;
                if n < size_ {
                    continue;
                }
                let m = (n - size_) / step + 1;
                let mut data = Vec::with_capacity(m * size_ * cs);
                for w in 0..m {
                    data.extend_from_slice(&buf[w * step * cs..(w * step + size_) * cs]);
                }
                let consumed = m * step;
                if consumed > n {
                    skip = consumed - n;
                    buf.clear();
                } else {
                    buf.drain(..consumed * cs);
                }
                return Some(Rc::new(Chunk { frames: m, data }));
            }))
        }))
    }

    /// Running fold: for every frame, `f(state, frame)` updates the state in
    /// place and the state is emitted.
    pub fn scan(
        &self,
        state_shape: &[usize],
        init: Vec<f64>,
        f: impl Fn(&mut [f64], &[f64]) + 'static,
    ) -> Result<NdStream> {
        check_cell(state_shape)?;
        if init.len() != size(state_shape) {
            return Err(Error::Shape(format!(
                "scan: {} initial values cannot fill state shape {:?}",
                init.len(),
                state_shape
            )));
        }
        let cs = size(&self.cell);
        let f = Rc::new(f);
        Ok(NdStream::new(self.len, state_shape.to_vec(), vec![self.clone()], move |mut its| {
            let mut state = init.clone();
            let f = f.clone();
            Box::new(its.remove(0).map(move |c| {
                let mut data = Vec::with_capacity(c.frames * state.len());
                for t in 0..c.frames {
                    f(&mut state, &c.data[t * cs..(t + 1) * cs]);
                    data.extend_from_slice(&state);
                }
                Rc::new(Chunk { frames: c.frames, data })
            }))
        }))
    }

    /// The first `n` frames. Never pulls more than `n` from upstream.
    pub fn take(&self, n: usize) -> NdStream {
        let len = match self.len {
            Len::Bounded(m) => Len::Bounded(m.min(n)),
            Len::Unbounded => Len::Bounded(n),
        };
        let cs = size(&self.cell);
        NdStream::new(len, self.cell.clone(), vec![self.clone()], move |mut its| {
            let mut it = its.remove(0);
            let mut remaining = n;
            Box::new(std::iter::from_fn(move || {
                if remaining == 0 {
                    return None;
                }
                let c = it.next()?;
                if c.frames <= remaining {
                    remaining -= c.frames;
                    return Some(c);
                }
                let data = c.data[..remaining * cs].to_vec();
                let frames = std::mem::take(&mut remaining);
                Some(Rc::new(Chunk { frames, data }))
            }))
        })
    }

    /// Everything after the first `n` frames.
    pub fn skip(&self, n: usize) -> NdStream {
        let len = match self.len {
            Len::Bounded(m) => Len::Bounded(m.saturating_sub(n)),
            Len::Unbounded => Len::Unbounded,
        };
        let cs = size(&self.cell);
        NdStream::new(len, self.cell.clone(), vec![self.clone()], move |mut its| {
            let mut it = its.remove(0);
            let mut remaining = n;
            Box::new(std::iter::from_fn(move || loop {
                let c = it.next()?;
                if remaining == 0 {
                    return Some(c);
                }
                if remaining >= c.frames {
                    remaining -= c.frames;
                    continue;
                }
                let data = c.data[remaining * cs..].to_vec();
                let frames = c.frames - std::mem::take(&mut remaining);
                return Some(Rc::new(Chunk { frames, data }));
            }))
        })
    }

    // --------------------------------------------------------------- data out

    /// Chunks of frames, as they arrive.
    pub fn chunks(&self) -> impl Iterator<Item = Rc<Chunk>> {
        self.run()
    }

    /// Frames, one at a time, each holding one cell in row-major order.
    pub fn frames(&self) -> impl Iterator<Item = Vec<f64>> {
        let cs = size(&self.cell);
        self.run().flat_map(move |c| {
            (0..c.frames).map(move |t| c.data[t * cs..(t + 1) * cs].to_vec()).collect::<Vec<_>>()
        })
    }

    /// Collect a bounded stream into `(shape, row-major data)`.
    pub fn collect(&self) -> Result<(Vec<usize>, Vec<f64>)> {
        if self.len == Len::Unbounded {
            return Err(Error::Unbounded(format!(
                "cannot collect {}; bound it first with take(n)",
                self.shape_str()
            )));
        }
        let mut frames = 0;
        let mut data = Vec::new();
        for c in self.run() {
            frames += c.frames;
            data.extend_from_slice(&c.data);
        }
        let mut shape = vec![frames];
        shape.extend_from_slice(&self.cell);
        Ok((shape, data))
    }
}
