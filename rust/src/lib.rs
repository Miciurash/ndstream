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
//! # Engine
//!
//! * **Fused.** Chains of elementwise operations (`add`, `mul`, `sqrt`, `map`,
//!   ...) collapse into one kernel that is evaluated block by block, so a long
//!   expression makes one pass over the data with no full-size temporaries.
//! * **Parallel.** Kernels, reductions and `lift` split large chunks across
//!   threads. Set `NDSTREAM_THREADS` to override the thread count.
//! * **Thread-safe.** `NdStream` is `Send + Sync`.
//!
//! The [`ffi`] module exposes the engine through a C interface, which is how
//! the Python package runs on it.
//!
//! ```
//! use ndstream::NdStream;
//!
//! let x = NdStream::from_vec(&[2, 3], vec![1., 2., 3., 4., 5., 6.]).unwrap();
//! let total = x.mul(2.0).unwrap().sum(1).unwrap();
//! assert_eq!(total.collect().unwrap(), (vec![2], vec![12., 30.]));
//! ```

pub mod ffi;

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::sync::{Arc, Mutex, OnceLock};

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

/// Elementwise operations on one value that the engine can fuse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Abs,
    Sqrt,
    Exp,
    Ln,
}

/// Elementwise operations on two values that the engine can fuse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    /// Smaller of the two; NaN if either is NaN.
    Min,
    /// Larger of the two; NaN if either is NaN.
    Max,
}

/// A running stream: chunks of frames, pulled one at a time.
pub type ChunkIter = Box<dyn Iterator<Item = Arc<Chunk>> + Send>;
type MakeFn = Box<dyn Fn(Vec<ChunkIter>) -> ChunkIter + Send + Sync>;
type Fn1 = Arc<dyn Fn(f64) -> f64 + Send + Sync>;
type Fn2 = Arc<dyn Fn(f64, f64) -> f64 + Send + Sync>;
type LaneFn = Arc<dyn Fn(&[f64]) -> f64 + Send + Sync>;
pub(crate) type ChunkSource = Box<dyn Fn() -> Box<dyn Iterator<Item = Chunk> + Send> + Send + Sync>;

struct Node {
    parents: Vec<NdStream>,
    make: MakeFn,
    /// Present on elementwise nodes, so later elementwise ops can extend the
    /// kernel instead of stacking a new node on top.
    fused: Option<Fused>,
}

/// An N-dimensional array whose first axis is a bounded or unbounded stream.
#[derive(Clone)]
pub struct NdStream {
    len: Len,
    cell: Vec<usize>,
    node: Arc<Node>,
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

// ----------------------------------------------------------------- parallelism

/// Elements evaluated per kernel block; small enough to stay in cache.
const BLOCK: usize = 1024;
/// Chunks with fewer output values than this run on the calling thread.
const PAR_MIN: usize = 1 << 16;

/// Number of worker threads the engine uses for large chunks.
pub fn threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("NDSTREAM_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
    })
}

/// Fill `out` by calling `f(start, part)` on disjoint parts whose boundaries
/// fall on multiples of `unit`. Large outputs are split across threads.
fn par_fill(out: &mut [f64], unit: usize, f: impl Fn(usize, &mut [f64]) + Sync) {
    let t = threads();
    if t <= 1 || out.len() < PAR_MIN || out.len() <= unit {
        f(0, out);
        return;
    }
    let per = out.len().div_ceil(unit).div_ceil(t) * unit;
    std::thread::scope(|scope| {
        for (i, part) in out.chunks_mut(per).enumerate() {
            let f = &f;
            scope.spawn(move || f(i * per, part));
        }
    });
}

// ---------------------------------------------------------------- fused kernel

#[derive(Clone)]
enum Instr {
    /// Read input `i` into this register.
    Load(usize),
    Un(UnOp, usize),
    Bin(BinOp, usize, usize),
    /// register `op` scalar
    BinS(BinOp, usize, f64),
    /// scalar `op` register
    SBin(BinOp, f64, usize),
    Call1(Fn1, usize),
    Call2(Fn2, usize, usize),
}

#[derive(Clone)]
struct Input {
    stream: NdStream,
    /// `None` when the input already has the output cell shape.
    map: Option<Arc<Vec<usize>>>,
}

/// A straight-line program over registers; the last register is the result.
#[derive(Clone)]
struct Fused {
    inputs: Vec<Input>,
    prog: Vec<Instr>,
}

impl Fused {
    fn new() -> Fused {
        Fused { inputs: Vec::new(), prog: Vec::new() }
    }

    /// Bring `s` into the program and return the register holding it. If `s` is
    /// itself a fused node of the same cell shape its program is inlined.
    fn absorb(&mut self, s: &NdStream, out_cell: &[usize]) -> usize {
        if let Some(child) = s.node.fused.as_ref().filter(|_| s.cell == out_cell) {
            let reg_base = self.prog.len();
            let remap: Vec<usize> = child.inputs.iter().map(|i| self.input(i.clone())).collect();
            for ins in &child.prog {
                self.prog.push(match ins {
                    Instr::Load(i) => Instr::Load(remap[*i]),
                    Instr::Un(op, a) => Instr::Un(*op, a + reg_base),
                    Instr::Bin(op, a, b) => Instr::Bin(*op, a + reg_base, b + reg_base),
                    Instr::BinS(op, a, s) => Instr::BinS(*op, a + reg_base, *s),
                    Instr::SBin(op, s, a) => Instr::SBin(*op, *s, a + reg_base),
                    Instr::Call1(f, a) => Instr::Call1(f.clone(), a + reg_base),
                    Instr::Call2(f, a, b) => Instr::Call2(f.clone(), a + reg_base, b + reg_base),
                });
            }
        } else {
            let map = (s.cell != out_cell).then(|| Arc::new(index_map(&s.cell, out_cell)));
            let i = self.input(Input { stream: s.clone(), map });
            self.prog.push(Instr::Load(i));
        }
        self.prog.len() - 1
    }

    fn input(&mut self, input: Input) -> usize {
        let same = |i: &Input| {
            i.stream.id() == input.stream.id() && i.map.is_none() && input.map.is_none()
        };
        if let Some(pos) = self.inputs.iter().position(same) {
            return pos;
        }
        self.inputs.push(input);
        self.inputs.len() - 1
    }
}

struct Slice<'a> {
    data: &'a [f64],
    map: Option<&'a [usize]>,
    cell_size: usize,
}

#[inline]
fn apply1(dst: &mut [f64], a: &[f64], f: impl Fn(f64) -> f64) {
    for (d, &x) in dst.iter_mut().zip(a) {
        *d = f(x);
    }
}

#[inline]
fn apply2(dst: &mut [f64], a: &[f64], b: &[f64], f: impl Fn(f64, f64) -> f64) {
    for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) {
        *d = f(x, y);
    }
}

#[inline]
fn nan_min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.min(b)
    }
}

#[inline]
fn nan_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// Dispatch on the operation once per block, so each inner loop is a plain
/// arithmetic loop the compiler can vectorize.
macro_rules! with_binary {
    ($op:expr, |$f:ident| $body:expr) => {
        match $op {
            BinOp::Add => {
                let $f = |x: f64, y: f64| x + y;
                $body
            }
            BinOp::Sub => {
                let $f = |x: f64, y: f64| x - y;
                $body
            }
            BinOp::Mul => {
                let $f = |x: f64, y: f64| x * y;
                $body
            }
            BinOp::Div => {
                let $f = |x: f64, y: f64| x / y;
                $body
            }
            BinOp::Pow => {
                let $f = |x: f64, y: f64| x.powf(y);
                $body
            }
            BinOp::Min => {
                let $f = nan_min;
                $body
            }
            BinOp::Max => {
                let $f = nan_max;
                $body
            }
        }
    };
}

fn eval(prog: &[Instr], inputs: &[Slice<'_>], out_cell_size: usize, start: usize, dst: &mut [f64]) {
    let mut regs: Vec<Vec<f64>> = vec![vec![0.0; BLOCK.min(dst.len())]; prog.len()];
    for (bi, block) in dst.chunks_mut(BLOCK).enumerate() {
        let s = start + bi * BLOCK;
        let n = block.len();
        for (r, ins) in prog.iter().enumerate() {
            let (done, rest) = regs.split_at_mut(r);
            let cur = &mut rest[0][..n];
            match ins {
                Instr::Load(i) => {
                    let input = &inputs[*i];
                    match input.map {
                        None => cur.copy_from_slice(&input.data[s..s + n]),
                        Some(map) => {
                            for (j, c) in cur.iter_mut().enumerate() {
                                let e = s + j;
                                *c = input.data
                                    [(e / out_cell_size) * input.cell_size + map[e % out_cell_size]];
                            }
                        }
                    }
                }
                Instr::Un(op, a) => {
                    let a = &done[*a][..n];
                    match op {
                        UnOp::Neg => apply1(cur, a, |x| -x),
                        UnOp::Abs => apply1(cur, a, f64::abs),
                        UnOp::Sqrt => apply1(cur, a, f64::sqrt),
                        UnOp::Exp => apply1(cur, a, f64::exp),
                        UnOp::Ln => apply1(cur, a, f64::ln),
                    }
                }
                Instr::Bin(op, a, b) => {
                    let (a, b) = (&done[*a][..n], &done[*b][..n]);
                    with_binary!(op, |f| apply2(cur, a, b, f))
                }
                Instr::BinS(op, a, s) => {
                    let (a, s) = (&done[*a][..n], *s);
                    with_binary!(op, |f| apply1(cur, a, |x| f(x, s)))
                }
                Instr::SBin(op, s, a) => {
                    let (a, s) = (&done[*a][..n], *s);
                    with_binary!(op, |f| apply1(cur, a, |x| f(s, x)))
                }
                Instr::Call1(f, a) => apply1(cur, &done[*a][..n], |x| f(x)),
                Instr::Call2(f, a, b) => apply2(cur, &done[*a][..n], &done[*b][..n], |x, y| f(x, y)),
            }
        }
        block.copy_from_slice(&regs[prog.len() - 1][..n]);
    }
}

// ------------------------------------------------------------------ evaluation

struct TeeShared {
    src: ChunkIter,
    /// One queue per consumer; `None` once that consumer has gone away.
    queues: Vec<Option<VecDeque<Arc<Chunk>>>>,
    done: bool,
}

struct TeeHandle {
    shared: Arc<Mutex<TeeShared>>,
    idx: usize,
}

impl Iterator for TeeHandle {
    type Item = Arc<Chunk>;

    fn next(&mut self) -> Option<Arc<Chunk>> {
        let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        let s = &mut *guard;
        if let Some(c) = s.queues[self.idx].as_mut().and_then(VecDeque::pop_front) {
            return Some(c);
        }
        if s.done {
            return None;
        }
        match s.src.next() {
            Some(c) => {
                for (i, q) in s.queues.iter_mut().enumerate() {
                    if let Some(q) = q.as_mut().filter(|_| i != self.idx) {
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

impl Drop for TeeHandle {
    /// Stop buffering for a consumer that will never read again.
    fn drop(&mut self) {
        let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        guard.queues[self.idx] = None;
    }
}

fn tee(src: ChunkIter, n: usize) -> Vec<ChunkIter> {
    let shared = Arc::new(Mutex::new(TeeShared {
        src,
        queues: (0..n).map(|_| Some(VecDeque::new())).collect(),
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

/// A chunk and the frame at which the unread part of it starts.
type Piece = (Arc<Chunk>, usize);

/// Pulls from several iterators and hands out pieces cut to a common length.
struct Aligned {
    its: Vec<ChunkIter>,
    bufs: Vec<Option<Piece>>,
}

impl Aligned {
    fn new(its: Vec<ChunkIter>) -> Aligned {
        let bufs = its.iter().map(|_| None).collect();
        Aligned { its, bufs }
    }

    /// The next group of pieces and the number of frames in each.
    fn next(&mut self) -> Option<(Vec<Piece>, usize)> {
        for (it, buf) in self.its.iter_mut().zip(&mut self.bufs) {
            if buf.is_none() {
                *buf = Some((it.next()?, 0));
            }
        }
        let k = self.bufs.iter().flatten().map(|(c, o)| c.frames - o).min()?;
        let group: Vec<Piece> = self.bufs.iter().flatten().cloned().collect();
        for buf in &mut self.bufs {
            if let Some((c, o)) = buf.take() {
                if o + k < c.frames {
                    *buf = Some((c, o + k));
                }
            }
        }
        Some((group, k))
    }
}

enum Reducer {
    Sum,
    Mean,
    Var,
    Std,
    Min,
    Max,
    Index(usize),
    Custom(LaneFn),
}

impl Reducer {
    fn apply(&self, lane: &[f64]) -> f64 {
        let n = lane.len() as f64;
        match self {
            Reducer::Sum => lane.iter().sum(),
            Reducer::Mean => lane.iter().sum::<f64>() / n,
            Reducer::Var | Reducer::Std => {
                let mean = lane.iter().sum::<f64>() / n;
                let var = lane.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
                if matches!(self, Reducer::Std) {
                    var.sqrt()
                } else {
                    var
                }
            }
            Reducer::Min => lane.iter().copied().fold(f64::INFINITY, nan_min),
            Reducer::Max => lane.iter().copied().fold(f64::NEG_INFINITY, nan_max),
            Reducer::Index(i) => lane[*i],
            Reducer::Custom(f) => f(lane),
        }
    }
}

impl NdStream {
    fn new(
        len: Len,
        cell: Vec<usize>,
        parents: Vec<NdStream>,
        make: impl Fn(Vec<ChunkIter>) -> ChunkIter + Send + Sync + 'static,
    ) -> NdStream {
        NdStream { len, cell, node: Arc::new(Node { parents, make: Box::new(make), fused: None }) }
    }

    fn id(&self) -> usize {
        Arc::as_ptr(&self.node) as usize
    }

    fn run(&self) -> ChunkIter {
        NdStream::run_many(&[self]).remove(0)
    }

    /// Evaluate several streams together, one iterator each. Anything they
    /// have in common, a single-pass source included, is computed once and
    /// shared, so the outputs see the same data.
    pub fn run_many(streams: &[&NdStream]) -> Vec<ChunkIter> {
        let mut counts = HashMap::new();
        for s in streams {
            count(s, &mut counts);
        }
        let mut pool = HashMap::new();
        streams.iter().map(|s| get(s, &counts, &mut pool)).collect()
    }

    /// A node with one parent whose chunks are transformed independently.
    fn unary(
        &self,
        cell: Vec<usize>,
        f: impl Fn(&Chunk) -> Chunk + Send + Sync + 'static,
    ) -> NdStream {
        let f = Arc::new(f);
        NdStream::new(self.len, cell, vec![self.clone()], move |mut its| {
            let f = f.clone();
            Box::new(its.remove(0).map(move |c| Arc::new(f(&c))))
        })
    }

    /// A stream produced by `source`, which yields whole chunks.
    pub(crate) fn from_chunks(cell: &[usize], len: Len, source: ChunkSource) -> Result<NdStream> {
        check_cell(cell)?;
        let cs = size(cell);
        let shape = cell.to_vec();
        Ok(NdStream::new(len, cell.to_vec(), vec![], move |_| {
            let shape = shape.clone();
            Box::new(source().filter(|c| c.frames > 0).map(move |c| {
                assert_eq!(
                    c.data.len(),
                    c.frames * cs,
                    "source produced {} values for {} frames of cell shape {:?}",
                    c.data.len(),
                    c.frames,
                    shape
                );
                Arc::new(c)
            }))
        }))
    }

    // ---------------------------------------------------------------- sources

    /// A bounded stream over stored data. `shape[0]` is the stream axis.
    pub fn from_vec(shape: &[usize], data: Vec<f64>) -> Result<NdStream> {
        let Some((&frames, cell)) = shape.split_first() else {
            return Err(Error::Shape(
                "from_vec needs at least one axis; axis 0 is the stream axis".into(),
            ));
        };
        check_cell(cell)?;
        if data.len() != frames * size(cell) {
            return Err(Error::Shape(format!(
                "{} values cannot fill shape {:?}",
                data.len(),
                shape
            )));
        }
        let chunk = Arc::new(Chunk { frames, data });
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
        I: Iterator<Item = Vec<f64>> + Send + 'static,
    {
        let slot: Mutex<Option<I>> = Mutex::new(Some(frames));
        NdStream::from_chunks(
            cell,
            Len::Unbounded,
            Box::new(move || {
                let frames = slot
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                    .expect("a from_frames stream can be run only once");
                Box::new(frames.map(|data| Chunk { frames: 1, data }))
            }),
        )
    }

    /// An unbounded stream that asks `source` for a fresh iterator on every run.
    pub fn from_fn<F, I>(cell: &[usize], source: F) -> Result<NdStream>
    where
        F: Fn() -> I + Send + Sync + 'static,
        I: Iterator<Item = Vec<f64>> + Send + 'static,
    {
        NdStream::from_chunks(
            cell,
            Len::Unbounded,
            Box::new(move || Box::new(source().map(|data| Chunk { frames: 1, data }))),
        )
    }

    /// A stream with a shape and no data, for checking a pipeline before it runs.
    pub fn spec(cell: &[usize]) -> Result<NdStream> {
        NdStream::from_chunks(
            cell,
            Len::Unbounded,
            Box::new(|| -> Box<dyn Iterator<Item = Chunk> + Send> {
                panic!("a spec stream carries no data; it exists only for shape checks")
            }),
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

    /// Number of elementwise steps fused into this node's kernel (0 if the
    /// node is not elementwise). Useful for checking that fusion happened.
    pub fn fused_ops(&self) -> usize {
        self.node.fused.as_ref().map_or(0, |f| {
            f.prog.iter().filter(|i| !matches!(i, Instr::Load(_))).count()
        })
    }

    fn shape_str(&self) -> String {
        fmt_shape(self.len, &self.cell)
    }

    // ------------------------------------------------------------ elementwise

    /// Build an elementwise node from a fused program.
    fn kernel(len: Len, cell: Vec<usize>, fused: Fused) -> NdStream {
        let so = size(&cell);
        let parents: Vec<NdStream> = fused.inputs.iter().map(|i| i.stream.clone()).collect();
        let sizes: Vec<usize> = parents.iter().map(|p| size(&p.cell)).collect();
        let run = fused.clone();
        let make = move |its: Vec<ChunkIter>| -> ChunkIter {
            let mut aligned = Aligned::new(its);
            let (run, sizes) = (run.clone(), sizes.clone());
            Box::new(std::iter::from_fn(move || {
                let (group, k) = aligned.next()?;
                let inputs: Vec<Slice<'_>> = group
                    .iter()
                    .zip(&run.inputs)
                    .zip(&sizes)
                    .map(|(((c, o), input), &cs)| Slice {
                        data: &c.data[o * cs..(o + k) * cs],
                        map: input.map.as_ref().map(|m| m.as_slice()),
                        cell_size: cs,
                    })
                    .collect();
                let mut data = vec![0.0; k * so];
                par_fill(&mut data, BLOCK, |start, part| eval(&run.prog, &inputs, so, start, part));
                Some(Arc::new(Chunk { frames: k, data }))
            }))
        };
        NdStream {
            len,
            cell,
            node: Arc::new(Node { parents, make: Box::new(make), fused: Some(fused) }),
        }
    }

    fn unary_instr(&self, instr: impl FnOnce(usize) -> Instr) -> NdStream {
        let mut fused = Fused::new();
        let r = fused.absorb(self, &self.cell);
        fused.prog.push(instr(r));
        NdStream::kernel(self.len, self.cell.clone(), fused)
    }

    fn binary_instr(
        &self,
        other: &NdStream,
        instr: impl FnOnce(usize, usize) -> Instr,
    ) -> Result<NdStream> {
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
        let mut fused = Fused::new();
        let a = fused.absorb(self, &cell);
        let b = fused.absorb(other, &cell);
        fused.prog.push(instr(a, b));
        Ok(NdStream::kernel(len, cell, fused))
    }

    /// Apply `f` to every value.
    pub fn map(&self, f: impl Fn(f64) -> f64 + Send + Sync + 'static) -> NdStream {
        let f: Fn1 = Arc::new(f);
        self.unary_instr(|r| Instr::Call1(f, r))
    }

    /// Combine with another stream or a scalar; cells broadcast like NumPy.
    pub fn zip_with<'a>(
        &self,
        rhs: impl Into<Operand<'a>>,
        f: impl Fn(f64, f64) -> f64 + Send + Sync + 'static,
    ) -> Result<NdStream> {
        match rhs.into() {
            Operand::Scalar(s) => Ok(self.map(move |x| f(x, s))),
            Operand::Stream(o) => {
                let f: Fn2 = Arc::new(f);
                self.binary_instr(o, |a, b| Instr::Call2(f, a, b))
            }
        }
    }

    /// A built-in elementwise operation on one value.
    pub fn unary_op(&self, op: UnOp) -> NdStream {
        self.unary_instr(|r| Instr::Un(op, r))
    }

    /// A built-in elementwise operation: `self op rhs`.
    pub fn binary_op<'a>(&self, op: BinOp, rhs: impl Into<Operand<'a>>) -> Result<NdStream> {
        match rhs.into() {
            Operand::Scalar(s) => Ok(self.unary_instr(|r| Instr::BinS(op, r, s))),
            Operand::Stream(o) => self.binary_instr(o, |a, b| Instr::Bin(op, a, b)),
        }
    }

    /// A built-in elementwise operation with the scalar on the left: `lhs op self`.
    pub fn scalar_op(&self, lhs: f64, op: BinOp) -> NdStream {
        self.unary_instr(|r| Instr::SBin(op, lhs, r))
    }

    pub fn add<'a>(&self, rhs: impl Into<Operand<'a>>) -> Result<NdStream> {
        self.binary_op(BinOp::Add, rhs)
    }

    pub fn sub<'a>(&self, rhs: impl Into<Operand<'a>>) -> Result<NdStream> {
        self.binary_op(BinOp::Sub, rhs)
    }

    pub fn mul<'a>(&self, rhs: impl Into<Operand<'a>>) -> Result<NdStream> {
        self.binary_op(BinOp::Mul, rhs)
    }

    pub fn div<'a>(&self, rhs: impl Into<Operand<'a>>) -> Result<NdStream> {
        self.binary_op(BinOp::Div, rhs)
    }

    pub fn pow<'a>(&self, rhs: impl Into<Operand<'a>>) -> Result<NdStream> {
        self.binary_op(BinOp::Pow, rhs)
    }

    pub fn minimum<'a>(&self, rhs: impl Into<Operand<'a>>) -> Result<NdStream> {
        self.binary_op(BinOp::Min, rhs)
    }

    pub fn maximum<'a>(&self, rhs: impl Into<Operand<'a>>) -> Result<NdStream> {
        self.binary_op(BinOp::Max, rhs)
    }

    pub fn neg(&self) -> NdStream {
        self.unary_op(UnOp::Neg)
    }

    pub fn abs(&self) -> NdStream {
        self.unary_op(UnOp::Abs)
    }

    pub fn sqrt(&self) -> NdStream {
        self.unary_op(UnOp::Sqrt)
    }

    pub fn exp(&self) -> NdStream {
        self.unary_op(UnOp::Exp)
    }

    pub fn ln(&self) -> NdStream {
        self.unary_op(UnOp::Ln)
    }

    // ------------------------------------------------------------------- lift

    /// Lift a function written for rank-`rank` cells over every outer axis.
    ///
    /// `f` reads one cell (the trailing `rank` axes, row-major) and writes one
    /// output cell of shape `out_shape`. All outer axes, including the stream
    /// axis, are mapped over; large chunks are split across threads.
    pub fn lift(
        &self,
        rank: usize,
        out_shape: &[usize],
        f: impl Fn(&[f64], &mut [f64]) + Send + Sync + 'static,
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
            let mut data = vec![0.0; c.frames * per_frame * n_out];
            par_fill(&mut data, n_out, |start, part| {
                let first = start / n_out;
                for (j, out) in part.chunks_mut(n_out).enumerate() {
                    f(&c.data[(first + j) * n_in..(first + j + 1) * n_in], out);
                }
            });
            Chunk { frames: c.frames, data }
        }))
    }

    // ------------------------------------------------------------- reductions

    fn reduce_with(&self, axis: usize, reducer: Reducer) -> Result<NdStream> {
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
        let per_frame = outer * inner;
        let mut cell = self.cell.clone();
        cell.remove(j);
        Ok(self.unary(cell, move |c| {
            let mut data = vec![0.0; c.frames * per_frame];
            par_fill(&mut data, per_frame, |start, part| {
                let mut lane = vec![0.0; n];
                for (e, out) in part.iter_mut().enumerate() {
                    let pos = start + e;
                    let (t, within) = (pos / per_frame, pos % per_frame);
                    let (o, i) = (within / inner, within % inner);
                    let base = t * cs + o * n * inner + i;
                    *out = if inner == 1 {
                        reducer.apply(&c.data[base..base + n])
                    } else {
                        for (q, slot) in lane.iter_mut().enumerate() {
                            *slot = c.data[base + q * inner];
                        }
                        reducer.apply(&lane)
                    };
                }
            });
            Chunk { frames: c.frames, data }
        }))
    }

    /// Reduce one cell axis with `f`, which receives each lane along that axis.
    ///
    /// `axis` counts from the stream axis, so the first cell axis is 1.
    pub fn reduce(
        &self,
        axis: usize,
        f: impl Fn(&[f64]) -> f64 + Send + Sync + 'static,
    ) -> Result<NdStream> {
        self.reduce_with(axis, Reducer::Custom(Arc::new(f)))
    }

    pub fn sum(&self, axis: usize) -> Result<NdStream> {
        self.reduce_with(axis, Reducer::Sum)
    }

    pub fn mean(&self, axis: usize) -> Result<NdStream> {
        self.reduce_with(axis, Reducer::Mean)
    }

    /// Population variance along a cell axis.
    pub fn var(&self, axis: usize) -> Result<NdStream> {
        self.reduce_with(axis, Reducer::Var)
    }

    /// Population standard deviation along a cell axis.
    pub fn std(&self, axis: usize) -> Result<NdStream> {
        self.reduce_with(axis, Reducer::Std)
    }

    /// Smallest value along a cell axis; NaN if the lane holds a NaN.
    pub fn min(&self, axis: usize) -> Result<NdStream> {
        self.reduce_with(axis, Reducer::Min)
    }

    /// Largest value along a cell axis; NaN if the lane holds a NaN.
    pub fn max(&self, axis: usize) -> Result<NdStream> {
        self.reduce_with(axis, Reducer::Max)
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
        self.reduce_with(axis, Reducer::Index(i))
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
                // With nothing carried over, read windows straight from the chunk.
                let incoming = &c.data[start * cs..];
                let joined;
                let src: &[f64] = if buf.is_empty() {
                    incoming
                } else {
                    buf.extend_from_slice(incoming);
                    joined = std::mem::take(&mut buf);
                    &joined
                };
                let n = src.len() / cs;
                if n < size_ {
                    buf = src.to_vec();
                    continue;
                }
                let m = (n - size_) / step + 1;
                let width = size_ * cs;
                let mut data = vec![0.0; m * width];
                par_fill(&mut data, width, |at, part| {
                    let first = at / width;
                    for (w, out) in part.chunks_mut(width).enumerate() {
                        let from = (first + w) * step * cs;
                        out.copy_from_slice(&src[from..from + width]);
                    }
                });
                let consumed = m * step;
                let rest = if consumed > n {
                    skip = consumed - n;
                    Vec::new()
                } else {
                    src[consumed * cs..].to_vec()
                };
                buf = rest;
                return Some(Arc::new(Chunk { frames: m, data }));
            }))
        }))
    }

    /// Running fold: for every frame, `f(state, frame)` updates the state in
    /// place and the state is emitted.
    pub fn scan(
        &self,
        state_shape: &[usize],
        init: Vec<f64>,
        f: impl Fn(&mut [f64], &[f64]) + Send + Sync + 'static,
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
        let f = Arc::new(f);
        Ok(NdStream::new(self.len, state_shape.to_vec(), vec![self.clone()], move |mut its| {
            let mut state = init.clone();
            let f = f.clone();
            Box::new(its.remove(0).map(move |c| {
                let mut data = Vec::with_capacity(c.frames * state.len());
                for t in 0..c.frames {
                    f(&mut state, &c.data[t * cs..(t + 1) * cs]);
                    data.extend_from_slice(&state);
                }
                Arc::new(Chunk { frames: c.frames, data })
            }))
        }))
    }

    /// Running sum along the stream axis.
    pub fn cumsum(&self) -> NdStream {
        let cs = size(&self.cell);
        NdStream::new(self.len, self.cell.clone(), vec![self.clone()], move |mut its| {
            let mut total = vec![0.0; cs];
            Box::new(its.remove(0).map(move |c| {
                let mut data = Vec::with_capacity(c.data.len());
                for frame in c.data.chunks(cs) {
                    for (t, x) in total.iter_mut().zip(frame) {
                        *t += x;
                    }
                    data.extend_from_slice(&total);
                }
                Arc::new(Chunk { frames: c.frames, data })
            }))
        })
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
                Some(Arc::new(Chunk { frames, data }))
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
                return Some(Arc::new(Chunk { frames, data }));
            }))
        })
    }

    // --------------------------------------------------------------- data out

    /// Chunks of frames, as they arrive.
    pub fn chunks(&self) -> impl Iterator<Item = Arc<Chunk>> + Send {
        self.run()
    }

    /// Frames, one at a time, each holding one cell in row-major order.
    pub fn frames(&self) -> impl Iterator<Item = Vec<f64>> + Send {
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
            if data.is_empty() {
                data = Arc::try_unwrap(c).map_or_else(|c| c.data.clone(), |c| c.data);
            } else {
                data.extend_from_slice(&c.data);
            }
        }
        let mut shape = vec![frames];
        shape.extend_from_slice(&self.cell);
        Ok((shape, data))
    }
}
