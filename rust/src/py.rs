//! PyO3 bindings: `bytepair._core`. Thin: argument conversion, GIL release, error mapping.

use crate::bpe::{Rank, Ranks};
use crate::encoder::{CoreBpe, Error};
use crate::pretok::PreTokenizer;
use crate::train::{count_chunks, extend as extend_impl, train as train_impl};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::{HashMap, HashSet};

fn to_py(e: Error) -> PyErr {
    match e {
        Error::UnknownToken(_) => PyKeyError::new_err(e.to_string()),
        _ => PyValueError::new_err(e.to_string()),
    }
}

fn value_err(e: impl ToString) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// A dedicated pool when `num_threads` is given, else None (= rayon's global pool).
fn pool(num_threads: Option<usize>) -> PyResult<Option<rayon::ThreadPool>> {
    match num_threads {
        None => Ok(None),
        Some(0) => Err(value_err("num_threads must be >= 1")),
        Some(n) => rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .map(Some)
            .map_err(value_err),
    }
}

#[pyclass(module = "bytepair._core", name = "CoreBPE", frozen)]
struct PyCoreBpe {
    inner: CoreBpe,
}

#[pymethods]
impl PyCoreBpe {
    #[new]
    fn new(
        ranks: HashMap<Vec<u8>, Rank>,
        special_tokens: HashMap<String, Rank>,
        pattern: &str,
    ) -> PyResult<Self> {
        let ranks: Ranks = ranks.into_iter().collect();
        let special: FxHashMap<String, Rank> = special_tokens.into_iter().collect();
        Ok(Self {
            inner: CoreBpe::new(ranks, special, pattern).map_err(to_py)?,
        })
    }

    #[getter]
    fn pretokenizer_kind(&self) -> &'static str {
        self.inner.pretokenizer_kind()
    }

    fn encode_ordinary(&self, py: Python<'_>, text: &str) -> PyResult<Vec<Rank>> {
        py.detach(|| self.inner.encode_ordinary(text))
            .map_err(to_py)
    }

    fn encode_with_special(
        &self,
        py: Python<'_>,
        text: &str,
        allowed: HashSet<String>,
    ) -> PyResult<Vec<Rank>> {
        let allowed: FxHashSet<String> = allowed.into_iter().collect();
        py.detach(|| self.inner.encode_with_special(text, &allowed))
            .map_err(to_py)
    }

    /// Encode many texts in parallel. `allowed`: None = ordinary encoding.
    #[pyo3(signature = (texts, allowed=None, num_threads=None))]
    fn encode_batch(
        &self,
        py: Python<'_>,
        texts: Vec<String>,
        allowed: Option<HashSet<String>>,
        num_threads: Option<usize>,
    ) -> PyResult<Vec<Vec<Rank>>> {
        let pool = pool(num_threads)?;
        let allowed: Option<FxHashSet<String>> = allowed.map(|a| a.into_iter().collect());
        py.detach(|| {
            self.inner
                .encode_batch(&texts, allowed.as_ref(), pool.as_ref())
        })
        .map_err(to_py)
    }

    fn decode_bytes<'py>(
        &self,
        py: Python<'py>,
        tokens: Vec<Rank>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = py
            .detach(|| self.inner.decode_bytes(&tokens))
            .map_err(to_py)?;
        Ok(PyBytes::new(py, &bytes))
    }
}

/// Split `text` into pre-tokenization pieces (`fancy=True` forces the backtracking engine).
#[pyfunction]
#[pyo3(signature = (pattern, text, fancy=false))]
fn pretokenize(pattern: &str, text: &str, fancy: bool) -> PyResult<Vec<String>> {
    let p = if fancy {
        PreTokenizer::fancy(pattern)
    } else {
        PreTokenizer::new(pattern)
    }
    .map_err(value_err)?;
    Ok(p.pieces(text)
        .map_err(value_err)?
        .into_iter()
        .map(String::from)
        .collect())
}

/// Returns (vocab: list[bytes] indexed by id, merges: list[tuple[bytes, bytes]], stopped: str).
#[pyfunction]
#[pyo3(signature = (texts, target, pattern, min_frequency, num_threads=None))]
#[allow(clippy::type_complexity)]
fn train<'py>(
    py: Python<'py>,
    texts: Vec<String>,
    target: usize,
    pattern: &str,
    min_frequency: u64,
    num_threads: Option<usize>,
) -> PyResult<(
    Vec<Bound<'py, PyBytes>>,
    Vec<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)>,
    String,
)> {
    let pretok = PreTokenizer::new(pattern).map_err(value_err)?;
    let pool = pool(num_threads)?;
    let out = py
        .detach(|| {
            let count = || count_chunks(&texts, &pretok);
            let chunks = match &pool {
                Some(p) => p.install(count),
                None => count(),
            }?;
            Ok::<_, String>(train_impl(chunks, target, min_frequency))
        })
        .map_err(value_err)?;
    let vocab = out.vocab.iter().map(|b| PyBytes::new(py, b)).collect();
    let merges = out
        .merges
        .iter()
        .map(|(a, b)| (PyBytes::new(py, a), PyBytes::new(py, b)))
        .collect();
    Ok((vocab, merges, out.stopped_because))
}

/// Continue training from `base_ranks`. Returns (new tokens in id order from `next_id`,
/// merges, stop reason).
#[pyfunction]
#[pyo3(signature = (texts, base_ranks, pattern, next_id, n_new, min_frequency, num_threads=None))]
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn extend<'py>(
    py: Python<'py>,
    texts: Vec<String>,
    base_ranks: HashMap<Vec<u8>, Rank>,
    pattern: &str,
    next_id: usize,
    n_new: usize,
    min_frequency: u64,
    num_threads: Option<usize>,
) -> PyResult<(
    Vec<Bound<'py, PyBytes>>,
    Vec<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)>,
    String,
)> {
    let pretok = PreTokenizer::new(pattern).map_err(value_err)?;
    let base: Ranks = base_ranks.into_iter().collect();
    let pool = pool(num_threads)?;
    let out = py
        .detach(|| {
            let run = || extend_impl(&texts, &base, &pretok, next_id, n_new, min_frequency);
            match &pool {
                Some(p) => p.install(run),
                None => run(),
            }
        })
        .map_err(value_err)?;
    let new = out.new_tokens.iter().map(|b| PyBytes::new(py, b)).collect();
    let merges = out
        .merges
        .iter()
        .map(|(a, b)| (PyBytes::new(py, a), PyBytes::new(py, b)))
        .collect();
    Ok((new, merges, out.stopped_because))
}

#[pymodule]
#[pyo3(name = "_core")]
fn core_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCoreBpe>()?;
    m.add_function(wrap_pyfunction!(train, m)?)?;
    m.add_function(wrap_pyfunction!(pretokenize, m)?)?;
    m.add_function(wrap_pyfunction!(extend, m)?)?;
    Ok(())
}
