//! PyO3 bindings: `bytepair._core`. Thin: argument conversion, GIL release, error mapping.

use crate::bpe::{Rank, Ranks};
use crate::encoder::{CoreBpe, Error};
use crate::train::{count_chunks, train as train_impl};
use fancy_regex::Regex as FancyRegex;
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

    fn encode_ordinary_batch(
        &self,
        py: Python<'_>,
        texts: Vec<String>,
    ) -> PyResult<Vec<Vec<Rank>>> {
        py.detach(|| {
            texts
                .iter()
                .map(|t| self.inner.encode_ordinary(t))
                .collect::<Result<_, _>>()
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

/// Returns (vocab: list[bytes] indexed by id, merges: list[tuple[bytes, bytes]], stopped: str).
#[pyfunction]
#[allow(clippy::type_complexity)]
fn train<'py>(
    py: Python<'py>,
    texts: Vec<String>,
    target: usize,
    pattern: &str,
    min_frequency: u64,
) -> PyResult<(
    Vec<Bound<'py, PyBytes>>,
    Vec<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)>,
    String,
)> {
    let re = FancyRegex::new(pattern).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let out = py
        .detach(|| {
            let chunks = count_chunks(texts.iter().map(String::as_str), &re)?;
            Ok::<_, fancy_regex::Error>(train_impl(chunks, target, min_frequency))
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let vocab = out.vocab.iter().map(|b| PyBytes::new(py, b)).collect();
    let merges = out
        .merges
        .iter()
        .map(|(a, b)| (PyBytes::new(py, a), PyBytes::new(py, b)))
        .collect();
    Ok((vocab, merges, out.stopped_because))
}

#[pymodule]
#[pyo3(name = "_core")]
fn core_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCoreBpe>()?;
    m.add_function(wrap_pyfunction!(train, m)?)?;
    Ok(())
}
