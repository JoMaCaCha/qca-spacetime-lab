//! Serialización y validación estricta RFC 8259 de checkpoints JSON de Parallel Tempering (Vía B).
//!
//! Solo compilado en objetivo nativo (`#[cfg(not(target_arch = "wasm32"))]`).

use crate::research_io::{format_json_exp, format_json_f64, read_research_file_result, write_research_file};
use crate::via_b_causal_pt::PtRunResult;
use std::collections::HashSet;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Valida que la etiqueta de checkpoint contenga solo `[A-Za-z0-9_-]`.
pub(crate) fn sanitize_ckpt_tag(tag: &str) -> Option<&str> {
    if tag.is_empty() || tag.len() > 64 {
        return None;
    }
    if tag.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-') {
        Some(tag)
    } else {
        None
    }
}

/// Metadatos de un checkpoint JSON de Parallel Tempering (solo nativo).
#[derive(Clone, Copy)]
pub(crate) struct PtCheckpointMeta<'a> {
    pub(crate) tag: &'a str,
    pub(crate) n_elem: usize,
    pub(crate) matter_mode: i32,
    pub(crate) sweeps: usize,
    pub(crate) rng_seed: u64,
}

static PT_CHECKPOINT_IO_ERRORS: AtomicUsize = AtomicUsize::new(0);

/// Registra un error de E/S o corrupción de checkpoint PT (para propagar al código de salida CLI).
pub(crate) fn record_pt_checkpoint_io_error() {
    PT_CHECKPOINT_IO_ERRORS.fetch_add(1, Ordering::Relaxed);
}

/// Número acumulado de errores de E/S en checkpoints de Parallel Tempering (para código de salida CLI).
pub fn pt_checkpoint_io_error_count() -> usize {
    PT_CHECKPOINT_IO_ERRORS.load(Ordering::Relaxed)
}

/// Reinicia el contador acumulado de errores de E/S de checkpoints PT (útil para llamadas embebidas o tests).
pub fn reset_pt_checkpoint_io_error_count() {
    PT_CHECKPOINT_IO_ERRORS.store(0, Ordering::Relaxed);
}

pub(crate) struct LoadedPtCheckpoint {
    pub(crate) betas: Vec<f64>,
    pub(crate) perms: Vec<Vec<usize>>,
    pub(crate) spins: Vec<Vec<i8>>,
    pub(crate) rng_seed: Option<u64>,
}

pub(crate) enum CkptLoadOutcome {
    Loaded(LoadedPtCheckpoint),
    NotFound,
    Corrupt(String),
}

/// Serializa y valida un *checkpoint* JSON ligero y reanudable de una corrida PT (solo nativo),
/// devolviendo `Result` explícito ante etiquetas, dimensiones o E/S inválidos.
pub(crate) fn save_pt_checkpoint_result(
    meta: PtCheckpointMeta<'_>,
    betas: &[f64],
    perms: &[Vec<usize>],
    spins: &[Vec<i8>],
    res: &PtRunResult,
) -> Result<(), String> {
    let PtCheckpointMeta { tag, n_elem, matter_mode, sweeps, rng_seed } = meta;
    let clean_tag = sanitize_ckpt_tag(tag)
        .ok_or_else(|| format!("etiqueta de checkpoint inválida rechazada: {tag:?}"))?;
    if n_elem == 0
        || n_elem > 128
        || betas.is_empty()
        || betas.len() > 64
        || perms.len() != betas.len()
        || spins.len() != betas.len()
    {
        return Err(format!(
            "dimensiones inconsistentes en checkpoint {clean_tag}: n_elem={n_elem}, betas={}, perms={}, spins={}",
            betas.len(),
            perms.len(),
            spins.len()
        ));
    }
    let betas_ok = betas.iter().all(|b| b.is_finite() && (-10.0..=10.0).contains(b))
        && betas.windows(2).all(|w| w[1] - w[0] > 1e-12);
    let perms_ok = perms.iter().all(|p| {
        if p.len() != n_elem {
            return false;
        }
        let mut seen = [false; 128];
        for &v in p {
            if v >= n_elem || seen[v] {
                return false;
            }
            seen[v] = true;
        }
        true
    });
    let spins_ok = spins
        .iter()
        .all(|sp| sp.len() == n_elem && sp.iter().all(|&s| s == 1 || s == -1));
    if !betas_ok || !perms_ok || !spins_ok {
        return Err(format!("datos de réplicas inválidos o no finitos en checkpoint {clean_tag}"));
    }
    let mut s = String::with_capacity(512 + perms.len().saturating_mul(n_elem.saturating_mul(6) + 24));
    s.push_str("{\n");
    s.push_str(&crate::research_io::build_provenance_json_fields());
    let _ = write!(
        s,
        "  \"n_elem\": {n_elem},\n  \"matter_mode\": {matter_mode},\n  \"sweeps\": {sweeps},\n  \"rng_seed\": {rng_seed},\n"
    );
    let _ = write!(
        s,
        "  \"swap_acc\": {},\n  \"min_pair_swap\": {},\n  \"beta_c_main\": {},\n  \"chi_peak_main\": {},\n  \"binder_min_main\": {},\n",
        format_json_f64(res.swap_acceptance, 6),
        format_json_f64(res.min_pair_swap, 6),
        format_json_f64(res.beta_c_main, 6),
        format_json_f64(res.chi_peak_main, 6),
        format_json_f64(res.binder_min_main, 6)
    );
    s.push_str("  \"betas\": [");
    for (i, &b) in betas.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&format_json_exp(b, 17));
    }
    s.push_str("],\n  \"perms\": [\n");
    for (r, p) in perms.iter().enumerate() {
        s.push_str("    [");
        for (i, v) in p.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(s, "{v}");
        }
        s.push_str(if r + 1 < perms.len() { "],\n" } else { "]\n" });
    }
    s.push_str("  ],\n  \"spins\": [\n");
    for (r, sp) in spins.iter().enumerate() {
        s.push_str("    [");
        for (i, v) in sp.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(s, "{v}");
        }
        s.push_str(if r + 1 < spins.len() { "],\n" } else { "]\n" });
    }
    s.push_str("  ]\n}\n");
    write_research_file(&format!("checkpoints/{clean_tag}.json"), &s)
        .map_err(|e| format!("error guardando checkpoint {clean_tag}: {e}"))
}

/// Serializa un *checkpoint* JSON ligero y reanudable de una corrida PT (solo nativo),
/// devolviendo `false` si falla validación o E/S (y registrando el fallo en el contador CLI).
pub(crate) fn save_pt_checkpoint(
    meta: PtCheckpointMeta<'_>,
    betas: &[f64],
    perms: &[Vec<usize>],
    spins: &[Vec<i8>],
    res: &PtRunResult,
) -> bool {
    if let Err(err) = save_pt_checkpoint_result(meta, betas, perms, spins, res) {
        record_pt_checkpoint_io_error();
        eprintln!("[via_b] {err}");
        false
    } else {
        true
    }
}

const MAX_JSON_DEPTH: usize = 32;
const MAX_JSON_KEYS: usize = 128;
const MAX_JSON_STRING_BYTES: usize = 4096;

struct JsonCursor<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    fn new(src: &'a str) -> Self {
        Self { src, bytes: src.as_bytes(), pos: 0 }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn eat(&mut self, expected: u8) -> Option<()> {
        if self.peek() == Some(expected) {
            self.pos += 1;
            Some(())
        } else {
            None
        }
    }

    fn parse_hex4(&mut self) -> Option<u16> {
        let slice = self.bytes.get(self.pos..self.pos + 4)?;
        let mut val = 0u16;
        for &b in slice {
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return None,
            };
            val = (val << 4) | d;
        }
        self.pos += 4;
        Some(val)
    }

    fn parse_string(&mut self) -> Option<String> {
        self.eat(b'"')?;
        let mut out = String::new();
        let mut chunk_start = self.pos;
        while let Some(b) = self.peek() {
            if out.len().saturating_add(self.pos.saturating_sub(chunk_start)) > MAX_JSON_STRING_BYTES {
                return None;
            }
            match b {
                b'"' => {
                    let seg = &self.src[chunk_start..self.pos];
                    if out.len().saturating_add(seg.len()) > MAX_JSON_STRING_BYTES {
                        return None;
                    }
                    out.push_str(seg);
                    self.pos += 1;
                    return Some(out);
                }
                b'\\' => {
                    let seg = &self.src[chunk_start..self.pos];
                    if out.len().saturating_add(seg.len()) > MAX_JSON_STRING_BYTES {
                        return None;
                    }
                    out.push_str(seg);
                    self.pos += 1;
                    let esc = self.peek()?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                // High surrogate: exige inmediatamente `\uXXXX` low surrogate.
                                self.eat(b'\\')?;
                                self.eat(b'u')?;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return None;
                                }
                                let cp = 0x10000 + (((code as u32) - 0xD800) << 10) + ((low as u32) - 0xDC00);
                                out.push(char::from_u32(cp)?);
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                // Low surrogate desapareado: ilegal en UTF-8 / RFC 8259 interoperable.
                                return None;
                            } else {
                                out.push(char::from_u32(code as u32)?);
                            }
                        }
                        _ => return None,
                    }
                    chunk_start = self.pos;
                }
                0x00..=0x1F => return None,
                _ => {
                    self.pos += 1;
                }
            }
        }
        None
    }

    /// Escanea un número JSON estrictamente conforme a RFC 8259 §6:
    /// `number = [ "-" ] int [ frac ] [ exp ]` sin signo `+` inicial, sin ceros a la izquierda
    /// (`0020`), sin `.5` ni `1.`. Devuelve `(slice, has_frac_or_exp)`.
    fn scan_number(&mut self) -> Option<(&'a str, bool)> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek()? {
            b'0' => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return None;
                }
            }
            b'1'..=b'9' => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return None,
        }
        let mut has_frac_or_exp = false;
        if self.peek() == Some(b'.') {
            has_frac_or_exp = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return None;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            has_frac_or_exp = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return None;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        Some((&self.src[start..self.pos], has_frac_or_exp))
    }

    fn parse_i64(&mut self) -> Option<i64> {
        let (s, has_frac_or_exp) = self.scan_number()?;
        if has_frac_or_exp {
            return None;
        }
        s.parse::<i64>().ok()
    }

    fn parse_u64(&mut self) -> Option<u64> {
        let (s, has_frac_or_exp) = self.scan_number()?;
        if has_frac_or_exp || s.starts_with('-') {
            return None;
        }
        s.parse::<u64>().ok()
    }

    fn parse_f64(&mut self) -> Option<f64> {
        let (s, _) = self.scan_number()?;
        let v = s.parse::<f64>().ok()?;
        if v.is_finite() { Some(v) } else { None }
    }

    fn parse_f64_array(&mut self, max_len: usize) -> Option<Vec<f64>> {
        self.eat(b'[')?;
        self.skip_ws();
        let mut vals = Vec::with_capacity(max_len.min(64));
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Some(vals);
        }
        loop {
            if vals.len() >= max_len {
                return None;
            }
            self.skip_ws();
            vals.push(self.parse_f64()?);
            self.skip_ws();
            match self.peek()? {
                b',' => {
                    self.pos += 1;
                }
                b']' => {
                    self.pos += 1;
                    return Some(vals);
                }
                _ => return None,
            }
        }
    }

    /// Parsea directamente una matriz JSON de filas `exact_rows × exact_cols` en el tipo destino `T`
    /// sin asignar una matriz intermedia `Vec<Vec<i64>>` (B-3).
    fn parse_matrix_rows<T, F>(
        &mut self,
        exact_rows: usize,
        exact_cols: usize,
        mut parse_row_elem: F,
    ) -> Option<Vec<Vec<T>>>
    where
        F: FnMut(&mut Self, usize, usize) -> Option<T>,
    {
        self.eat(b'[')?;
        self.skip_ws();
        let mut rows = Vec::with_capacity(exact_rows);
        if self.peek() == Some(b']') {
            self.pos += 1;
            return if exact_rows == 0 { Some(rows) } else { None };
        }
        loop {
            let row_idx = rows.len();
            if row_idx >= exact_rows {
                return None;
            }
            self.skip_ws();
            self.eat(b'[')?;
            self.skip_ws();
            let mut cur = Vec::with_capacity(exact_cols);
            if self.peek() == Some(b']') {
                self.pos += 1;
                if exact_cols != 0 {
                    return None;
                }
            } else {
                loop {
                    let col_idx = cur.len();
                    if col_idx >= exact_cols {
                        return None;
                    }
                    self.skip_ws();
                    cur.push(parse_row_elem(self, row_idx, col_idx)?);
                    self.skip_ws();
                    match self.peek()? {
                        b',' => {
                            self.pos += 1;
                        }
                        b']' => {
                            self.pos += 1;
                            break;
                        }
                        _ => return None,
                    }
                }
                if cur.len() != exact_cols {
                    return None;
                }
            }
            rows.push(cur);
            self.skip_ws();
            match self.peek()? {
                b',' => {
                    self.pos += 1;
                }
                b']' => {
                    self.pos += 1;
                    return if rows.len() == exact_rows { Some(rows) } else { None };
                }
                _ => return None,
            }
        }
    }

    fn parse_perm_matrix(&mut self, m_rep: usize, n_elem: usize) -> Option<Vec<Vec<usize>>> {
        let mut seen = vec![false; n_elem];
        self.parse_matrix_rows(m_rep, n_elem, |cur, _, col_idx| {
            if col_idx == 0 {
                seen.fill(false);
            }
            let v = cur.parse_i64()?;
            let u = usize::try_from(v).ok()?;
            if u >= n_elem || seen[u] {
                return None;
            }
            seen[u] = true;
            Some(u)
        })
    }

    fn parse_spin_matrix(&mut self, m_rep: usize, n_elem: usize) -> Option<Vec<Vec<i8>>> {
        self.parse_matrix_rows(m_rep, n_elem, |cur, _, _| {
            let v = cur.parse_i64()?;
            if v == -1 || v == 1 {
                Some(v as i8)
            } else {
                None
            }
        })
    }

    fn skip_literal(&mut self, lit: &[u8]) -> Option<()> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Some(())
        } else {
            None
        }
    }

    fn skip_string(&mut self) -> Option<()> {
        self.eat(b'"')?;
        while let Some(b) = self.peek() {
            match b {
                b'"' => {
                    self.pos += 1;
                    return Some(());
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = self.peek()?;
                    self.pos += 1;
                    match esc {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {}
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                self.eat(b'\\')?;
                                self.eat(b'u')?;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return None;
                                }
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return None;
                            }
                        }
                        _ => return None,
                    }
                }
                0x00..=0x1F => return None,
                _ => {
                    self.pos += 1;
                }
            }
        }
        None
    }

    fn skip_value(&mut self, depth: usize) -> Option<()> {
        if depth > MAX_JSON_DEPTH {
            return None;
        }
        self.skip_ws();
        match self.peek()? {
            b'"' => self.skip_string(),
            b'-' | b'0'..=b'9' => {
                let _ = self.scan_number()?;
                Some(())
            }
            b't' => self.skip_literal(b"true"),
            b'f' => self.skip_literal(b"false"),
            b'n' => self.skip_literal(b"null"),
            b'[' => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Some(());
                }
                loop {
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    match self.peek()? {
                        b',' => {
                            self.pos += 1;
                        }
                        b']' => {
                            self.pos += 1;
                            return Some(());
                        }
                        _ => return None,
                    }
                }
            }
            b'{' => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Some(());
                }
                let mut keys = HashSet::new();
                loop {
                    self.skip_ws();
                    let k = self.parse_string()?;
                    if keys.len() >= MAX_JSON_KEYS || !keys.insert(k) {
                        return None;
                    }
                    self.skip_ws();
                    self.eat(b':')?;
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    match self.peek()? {
                        b',' => {
                            self.pos += 1;
                        }
                        b'}' => {
                            self.pos += 1;
                            return Some(());
                        }
                        _ => return None,
                    }
                }
            }
            _ => None,
        }
    }
}

/// Parsea y valida estrictamente el JSON de un checkpoint PT en una sola pasada O(N) conforme a
/// RFC 8259: whitespace JSON estricto, decodificación completa de escapes `\uXXXX` (incluyendo
/// pares subrogados UTF-16), rechazo de bytes de control `< 0x20`, claves duplicadas en O(1) con
/// `HashSet`, cotas tempranas de tamaño/profundidad (sin DoS cuadrático ni OOM) y `usize::try_from`.
pub(crate) fn parse_pt_checkpoint_json(
    txt: &str,
    n_elem: usize,
    matter_mode: i32,
    m_rep: usize,
) -> Option<LoadedPtCheckpoint> {
    if n_elem == 0 || n_elem > 128 || m_rep == 0 || m_rep > 64 {
        return None;
    }
    let expected_n = i64::try_from(n_elem).ok()?;
    let expected_mode = i64::from(matter_mode);

    let mut cur = JsonCursor::new(txt);
    cur.skip_ws();
    cur.eat(b'{')?;
    cur.skip_ws();
    if cur.peek() == Some(b'}') {
        return None;
    }

    let mut root_keys: HashSet<String> = HashSet::with_capacity(16);
    let mut parsed_schema: Option<String> = None;
    let mut parsed_n_elem: Option<i64> = None;
    let mut parsed_matter_mode: Option<i64> = None;
    let mut rng_seed: Option<u64> = None;
    let mut betas: Option<Vec<f64>> = None;
    let mut perms: Option<Vec<Vec<usize>>> = None;
    let mut spins: Option<Vec<Vec<i8>>> = None;

    loop {
        cur.skip_ws();
        let key = cur.parse_string()?;
        if root_keys.len() >= MAX_JSON_KEYS || root_keys.contains(&key) {
            return None;
        }
        cur.skip_ws();
        cur.eat(b':')?;
        cur.skip_ws();
        match key.as_str() {
            "schema_version" => parsed_schema = Some(cur.parse_string()?),
            "n_elem" => parsed_n_elem = Some(cur.parse_i64()?),
            "matter_mode" => parsed_matter_mode = Some(cur.parse_i64()?),
            "rng_seed" => rng_seed = Some(cur.parse_u64()?),
            "betas" => betas = Some(cur.parse_f64_array(m_rep)?),
            "perms" => perms = Some(cur.parse_perm_matrix(m_rep, n_elem)?),
            "spins" => spins = Some(cur.parse_spin_matrix(m_rep, n_elem)?),
            _ => cur.skip_value(1)?,
        }
        root_keys.insert(key);
        cur.skip_ws();
        match cur.peek()? {
            b',' => {
                cur.pos += 1;
            }
            b'}' => {
                cur.pos += 1;
                break;
            }
            _ => return None,
        }
    }
    cur.skip_ws();
    if cur.pos != cur.bytes.len() {
        return None;
    }

    let has_modern_provenance = root_keys.contains("crate_version")
        || root_keys.contains("git_sha")
        || root_keys.contains("rustc_version");
    if has_modern_provenance && parsed_schema.is_none() {
        return None;
    }
    if let Some(sv) = parsed_schema {
        if sv != crate::research_io::RESEARCH_SCHEMA_VERSION || rng_seed.is_none() {
            return None;
        }
    }
    if parsed_n_elem? != expected_n || parsed_matter_mode? != expected_mode {
        return None;
    }

    let betas = betas?;
    if betas.len() != m_rep
        || !betas.iter().all(|b| b.is_finite() && (-10.0..=10.0).contains(b))
        || !betas.windows(2).all(|w| w[1] - w[0] > 1e-12)
    {
        return None;
    }
    let perms = perms?;
    let spins = spins?;
    Some(LoadedPtCheckpoint { betas, perms, spins, rng_seed })
}

/// Intenta cargar estado completo (`betas`, `perms`, `spins`, `rng_seed`) desde un checkpoint existente
/// (solo nativo), distinguiendo ausencia (`NotFound`) de archivo corrupto/inaccesible (`Corrupt`).
pub(crate) fn load_pt_checkpoint_states(
    tag: &str,
    n_elem: usize,
    matter_mode: i32,
    m_rep: usize,
) -> CkptLoadOutcome {
    let Some(clean_tag) = sanitize_ckpt_tag(tag) else {
        return CkptLoadOutcome::Corrupt("etiqueta de checkpoint inválida".to_string());
    };
    let rel = format!("checkpoints/{}.json", clean_tag);
    let txt = match read_research_file_result(&rel) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return CkptLoadOutcome::NotFound,
        Err(e) => return CkptLoadOutcome::Corrupt(format!("error de lectura: {e}")),
    };
    match parse_pt_checkpoint_json(&txt, n_elem, matter_mode, m_rep) {
        Some(ck) => CkptLoadOutcome::Loaded(ck),
        None => CkptLoadOutcome::Corrupt("JSON de checkpoint corrupto o incompatible".to_string()),
    }
}
