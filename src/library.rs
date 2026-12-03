//! Biblioteca global de conocimiento: guarda el texto de las páginas web leídas y de los
//! documentos de doc_input para reutilizarlos en todas las sesiones sin volver a descargarlos
//! ni a procesarlos. Todo su contenido se indexa para buscar fragmentos (TF-IDF).
//!
//! Estructura en disco (la carpeta se crea al guardar la primera entrada):
//!   library/index.json   - lista de entradas (origen, tipo, fechas, tamaño...)
//!   library/<id>.txt     - texto de cada entrada

use anyhow::{Context, Result};
use chrono::Local;
use colored::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use walkdir::WalkDir;

use crate::agent::{load_config, AGENTS_FILE};
use crate::ollama::OllamaClient;
use crate::rag::{extract_document_text, DocumentChunk, RAGSystem};

pub const LIBRARY_DIR: &str = "./library";
pub const SEARCH_LIBRARY_TOOL: &str = "search_library";

/// Instrucciones para el modelo cuando la biblioteca tiene contenido; se añade su índice.
pub const LIBRARY_PROMPT: &str = "Tienes una biblioteca local con documentos del usuario y documentación web guardada en sesiones anteriores.
Antes de buscar en internet, consulta la biblioteca con search_library cuando la pregunta pueda estar relacionada con su contenido \
(por ejemplo, el framework o los documentos del proyecto). Para leer una página completa de la biblioteca usa read_webpage con su URL: \
se usará la copia guardada sin conectarse a internet. Solo vuelve a descargarla (refresh=true) si el usuario lo pide explícitamente.
Contenido de la biblioteca:";
pub const DOCS_DIR: &str = "./doc_input";
/// Fragmentos que devuelve una búsqueda en la biblioteca
const SEARCH_RESULTS: usize = 5;
/// Entradas que se muestran al modelo en el índice de la biblioteca
const MAX_OVERVIEW_ENTRIES: usize = 60;
/// Vectores de significado de cada fragmento, calculados con el modelo de embeddings
const VECTORS_FILE: &str = "vectors.json";
pub const DEFAULT_EMBEDDING_MODEL: &str = "nomic-embed-text";
/// Medido con un PDF en francés y preguntas en español (nomic-embed-text): las relacionadas
/// superaban 0.56 y las no relacionadas quedaban por debajo, salvo casos límite.
pub const DEFAULT_MIN_SIMILARITY: f32 = 0.55;
/// qwen3-embedding (con la instrucción de consulta): las preguntas relacionadas dieron 0.44-0.63 y
/// las no relacionadas 0.27 o menos, así que su escala pide un umbral más bajo que nomic.
const QWEN3_MIN_SIMILARITY: f32 = 0.40;
/// Instrucción que Qwen3-Embedding recomienda anteponer a las consultas (no a los documentos).
const QWEN3_QUERY_PREFIX: &str = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ";
const EMBED_BATCH: usize = 16;
/// Candidatos que aporta cada método antes de combinarlos
const CANDIDATES: usize = 40;
/// Constante de Reciprocal Rank Fusion: puntuación = suma de 1 / (RRF_K + posición)
const RRF_K: f32 = 60.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EntryKind {
    Web,
    Document,
    /// Transcripción de un audio (/audio)
    Audio,
}

impl EntryKind {
    pub fn label(self) -> &'static str {
        match self {
            EntryKind::Web => "web",
            EntryKind::Document => "documento",
            EntryKind::Audio => "audio",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entry {
    pub id: String,
    pub kind: EntryKind,
    /// URL de la página o ruta del documento
    pub source: String,
    pub title: String,
    pub added: String,
    pub updated: String,
    pub chars: usize,
    /// Documentos: huella del contenido del archivo, para detectar cambios en /load
    #[serde(default)]
    pub fingerprint: String,
}

#[derive(Default, Serialize, Deserialize)]
struct IndexFile {
    entries: Vec<Entry>,
}

#[derive(Debug, Clone)]
pub struct PendingDocument {
    pub path: PathBuf,
    pub source: String,
    pub title: String,
    pub fingerprint: String,
    pub existed: bool,
}

#[derive(Debug, Default)]
pub struct DocumentScan {
    pub created_dir: bool,
    pub pending: Vec<PendingDocument>,
    pub unchanged: usize,
    pub gone: Vec<String>,
}

#[derive(Debug, Default)]
pub struct SyncReport {
    pub created_dir: bool,
    pub added: Vec<String>,
    pub updated: Vec<String>,
    pub removed: Vec<String>,
    pub unchanged: usize,
    pub errors: Vec<(String, String)>,
    /// Documentos cuyo texto se obtuvo con OCR
    pub ocr: Vec<String>,
}

#[derive(Default, Serialize, Deserialize)]
struct VectorStore {
    model: String,
    /// Clave: huella del texto del fragmento
    vectors: HashMap<String, Vec<f32>>,
}

pub struct Library {
    dir: PathBuf,
    entries: Vec<Entry>,
    index: RAGSystem,
    vectors: VectorStore,
}

/// Qué parte de la biblioteca se busca.
#[derive(Debug, Clone, PartialEq)]
pub enum SearchFilter {
    All,
    /// Solo los documentos de doc_input (modo /RAG_only)
    Documents,
    /// Solo una entrada (p. ej. la página leída con /web)
    Source(String),
}

/// Un resultado de búsqueda híbrida: por palabras, por significado o por ambos.
#[derive(Debug, Clone)]
pub struct Hit {
    pub chunk: DocumentChunk,
    pub score: f32,
    pub by_words: bool,
    pub similarity: Option<f32>,
}

impl Library {
    /// Abre la biblioteca de `dir` (vacía si no existe; la carpeta no se crea aquí).
    pub fn open(dir: impl Into<PathBuf>) -> Result<Self> {
        let dir = dir.into();
        let index_path = dir.join("index.json");
        let entries = if index_path.exists() {
            let json = fs::read_to_string(&index_path)?;
            serde_json::from_str::<IndexFile>(&json)
                .with_context(|| format!("{} está dañado", index_path.display()))?
                .entries
        } else {
            Vec::new()
        };
        let vectors = fs::read_to_string(dir.join(VECTORS_FILE)).ok()
            .and_then(|json| serde_json::from_str::<VectorStore>(&json).ok())
            .unwrap_or_default();
        let mut library = Self { dir, entries, index: RAGSystem::new(), vectors };
        library.rebuild_index();
        Ok(library)
    }

    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn index(&self) -> &RAGSystem {
        &self.index
    }

    pub fn get(&self, source: &str) -> Option<&Entry> {
        self.entries.iter().find(|e| e.source == source)
    }

    pub fn text(&self, entry: &Entry) -> Result<String> {
        fs::read_to_string(self.text_path(&entry.id))
            .with_context(|| format!("No se pudo leer el texto guardado de {}", entry.source))
    }

    fn text_path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{}.txt", id))
    }

    /// Guarda (o reemplaza) el texto de una entrada y actualiza el índice.
    pub fn upsert(&mut self, kind: EntryKind, source: &str, title: &str, text: &str, fingerprint: &str) -> Result<()> {
        fs::create_dir_all(&self.dir)?;
        let id = entry_id(source);
        fs::write(self.text_path(&id), text)?;
        let now = now();
        match self.entries.iter_mut().find(|e| e.source == source) {
            Some(entry) => {
                entry.title = title.to_string();
                entry.updated = now;
                entry.chars = text.chars().count();
                entry.fingerprint = fingerprint.to_string();
            }
            None => self.entries.push(Entry {
                id,
                kind,
                source: source.to_string(),
                title: title.to_string(),
                added: now.clone(),
                updated: now,
                chars: text.chars().count(),
                fingerprint: fingerprint.to_string(),
            }),
        }
        self.save()?;
        self.rebuild_index();
        Ok(())
    }

    pub fn remove(&mut self, source: &str) -> Result<bool> {
        let Some(pos) = self.entries.iter().position(|e| e.source == source) else { return Ok(false) };
        let entry = self.entries.remove(pos);
        let _ = fs::remove_file(self.text_path(&entry.id));
        self.save()?;
        self.rebuild_index();
        Ok(true)
    }

    fn save(&self) -> Result<()> {
        fs::create_dir_all(&self.dir)?;
        let json = serde_json::to_string_pretty(&IndexFile { entries: self.entries.clone() })?;
        // Escribir en un archivo temporal y renombrar: el índice nunca queda a medias
        let tmp = self.dir.join("index.json.tmp");
        fs::write(&tmp, json)?;
        fs::rename(tmp, self.dir.join("index.json"))?;
        Ok(())
    }

    fn rebuild_index(&mut self) {
        let mut index = RAGSystem::new();
        for entry in &self.entries {
            match fs::read_to_string(self.text_path(&entry.id)) {
                Ok(text) => index.add_text(&entry.source, &text),
                Err(_) => println!("{}", format!("⚠️ Falta el texto de {} en la biblioteca", entry.source).bright_yellow()),
            }
        }
        index.reindex();
        self.index = index;
    }

    /// Revisa `docs_dir` (creándola si no existe) y devuelve qué documentos hay que procesar,
    /// cuántos no cambiaron y cuáles se borraron. No extrae texto: eso puede tardar (OCR).
    pub fn scan_documents(&self, docs_dir: &Path, include_images: bool) -> Result<DocumentScan> {
        let mut scan = DocumentScan::default();
        if !docs_dir.exists() {
            fs::create_dir_all(docs_dir)?;
            scan.created_dir = true;
        }
        let mut present = Vec::new();
        for entry in WalkDir::new(docs_dir).into_iter().filter_map(|e| e.ok()).filter(|e| e.file_type().is_file()) {
            let path = entry.path();
            let supported = extract_document_text_supported(path) || (include_images && crate::ocr::is_image(path));
            if !supported {
                continue;
            }
            let source = document_source(path);
            let Ok(print) = fingerprint(path) else { continue };
            present.push(source.clone());
            if self.get(&source).is_some_and(|e| e.fingerprint == print) {
                scan.unchanged += 1;
                continue;
            }
            scan.pending.push(PendingDocument {
                path: path.to_path_buf(),
                title: path.file_name().map_or(source.clone(), |n| n.to_string_lossy().to_string()),
                existed: self.get(&source).is_some(),
                source,
                fingerprint: print,
            });
        }
        scan.gone = self.entries.iter()
            .filter(|e| e.kind == EntryKind::Document && !present.contains(&e.source))
            .map(|e| e.source.clone())
            .collect();
        Ok(scan)
    }

    pub fn apply_document(&mut self, document: &PendingDocument, text: &str) -> Result<()> {
        self.upsert(EntryKind::Document, &document.source, &document.title, text, &document.fingerprint)
    }

    /// Sincroniza los documentos sin OCR (la versión completa, con OCR, es `sync_documents_with_ocr`).
    #[cfg(test)]
    pub fn sync_documents(&mut self, docs_dir: &Path) -> Result<SyncReport> {
        let scan = self.scan_documents(docs_dir, false)?;
        let mut report = SyncReport { created_dir: scan.created_dir, unchanged: scan.unchanged, ..Default::default() };
        for document in &scan.pending {
            println!("{} {}", "📄 Procesando:".bright_cyan(), document.source);
            match extract_document_text(&document.path) {
                Some(Ok(text)) if !text.trim().is_empty() => {
                    self.apply_document(document, &text)?;
                    if document.existed { report.updated.push(document.source.clone()) } else { report.added.push(document.source.clone()) }
                }
                Some(Ok(_)) => report.errors.push((document.source.clone(), "no contiene texto (¿es un PDF escaneado?)".to_string())),
                Some(Err(e)) => report.errors.push((document.source.clone(), e.to_string())),
                None => {}
            }
        }
        for source in scan.gone {
            self.remove(&source)?;
            report.removed.push(source);
        }
        Ok(report)
    }

    /// Índice de la biblioteca para el modelo: qué hay disponible (sin el contenido).
    pub fn overview(&self) -> String {
        let mut lines: Vec<String> = self.entries.iter().take(MAX_OVERVIEW_ENTRIES)
            .map(|e| format!("- [{}] {} (guardado {})", e.kind.label(), e.source, e.updated))
            .collect();
        if self.entries.len() > MAX_OVERVIEW_ENTRIES {
            lines.push(format!("- ... y {} entradas más", self.entries.len() - MAX_OVERVIEW_ENTRIES));
        }
        lines.join("\n")
    }

    fn is_document(&self, source: &str) -> bool {
        self.entries.iter().any(|e| e.kind == EntryKind::Document && e.source == source)
    }

    fn matches(&self, filter: &SearchFilter, source: &str) -> bool {
        match filter {
            SearchFilter::All => true,
            SearchFilter::Documents => self.is_document(source),
            SearchFilter::Source(only) => only == source,
        }
    }

    /// Candidatos por palabras (TF-IDF), en orden de relevancia.
    pub fn keyword_candidates(&self, query: &str, n: usize, filter: &SearchFilter) -> Vec<DocumentChunk> {
        self.index.search_quiet(query, usize::MAX).into_iter()
            .map(|(chunk, _)| chunk)
            .filter(|chunk| self.matches(filter, &chunk.source))
            .take(n)
            .collect()
    }

    /// Candidatos por significado: similitud coseno entre la pregunta y cada fragmento.
    pub fn semantic_candidates(&self, model: &str, query: &[f32], n: usize, filter: &SearchFilter) -> Vec<(DocumentChunk, f32)> {
        if self.vectors.model != model {
            return Vec::new();
        }
        let mut scored: Vec<(DocumentChunk, f32)> = self.index.chunks.iter()
            .filter(|chunk| self.matches(filter, &chunk.source))
            .filter_map(|chunk| self.vectors.vectors.get(&chunk_key(&chunk.text)).map(|v| (chunk.clone(), cosine(query, v))))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(n);
        scored
    }

    /// Fragmentos que aún no tienen vector para `model` (clave y texto, sin repetir).
    pub fn missing_embeddings(&self, model: &str) -> Vec<(String, String)> {
        let same_model = self.vectors.model == model;
        let mut seen = HashSet::new();
        self.index.chunks.iter()
            .map(|chunk| (chunk_key(&chunk.text), chunk.text.clone()))
            .filter(|(key, _)| !(same_model && self.vectors.vectors.contains_key(key)))
            .filter(|(key, _)| seen.insert(key.clone()))
            .collect()
    }

    /// Guarda vectores nuevos y descarta los de fragmentos que ya no existen.
    pub fn store_embeddings(&mut self, model: &str, items: Vec<(String, Vec<f32>)>) -> Result<()> {
        if self.vectors.model != model {
            self.vectors = VectorStore { model: model.to_string(), vectors: HashMap::new() };
        }
        self.vectors.vectors.extend(items);
        let current: HashSet<String> = self.index.chunks.iter().map(|c| chunk_key(&c.text)).collect();
        self.vectors.vectors.retain(|key, _| current.contains(key));
        fs::create_dir_all(&self.dir)?;
        let tmp = self.dir.join(format!("{}.tmp", VECTORS_FILE));
        fs::write(&tmp, serde_json::to_string(&self.vectors)?)?;
        fs::rename(tmp, self.dir.join(VECTORS_FILE))?;
        Ok(())
    }

    pub fn document_count(&self) -> usize {
        self.entries.iter().filter(|e| e.kind == EntryKind::Document).count()
    }

    /// Instrucciones e índice de la biblioteca para el prompt del modelo (vacío si no hay nada).
    pub fn prompt_section(&self) -> Option<String> {
        (!self.is_empty()).then(|| format!("{}\n{}", LIBRARY_PROMPT, self.overview()))
    }
}

fn extract_document_text_supported(path: &Path) -> bool {
    path.extension().is_some_and(|e| matches!(e.to_string_lossy().to_lowercase().as_str(), "pdf" | "md" | "txt" | "text"))
}

/// Sincroniza doc_input con la biblioteca. Los PDF escaneados (sin texto) y las imágenes se leen
/// con OCR si tesseract está instalado. La biblioteca no se bloquea mientras se extrae el texto.
pub async fn sync_documents_with_ocr(docs_dir: &Path) -> Result<SyncReport> {
    let languages = crate::ocr::language_argument(&crate::ocr::installed_languages().await);
    let scan = global().scan_documents(docs_dir, languages.is_some())?;
    let mut report = SyncReport { created_dir: scan.created_dir, unchanged: scan.unchanged, ..Default::default() };
    for document in &scan.pending {
        println!("{} {}", "📄 Procesando:".bright_cyan(), document.source);
        match extract_with_ocr(&document.path, languages.as_deref()).await {
            Ok((text, used_ocr)) => {
                global().apply_document(document, &text)?;
                if used_ocr {
                    report.ocr.push(document.source.clone());
                }
                if document.existed { report.updated.push(document.source.clone()) } else { report.added.push(document.source.clone()) }
            }
            // Si un documento modificado no se puede leer, se conserva la versión anterior
            Err(e) => report.errors.push((document.source.clone(), format!("{:#}", e))),
        }
    }
    for source in scan.gone {
        global().remove(&source)?;
        report.removed.push(source);
    }
    Ok(report)
}

/// Texto de un documento; usa OCR para imágenes y PDF sin capa de texto. Devuelve si usó OCR.
async fn extract_with_ocr(path: &Path, languages: Option<&str>) -> Result<(String, bool)> {
    use crate::ocr;
    let no_ocr = "no contiene texto legible; para PDF escaneados o imágenes instala tesseract (sudo apt install tesseract-ocr)";
    if ocr::is_image(path) {
        let languages = languages.context(no_ocr)?;
        let text = ocr::ocr_image(path, languages).await?;
        anyhow::ensure!(!text.trim().is_empty(), "la imagen no contiene texto reconocible");
        return Ok((text, true));
    }
    let is_pdf = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("pdf"));
    let extracted = extract_document_text(path).context("formato no admitido")?;
    match (extracted, is_pdf, languages) {
        (Ok(text), false, _) => {
            anyhow::ensure!(!text.trim().is_empty(), "el archivo está vacío");
            Ok((text, false))
        }
        (Ok(text), true, _) if !ocr::looks_scanned(&text) => Ok((text, false)),
        // PDF sin texto (o que no se pudo leer como texto): probablemente escaneado
        (result, true, Some(languages)) => {
            println!("{}", "   🔍 Parece un PDF escaneado: reconociendo el texto (OCR), puede tardar unos segundos por página...".bright_yellow());
            let recognized = ocr::ocr_pdf(path, languages).await?;
            let original = result.unwrap_or_default();
            anyhow::ensure!(!recognized.trim().is_empty() || !original.trim().is_empty(), "no se encontró texto ni con OCR");
            Ok(if recognized.chars().count() > original.chars().count() { (recognized, true) } else { (original, false) })
        }
        (Ok(text), true, None) if !text.trim().is_empty() => Ok((text, false)),
        (Ok(_), true, None) => anyhow::bail!("{}", no_ocr),
        (Err(e), _, _) => Err(e),
    }
}

/// Combina los resultados por palabras y por significado con Reciprocal Rank Fusion: cada
/// fragmento suma 1 / (RRF_K + posición) en cada lista donde aparece. No hace falta comparar
/// puntuaciones de naturaleza distinta, solo posiciones. Los candidatos por significado por
/// debajo de `min_similarity` se descartan (evita devolver fragmentos sin relación).
pub fn fuse(keyword: Vec<DocumentChunk>, semantic: Vec<(DocumentChunk, f32)>, min_similarity: f32, k: usize) -> Vec<Hit> {
    let mut hits: Vec<Hit> = Vec::new();
    let mut position: HashMap<(String, String), usize> = HashMap::new();
    let mut add = |chunk: DocumentChunk, rank: usize, similarity: Option<f32>| {
        let key = (chunk.source.clone(), chunk_key(&chunk.text));
        let score = 1.0 / (RRF_K + rank as f32 + 1.0);
        match position.get(&key) {
            Some(&i) => {
                hits[i].score += score;
                if similarity.is_some() {
                    hits[i].similarity = similarity;
                } else {
                    hits[i].by_words = true;
                }
            }
            None => {
                position.insert(key, hits.len());
                hits.push(Hit { chunk, score, by_words: similarity.is_none(), similarity });
            }
        }
    };
    for (rank, chunk) in keyword.into_iter().enumerate() {
        add(chunk, rank, None);
    }
    for (rank, (chunk, similarity)) in semantic.into_iter().filter(|(_, s)| *s >= min_similarity).enumerate() {
        add(chunk, rank, Some(similarity));
    }
    hits.sort_by(|a, b| b.score.total_cmp(&a.score));
    hits.truncate(k);
    hits
}

/// Texto para el modelo con los fragmentos encontrados, y la lista de orígenes.
pub fn format_hits(query: &str, hits: &[Hit]) -> (String, Vec<String>) {
    if hits.is_empty() {
        return (format!("No se encontró nada en la biblioteca para '{}'. Prueba con otros términos o busca en internet.", query), Vec::new());
    }
    let mut text = format!("Fragmentos de la biblioteca para '{}':\n", query);
    let mut sources: Vec<String> = Vec::new();
    for (i, hit) in hits.iter().enumerate() {
        text.push_str(&format!("\n[{}] Origen: {}\n{}\n", i + 1, hit.chunk.source, hit.chunk.text.trim()));
        if !sources.contains(&hit.chunk.source) {
            sources.push(hit.chunk.source.clone());
        }
    }
    (text, sources)
}

pub struct EmbeddingSettings {
    pub model: Option<String>,
    pub min_similarity: f32,
}

/// Configuración de [library] en agents.toml (se lee en cada uso).
pub fn embedding_settings() -> EmbeddingSettings {
    let config = load_config(Path::new(AGENTS_FILE)).ok();
    let library = config.as_ref().map(|c| &c.library);
    let model = match library.and_then(|l| l.embedding_model.clone()) {
        Some(m) if m.trim().is_empty() => None,
        Some(m) => Some(m),
        None => Some(DEFAULT_EMBEDDING_MODEL.to_string()),
    };
    let default_similarity = model.as_deref().map_or(DEFAULT_MIN_SIMILARITY, default_min_similarity);
    EmbeddingSettings { model, min_similarity: library.and_then(|l| l.min_similarity).unwrap_or(default_similarity) }
}

/// Umbral de similitud por defecto: cada modelo de embeddings puntúa en una escala distinta.
fn default_min_similarity(model: &str) -> f32 {
    if model.contains("qwen3-embedding") { QWEN3_MIN_SIMILARITY } else { DEFAULT_MIN_SIMILARITY }
}

/// Prefijos (documento, consulta) que espera cada modelo: nomic-embed-text distingue ambos y
/// qwen3-embedding solo instruye la consulta; los demás no usan ninguno.
fn prefixes(model: &str) -> (&'static str, &'static str) {
    if model.contains("nomic") {
        ("search_document: ", "search_query: ")
    } else if model.contains("qwen3-embedding") {
        ("", QWEN3_QUERY_PREFIX)
    } else {
        ("", "")
    }
}

/// Avisa una sola vez por sesión si el modelo de embeddings no está disponible.
fn warn_embeddings_unavailable(model: &str, error: &anyhow::Error) {
    static WARNED: AtomicBool = AtomicBool::new(false);
    if !WARNED.swap(true, Ordering::Relaxed) {
        println!("{}", format!("⚠️  Búsqueda por significado no disponible ({}: {:#}); se busca solo por palabras. \
            Instálalo con: ollama pull {}", model, error, model).bright_yellow());
    }
}

/// Calcula los vectores de los fragmentos que aún no los tienen. Devuelve cuántos calculó.
pub async fn ensure_embeddings(client: &OllamaClient, verbose: bool) -> usize {
    let Some(model) = embedding_settings().model else { return 0 };
    let missing = global().missing_embeddings(&model);
    if missing.is_empty() {
        return 0;
    }
    if verbose {
        println!("{}", format!("🧠 Calculando el significado de {} fragmentos con {}...", missing.len(), model).bright_black());
    }
    let (document_prefix, _) = prefixes(&model);
    let mut done = 0;
    for batch in missing.chunks(EMBED_BATCH) {
        let inputs: Vec<String> = batch.iter().map(|(_, text)| format!("{}{}", document_prefix, text)).collect();
        match client.embed(&model, &inputs).await {
            Ok(vectors) => {
                let items = batch.iter().map(|(key, _)| key.clone()).zip(vectors).collect();
                if let Err(e) = global().store_embeddings(&model, items) {
                    println!("{}", format!("⚠️  No se pudieron guardar los vectores: {:#}", e).bright_yellow());
                    return done;
                }
                done += batch.len();
            }
            Err(e) => {
                warn_embeddings_unavailable(&model, &e);
                return done;
            }
        }
    }
    done
}

/// Búsqueda híbrida: por palabras y por significado, combinadas. Si el modelo de embeddings no
/// está disponible, busca solo por palabras.
pub async fn hybrid_search(client: &OllamaClient, query: &str, k: usize, filter: SearchFilter) -> Vec<Hit> {
    let settings = embedding_settings();
    let keyword = global().keyword_candidates(query, CANDIDATES, &filter);
    let mut semantic = Vec::new();
    if let Some(model) = &settings.model {
        ensure_embeddings(client, true).await;
        let (_, query_prefix) = prefixes(model);
        match client.embed(model, &[format!("{}{}", query_prefix, query)]).await {
            Ok(vectors) => semantic = global().semantic_candidates(model, &vectors[0], CANDIDATES, &filter),
            Err(e) => warn_embeddings_unavailable(model, &e),
        }
    }
    fuse(keyword, semantic, settings.min_similarity, k)
}

/// Ejecuta la herramienta search_library y muestra en pantalla qué se buscó.
pub async fn execute_search_tool(client: &OllamaClient, args: &serde_json::Value) -> (String, Vec<String>) {
    let Some(query) = args.get("query").and_then(|q| q.as_str()).map(str::trim).filter(|q| !q.is_empty()) else {
        return ("Error: falta el argumento 'query'".to_string(), Vec::new());
    };
    println!("{}", format!("📚 Buscando en la biblioteca: {}", query).bright_cyan());
    let hits = hybrid_search(client, query, SEARCH_RESULTS, SearchFilter::All).await;
    let (text, sources) = format_hits(query, &hits);
    let found = if sources.is_empty() { "sin resultados".to_string() } else { sources.join(", ") };
    println!("{}", format!("   ↳ {}", found).bright_black());
    (text, sources)
}

/// Contexto de la biblioteca para añadir al mensaje en los modelos sin herramientas.
pub async fn context_for(client: &OllamaClient, question: &str, k: usize) -> String {
    let hits = hybrid_search(client, question, k, SearchFilter::All).await;
    if hits.is_empty() {
        return String::new();
    }
    let mut context = String::from("=== INFORMACIÓN RELEVANTE DE TU BIBLIOTECA ===\n\n");
    for (i, hit) in hits.iter().enumerate() {
        context.push_str(&format!("[FUENTE {}: {}]\n{}\n\n", i + 1, hit.chunk.source, hit.chunk.text.trim()));
    }
    context.push_str("=== FIN DEL CONTEXTO ===\n\n\
        INSTRUCCIÓN: Responde la pregunta del usuario usando SOLO la información proporcionada en el contexto anterior.\n\
        Si no encuentras la respuesta en el contexto, indícalo claramente.\n\n");
    context
}

/// Biblioteca compartida por el chat, los agentes y los comandos.
pub fn global() -> MutexGuard<'static, Library> {
    static LIBRARY: OnceLock<Mutex<Library>> = OnceLock::new();
    LIBRARY.get_or_init(|| {
        let library = Library::open(LIBRARY_DIR).unwrap_or_else(|e| {
            println!("{}", format!("⚠️ No se pudo abrir la biblioteca ({:#}); se empieza vacía.", e).bright_yellow());
            Library { dir: PathBuf::from(LIBRARY_DIR), entries: Vec::new(), index: RAGSystem::new(), vectors: VectorStore::default() }
        });
        Mutex::new(library)
    }).lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Hash FNV-1a de 64 bits: estable entre ejecuciones y versiones de Rust.
pub(crate) fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in bytes {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn chunk_key(text: &str) -> String {
    format!("{:016x}", fnv1a(text.as_bytes()))
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0.0f32, 0.0f32, 0.0f32);
    for (x, y) in a.iter().zip(b) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na.sqrt() * nb.sqrt()) }
}

/// Identificador estable a partir del origen, usado como nombre de archivo.
fn entry_id(source: &str) -> String {
    format!("{:016x}", fnv1a(source.as_bytes()))
}

fn now() -> String {
    Local::now().format("%Y-%m-%d %H:%M").to_string()
}

/// Huella del contenido del archivo. Tamaño y fecha no bastan: un cambio que conserva el
/// tamaño hecho en el mismo segundo pasaría desapercibido.
fn fingerprint(path: &Path) -> Result<String> {
    let bytes = fs::read(path)?;
    Ok(format!("{}-{:016x}", bytes.len(), fnv1a(&bytes)))
}

fn document_source(path: &Path) -> String {
    path.to_string_lossy().trim_start_matches("./").to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("library_test_{}_{}", name, std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn stores_and_reopens_entries() {
        let dir = temp_dir("store");
        let mut library = Library::open(&dir).unwrap();
        assert!(library.is_empty());
        assert!(!dir.exists(), "abrir no debe crear la carpeta");

        library.upsert(EntryKind::Web, "https://docs.rs/tokio", "tokio", "Tokio es un runtime asíncrono para Rust", "").unwrap();
        let reopened = Library::open(&dir).unwrap();
        let entry = reopened.get("https://docs.rs/tokio").unwrap();
        assert_eq!(entry.kind, EntryKind::Web);
        assert_eq!(reopened.text(entry).unwrap(), "Tokio es un runtime asíncrono para Rust");
        assert_eq!(reopened.keyword_candidates("runtime asíncrono", 5, &SearchFilter::All)[0].source, "https://docs.rs/tokio");
        assert!(reopened.overview().contains("[web] https://docs.rs/tokio"));

        let mut reopened = reopened;
        reopened.upsert(EntryKind::Web, "https://docs.rs/tokio", "tokio", "Versión nueva", "").unwrap();
        assert_eq!(reopened.entries().len(), 1, "actualizar no debe duplicar");
        assert!(reopened.remove("https://docs.rs/tokio").unwrap());
        assert!(Library::open(&dir).unwrap().is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn syncs_documents_only_when_they_change() {
        let dir = temp_dir("sync");
        let docs = dir.join("doc_input");
        let mut library = Library::open(dir.join("library")).unwrap();

        let report = library.sync_documents(&docs).unwrap();
        assert!(report.created_dir && docs.is_dir());

        fs::write(docs.join("guia.md"), "Guía del framework Zeta: usa zeta::run para iniciar").unwrap();
        fs::write(docs.join("imagen.png"), "no es texto").unwrap();
        let report = library.sync_documents(&docs).unwrap();
        assert_eq!(report.added.len(), 1);
        assert!(library.keyword_candidates("zeta", 5, &SearchFilter::All)[0].text.contains("zeta::run"));

        let report = library.sync_documents(&docs).unwrap();
        assert_eq!((report.added.len(), report.updated.len(), report.unchanged), (0, 0, 1), "sin cambios no se reprocesa");

        // Mismo tamaño (52 bytes) y mismo segundo: solo se detecta comparando el contenido
        fs::write(docs.join("guia.md"), "Guía del framework Zeta versión 2: usa zeta::start").unwrap();
        let report = library.sync_documents(&docs).unwrap();
        assert_eq!(report.updated.len(), 1);
        assert!(library.keyword_candidates("zeta", 5, &SearchFilter::All)[0].text.contains("zeta::start"));

        fs::remove_file(docs.join("guia.md")).unwrap();
        let report = library.sync_documents(&docs).unwrap();
        assert_eq!(report.removed.len(), 1);
        assert!(library.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn document_search_ignores_saved_web_pages() {
        let dir = temp_dir("docs_only");
        let mut library = Library::open(&dir).unwrap();
        library.upsert(EntryKind::Web, "https://ejemplo.com", "web", "La garantía dura dos años según la web", "").unwrap();
        library.upsert(EntryKind::Document, "doc_input/manual.md", "manual", "La garantía del producto dura un año", "x").unwrap();
        let results = library.keyword_candidates("garantía", 5, &SearchFilter::Documents);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].source, "doc_input/manual.md");
        assert_eq!(library.document_count(), 1);
        let only_web = library.keyword_candidates("garantía", 5, &SearchFilter::Source("https://ejemplo.com".into()));
        assert_eq!(only_web.len(), 1);
        assert_eq!(only_web[0].source, "https://ejemplo.com");
        let _ = fs::remove_dir_all(&dir);
    }

    fn chunk(source: &str, text: &str) -> DocumentChunk {
        DocumentChunk { text: text.into(), source: source.into(), page: None }
    }

    #[test]
    fn fusion_rewards_chunks_found_by_both_methods_and_drops_weak_similarity() {
        let a = chunk("doc", "A");
        let b = chunk("doc", "B");
        let c = chunk("doc", "C");
        let weak = chunk("doc", "D");
        let hits = fuse(vec![a.clone(), b.clone()], vec![(b.clone(), 0.70), (c.clone(), 0.60), (weak, 0.40)], 0.55, 10);
        let order: Vec<&str> = hits.iter().map(|h| h.chunk.text.as_str()).collect();
        assert_eq!(order, vec!["B", "A", "C"], "B aparece en ambas listas; D no llega a la similitud mínima");
        assert!(hits[0].by_words && hits[0].similarity == Some(0.70));
        assert!(!hits[2].by_words && hits[2].similarity == Some(0.60));
        assert!(fuse(vec![], vec![(c, 0.30)], 0.55, 5).is_empty(), "sin relación suficiente no hay resultados");
    }

    #[test]
    fn cosine_similarity() {
        assert!((cosine(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!(cosine(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-6);
        assert_eq!(cosine(&[0.0, 0.0], &[1.0, 1.0]), 0.0);
    }

    #[test]
    fn embedding_prefixes_and_thresholds_depend_on_the_model() {
        assert_eq!(prefixes("nomic-embed-text"), ("search_document: ", "search_query: "));
        let (document, query) = prefixes("qwen3-embedding:0.6b");
        assert_eq!(document, "");
        assert!(query.starts_with("Instruct: ") && query.ends_with("Query: "));
        assert_eq!(prefixes("otro-modelo"), ("", ""));
        assert_eq!(default_min_similarity("qwen3-embedding:0.6b"), QWEN3_MIN_SIMILARITY);
        assert_eq!(default_min_similarity("nomic-embed-text"), DEFAULT_MIN_SIMILARITY);
    }

    #[test]
    fn embeddings_are_stored_per_model_and_pruned() {
        let dir = temp_dir("vectors");
        let mut library = Library::open(&dir).unwrap();
        library.upsert(EntryKind::Document, "doc_input/a.md", "a", "La garantía dura un año", "x").unwrap();
        let missing = library.missing_embeddings("modelo-a");
        assert_eq!(missing.len(), 1);
        library.store_embeddings("modelo-a", vec![(missing[0].0.clone(), vec![1.0, 0.0])]).unwrap();
        assert!(library.missing_embeddings("modelo-a").is_empty());
        assert_eq!(library.missing_embeddings("modelo-b").len(), 1, "otro modelo necesita sus propios vectores");

        let reopened = Library::open(&dir).unwrap();
        assert!(reopened.missing_embeddings("modelo-a").is_empty(), "los vectores se guardan en disco");
        let found = reopened.semantic_candidates("modelo-a", &[1.0, 0.0], 5, &SearchFilter::Documents);
        assert_eq!(found.len(), 1);
        assert!(reopened.semantic_candidates("modelo-b", &[1.0, 0.0], 5, &SearchFilter::Documents).is_empty());

        let mut reopened = reopened;
        reopened.upsert(EntryKind::Document, "doc_input/a.md", "a", "Texto nuevo", "y").unwrap();
        let missing = reopened.missing_embeddings("modelo-a");
        reopened.store_embeddings("modelo-a", vec![(missing[0].0.clone(), vec![0.0, 1.0])]).unwrap();
        assert_eq!(reopened.vectors.vectors.len(), 1, "se descartan los vectores de fragmentos que ya no existen");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn entry_ids_are_stable_and_distinct() {
        assert_eq!(entry_id("https://a.com"), entry_id("https://a.com"));
        assert_ne!(entry_id("https://a.com"), entry_id("https://b.com"));
        assert_eq!(entry_id("").len(), 16);
    }
}
