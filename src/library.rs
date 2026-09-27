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
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock};
use walkdir::WalkDir;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EntryKind {
    Web,
    Document,
}

impl EntryKind {
    pub fn label(self) -> &'static str {
        match self {
            EntryKind::Web => "web",
            EntryKind::Document => "documento",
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

#[derive(Debug, Default)]
pub struct SyncReport {
    pub created_dir: bool,
    pub added: Vec<String>,
    pub updated: Vec<String>,
    pub removed: Vec<String>,
    pub unchanged: usize,
    pub errors: Vec<(String, String)>,
}

pub struct Library {
    dir: PathBuf,
    entries: Vec<Entry>,
    index: RAGSystem,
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
        let mut library = Self { dir, entries, index: RAGSystem::new() };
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

    /// Sincroniza los documentos de `docs_dir` con la biblioteca: añade los nuevos, vuelve a
    /// procesar los modificados y quita los que ya no existen. Crea la carpeta si no existe.
    pub fn sync_documents(&mut self, docs_dir: &Path) -> Result<SyncReport> {
        let mut report = SyncReport::default();
        if !docs_dir.exists() {
            fs::create_dir_all(docs_dir)?;
            report.created_dir = true;
        }
        let mut present = Vec::new();
        for entry in WalkDir::new(docs_dir).into_iter().filter_map(|e| e.ok()).filter(|e| e.file_type().is_file()) {
            let path = entry.path();
            let source = document_source(path);
            let Ok(print) = fingerprint(path) else { continue };
            if self.get(&source).is_some_and(|e| e.fingerprint == print) {
                present.push(source);
                report.unchanged += 1;
                continue;
            }
            let Some(extracted) = extract_document_text(path) else { continue };
            println!("{} {}", "📄 Procesando:".bright_cyan(), source);
            match extracted {
                Ok(text) if !text.trim().is_empty() => {
                    let existed = self.get(&source).is_some();
                    let title = path.file_name().map_or(source.clone(), |n| n.to_string_lossy().to_string());
                    self.upsert(EntryKind::Document, &source, &title, &text, &print)?;
                    if existed { report.updated.push(source.clone()) } else { report.added.push(source.clone()) }
                    present.push(source);
                }
                Ok(_) => report.errors.push((source, "no contiene texto (¿es un PDF escaneado?)".to_string())),
                Err(e) => report.errors.push((source, e.to_string())),
            }
        }
        let gone: Vec<String> = self.entries.iter()
            .filter(|e| e.kind == EntryKind::Document && !present.contains(&e.source))
            .map(|e| e.source.clone())
            .collect();
        for source in gone {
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

    /// Resultado de la herramienta search_library: los fragmentos más relevantes, con su origen,
    /// y la lista de orígenes encontrados.
    pub fn search_with_sources(&self, query: &str) -> (String, Vec<String>) {
        let results = self.index.search_quiet(query, SEARCH_RESULTS);
        if results.is_empty() {
            return (format!("No se encontró nada en la biblioteca para '{}'. Prueba con otros términos \
                            (la búsqueda es por palabras exactas) o busca en internet.", query), Vec::new());
        }
        let mut text = format!("Fragmentos de la biblioteca para '{}':\n", query);
        let mut sources: Vec<String> = Vec::new();
        for (i, (chunk, _)) in results.iter().enumerate() {
            text.push_str(&format!("\n[{}] Origen: {}\n{}\n", i + 1, chunk.source, chunk.text.trim()));
            if !sources.contains(&chunk.source) {
                sources.push(chunk.source.clone());
            }
        }
        (text, sources)
    }

    /// Busca solo en los documentos de doc_input, sin las páginas web guardadas (modo /RAG_only).
    pub fn search_documents(&self, query: &str, top_k: usize) -> Vec<(DocumentChunk, f64)> {
        let documents: Vec<&str> = self.entries.iter()
            .filter(|e| e.kind == EntryKind::Document)
            .map(|e| e.source.as_str())
            .collect();
        self.index.search_quiet(query, usize::MAX).into_iter()
            .filter(|(chunk, _)| documents.contains(&chunk.source.as_str()))
            .take(top_k)
            .collect()
    }

    pub fn document_count(&self) -> usize {
        self.entries.iter().filter(|e| e.kind == EntryKind::Document).count()
    }

    /// Instrucciones e índice de la biblioteca para el prompt del modelo (vacío si no hay nada).
    pub fn prompt_section(&self) -> Option<String> {
        (!self.is_empty()).then(|| format!("{}\n{}", LIBRARY_PROMPT, self.overview()))
    }
}

/// Ejecuta la herramienta search_library y muestra en pantalla qué se buscó.
pub fn execute_search_tool(args: &serde_json::Value) -> (String, Vec<String>) {
    let Some(query) = args.get("query").and_then(|q| q.as_str()).map(str::trim).filter(|q| !q.is_empty()) else {
        return ("Error: falta el argumento 'query'".to_string(), Vec::new());
    };
    println!("{}", format!("📚 Buscando en la biblioteca: {}", query).bright_cyan());
    let (text, sources) = global().search_with_sources(query);
    let found = if sources.is_empty() { "sin resultados".to_string() } else { sources.join(", ") };
    println!("{}", format!("   ↳ {}", found).bright_black());
    (text, sources)
}

/// Biblioteca compartida por el chat, los agentes y los comandos.
pub fn global() -> MutexGuard<'static, Library> {
    static LIBRARY: OnceLock<Mutex<Library>> = OnceLock::new();
    LIBRARY.get_or_init(|| {
        let library = Library::open(LIBRARY_DIR).unwrap_or_else(|e| {
            println!("{}", format!("⚠️ No se pudo abrir la biblioteca ({:#}); se empieza vacía.", e).bright_yellow());
            Library { dir: PathBuf::from(LIBRARY_DIR), entries: Vec::new(), index: RAGSystem::new() }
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
        assert!(reopened.search_with_sources("runtime asíncrono").0.contains("Origen: https://docs.rs/tokio"));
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
        assert!(library.search_with_sources("zeta").0.contains("zeta::run"));

        let report = library.sync_documents(&docs).unwrap();
        assert_eq!((report.added.len(), report.updated.len(), report.unchanged), (0, 0, 1), "sin cambios no se reprocesa");

        // Mismo tamaño (52 bytes) y mismo segundo: solo se detecta comparando el contenido
        fs::write(docs.join("guia.md"), "Guía del framework Zeta versión 2: usa zeta::start").unwrap();
        let report = library.sync_documents(&docs).unwrap();
        assert_eq!(report.updated.len(), 1);
        assert!(library.search_with_sources("zeta").0.contains("zeta::start"));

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
        let results = library.search_documents("garantía", 5);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0.source, "doc_input/manual.md");
        assert_eq!(library.document_count(), 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn entry_ids_are_stable_and_distinct() {
        assert_eq!(entry_id("https://a.com"), entry_id("https://a.com"));
        assert_ne!(entry_id("https://a.com"), entry_id("https://b.com"));
        assert_eq!(entry_id("").len(), 16);
    }
}
