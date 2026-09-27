use anyhow::Result;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use pdf_extract::extract_text;
use regex::Regex;
use colored::*;

/// Limpia el texto extraído de un PDF: convierte espacios no separables en espacios
/// normales y colapsa los espacios repetidos, conservando los saltos de línea.
fn normalize_pdf_text(text: &str) -> String {
    text.lines()
        .map(|line| line.split(|c: char| c.is_whitespace()).filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" "))
        .collect::<Vec<_>>()
        .join("\n")
}

#[derive(Debug, Clone)]
pub struct DocumentChunk {
    pub text: String,
    pub source: String,
    pub page: Option<u32>,
}

/// Índice de búsqueda por palabras (TF-IDF) sobre fragmentos de texto.
/// Los textos provienen de la biblioteca (documentos y páginas web guardadas).
pub struct RAGSystem {
    pub chunks: Vec<DocumentChunk>,
    term_frequencies: Vec<HashMap<String, usize>>,
    document_frequencies: HashMap<String, usize>,
    total_documents: usize,
}

/// Extrae el texto de un documento admitido (.pdf, .md, .txt, .text).
/// Devuelve None si la extensión no está admitida.
pub fn extract_document_text(path: &Path) -> Option<Result<String>> {
    let extension = path.extension()?.to_string_lossy().to_lowercase();
    Some(match extension.as_str() {
        "pdf" => extract_text(path).map(|t| normalize_pdf_text(&t)).map_err(anyhow::Error::from),
        "txt" | "md" | "text" => fs::read_to_string(path).map_err(anyhow::Error::from),
        _ => return None,
    })
}

impl RAGSystem {
    pub fn new() -> Self {
        Self {
            chunks: Vec::new(),
            term_frequencies: Vec::new(),
            document_frequencies: HashMap::new(),
            total_documents: 0,
        }
    }

    /// Divide un texto en fragmentos y los añade al índice. Llama a `reindex` al terminar de añadir.
    pub fn add_text(&mut self, source: &str, text: &str) {
        for chunk in self.split_into_chunks(text) {
            self.chunks.push(DocumentChunk { text: chunk, source: source.to_string(), page: None });
        }
    }

    pub fn reindex(&mut self) {
        self.calculate_document_frequencies();
    }

    fn split_into_chunks(&self, text: &str) -> Vec<String> {
        let mut chunks = Vec::new();
        let chunk_size = 1500;
        let overlap = 300;
        
        let paragraphs: Vec<&str> = text.split("\n\n").collect();
        let mut current_chunk = String::new();
        
        for para in paragraphs {
            if current_chunk.len() + para.len() > chunk_size && !current_chunk.is_empty() {
                chunks.push(current_chunk.clone());
                let words: Vec<&str> = current_chunk.split_whitespace().collect();
                let last_part = words[words.len().saturating_sub(overlap/10)..].join(" ");
                current_chunk = last_part;
                current_chunk.push_str("\n\n");
            }
            current_chunk.push_str(para);
            current_chunk.push_str("\n\n");
        }
        
        if !current_chunk.is_empty() {
            chunks.push(current_chunk);
        }
        
        if chunks.is_empty() {
            let words: Vec<&str> = text.split_whitespace().collect();
            if words.is_empty() {
                return chunks;
            }
            
            let mut start = 0;
            while start < words.len() {
                let end = (start + chunk_size).min(words.len());
                let chunk = words[start..end].join(" ");
                chunks.push(chunk);
                if end == words.len() { break; }
                start += chunk_size - overlap;
            }
        }
        
        chunks
    }

    fn tokenize(&self, text: &str) -> Vec<String> {
        // Cualquier letra o número Unicode: cubre acentos de francés, español, etc.
        let re = Regex::new(r"[\p{L}\p{N}]+").unwrap();
        re.find_iter(&text.to_lowercase())
            .map(|m| m.as_str().to_string())
            .filter(|word| word.chars().count() > 2)
            .collect()
    }

    fn calculate_document_frequencies(&mut self) {
        self.term_frequencies.clear();
        self.document_frequencies.clear();
        
        for chunk in &self.chunks {
            let terms = self.tokenize(&chunk.text);
            let mut tf = HashMap::new();
            for term in terms {
                *tf.entry(term).or_insert(0) += 1;
            }
            // Cada término cuenta una sola vez por fragmento, aunque aparezca varias veces en él
            for term in tf.keys() {
                *self.document_frequencies.entry(term.clone()).or_insert(0) += 1;
            }
            self.term_frequencies.push(tf);
        }
        self.total_documents = self.chunks.len();
    }

    /// Búsqueda sin mensajes en pantalla (para la herramienta search_library).
    pub fn search_quiet(&self, query: &str, top_k: usize) -> Vec<(DocumentChunk, f64)> {
        self.search_with_output(query, top_k, false)
    }

    /// Búsqueda que muestra los términos y las coincidencias (para /search y el diagnóstico).
    pub fn search(&self, query: &str, top_k: usize) -> Vec<(DocumentChunk, f64)> {
        self.search_with_output(query, top_k, true)
    }

    fn search_with_output(&self, query: &str, top_k: usize, verbose: bool) -> Vec<(DocumentChunk, f64)> {
        if self.chunks.is_empty() {
            return Vec::new();
        }

        let query_terms = self.tokenize(query);
        
        if verbose && !query_terms.is_empty() {
            println!("{}", format!("🔎 Términos de búsqueda: {:?}", query_terms).bright_black());
        }
        
        // Búsqueda más flexible: búsqueda parcial y coincidencias parciales
        let mut scores = Vec::new();
        let query_lower = query.to_lowercase();
        
        for (i, chunk) in self.chunks.iter().enumerate() {
            let mut score = 0.0;
            let chunk_lower = chunk.text.to_lowercase();
            
            // Búsqueda exacta de términos tokenizados
            for term in &query_terms {
                if let Some(tf) = self.term_frequencies[i].get(term) {
                    // IDF suavizado: siempre positivo, incluso si el término aparece en todos los fragmentos
                    let df = *self.document_frequencies.get(term).unwrap_or(&0) as f64;
                    let idf = ((1.0 + self.total_documents as f64) / (1.0 + df)).ln() + 1.0;
                    let term_score = (*tf as f64) * idf;
                    score += term_score;
                    
                    if verbose && term_score > 0.0 {
                        println!("{}", format!("   ✅ Coincidencia exacta '{}' (tf={}, idf={:.2})", 
                            term, tf, idf).bright_black());
                    }
                }
            }
            
            // Búsqueda de texto parcial (backup)
            if score == 0.0 && chunk_lower.contains(&query_lower) {
                score = 0.5; // Puntuación baja para coincidencias parciales
                if verbose {
                    println!("{}", "   🔄 Coincidencia parcial detectada".bright_black());
                }
            }
            
            // Búsqueda de términos individuales
            if score == 0.0 {
                for term in &query_terms {
                    if chunk_lower.contains(term) {
                        score += 0.3; // Puntuación muy baja para términos sueltos
                        if verbose {
                            println!("{}", format!("   🔍 Término '{}' encontrado en texto", term).bright_black());
                        }
                    }
                }
            }
            
            if score > 0.0 {
                scores.push((chunk.clone(), score));
            }
        }
        
        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let results = scores.into_iter().take(top_k).collect::<Vec<_>>();
        if !verbose {
            return results;
        }
        
        if !results.is_empty() {
            println!("{}", format!("📊 Encontrados {} fragmentos relevantes", results.len()).bright_green());
            for (i, (chunk, score)) in results.iter().enumerate() {
                println!("{}", format!("   {}. {} (score: {:.2})", i+1, chunk.source, score).bright_black());
                println!("{}", format!("      Preview: {}", &chunk.text.chars().take(100).collect::<String>()).bright_black());
            }
        } else if !query_terms.is_empty() {
            println!("{}", "⚠️ No se encontraron fragmentos relevantes".bright_yellow());
            // Mostrar ayuda adicional
            println!("{}", "💡 Sugerencias:".bright_cyan());
            println!("   - Intenta con términos más específicos del documento");
            println!("   - Usa /search para probar términos individuales");
            println!("   - Verifica el contenido con /debug");
        }
        
        results
    }

    pub fn get_relevant_context(&self, question: &str, max_chunks: usize) -> String {
        let results = self.search(question, max_chunks);
        if results.is_empty() {
            return String::new();
        }
        
        let mut context = String::from("=== INFORMACIÓN RELEVANTE DE TUS DOCUMENTOS ===\n\n");
        
        for (i, (chunk, _score)) in results.iter().enumerate() {
            context.push_str(&format!(
                "[FUENTE {}: {}]\n",
                i + 1,
                chunk.source
            ));
            context.push_str("─────────────────────────────────────────────\n");
            context.push_str(&chunk.text);
            context.push_str("\n\n");
        }
        
        context.push_str("=== FIN DEL CONTEXTO ===\n\n");
        context.push_str("INSTRUCCIÓN: Responde la pregunta del usuario usando SOLO la información proporcionada en el contexto anterior.\n");
        context.push_str("Si no encuentras la respuesta en el contexto, indícalo claramente.\n\n");
        
        context
    }

    pub fn debug_info(&self) {
        println!("\n{}", "=== DIAGNÓSTICO RAG ===".bright_yellow());
        println!("Chunks cargados: {}", self.chunks.len().to_string().bright_cyan());
        if self.chunks.is_empty() {
            println!("{}", "⚠️ La biblioteca está vacía. Añade documentos con /load o lee páginas web.".bright_red());
            return;
        }
        
        println!("{}", "✅ Documentos cargados correctamente".bright_green());
        
        // Mostrar información de fuentes
        let mut sources = std::collections::HashSet::new();
        for chunk in &self.chunks {
            sources.insert(&chunk.source);
        }
        println!("   Fuentes encontradas: {}", sources.len().to_string().bright_green());
        for source in &sources {
            println!("   📄 {}", source.bright_cyan());
        }
        println!();
        
        // Mostrar vocabulario
        let mut all_terms = std::collections::HashSet::new();
        for tf in &self.term_frequencies {
            for term in tf.keys() {
                all_terms.insert(term);
            }
        }
        println!("   Términos únicos en vocabulario: {}", all_terms.len().to_string().bright_green());
        
        if !all_terms.is_empty() {
            let mut terms_vec: Vec<String> = all_terms.iter().take(20).map(|s| s.to_string()).collect();
            terms_vec.sort();
            println!("   Ejemplos de términos: {}", terms_vec.join(", ").bright_black());
        }
        println!();
        
        // Mostrar previews de chunks
        println!("   Primer chunk preview:");
        if let Some(first) = self.chunks.first() {
            println!("   Fuente: {}", first.source.bright_cyan());
            println!("   Texto: {}", first.text.chars().take(200).collect::<String>());
            println!();
        }
        
        if self.chunks.len() > 1 {
            println!("   Último chunk preview:");
            if let Some(last) = self.chunks.last() {
                println!("   Fuente: {}", last.source.bright_cyan());
                println!("   Texto: {}", last.text.chars().take(200).collect::<String>());
                println!();
            }
        }
        
        // Sugerencias para búsqueda
        println!("{}", "💡 Sugerencias para búsqueda:".bright_cyan());
        println!("   - Prueba con términos que aparecen en el vocabulario arriba");
        println!("   - Usa /search <término> para buscar términos individuales");
        println!("   - Intenta con palabras clave del documento (ej: 'qualité', 'politique')");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rag_with(texts: &[&str]) -> RAGSystem {
        let mut rag = RAGSystem::new();
        for (i, t) in texts.iter().enumerate() {
            rag.chunks.push(DocumentChunk { text: t.to_string(), source: format!("doc{}", i), page: None });
        }
        rag.calculate_document_frequencies();
        rag
    }

    #[test]
    fn extracts_supported_documents_only() {
        let dir = std::env::temp_dir().join(format!("rag_extract_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("a.md"), "# Hola").unwrap();
        fs::write(dir.join("b.png"), "x").unwrap();
        assert_eq!(extract_document_text(&dir.join("a.md")).unwrap().unwrap(), "# Hola");
        assert!(extract_document_text(&dir.join("b.png")).is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn quiet_and_verbose_search_agree() {
        let rag = rag_with(&["qualité audit", "qualité service"]);
        assert_eq!(rag.search_quiet("audit", 5).len(), rag.search("audit", 5).len());
    }

    #[test]
    fn finds_term_present_in_single_chunk() {
        let rag = rag_with(&["Politique de la qualité. La qualité est une priorité pour la qualité."]);
        assert_eq!(rag.search("qualité", 5).len(), 1);
    }

    #[test]
    fn finds_term_present_in_every_chunk() {
        let rag = rag_with(&["qualité des services", "qualité du produit", "qualité client"]);
        assert_eq!(rag.search("qualité", 5).len(), 3);
    }

    #[test]
    fn rarer_term_scores_higher() {
        let rag = rag_with(&["qualité audit", "qualité service", "qualité client"]);
        let results = rag.search("qualité audit", 3);
        assert_eq!(results[0].0.source, "doc0");
    }

    #[test]
    fn normalizes_non_breaking_spaces() {
        assert_eq!(normalize_pdf_text("Politique\u{a0}de \u{a0} la\u{a0}qualité\u{a0}\n\u{a0}\nFin"), "Politique de la qualité\n\nFin");
    }
}

#[cfg(test)]
mod tokenize_tests {
    use super::*;

    #[test]
    fn keeps_spanish_accented_words_whole() {
        let rag = RAGSystem::new();
        assert_eq!(rag.tokenize("¿Cuál es la política de calidad?"), vec!["cuál", "política", "calidad"]);
    }
}
