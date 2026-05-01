use anyhow::Result;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;
use pdf_extract::extract_text;
use regex::Regex;
use colored::*;

#[derive(Debug, Clone)]
pub struct DocumentChunk {
    pub text: String,
    pub source: String,
    pub page: Option<u32>,
}

pub struct RAGSystem {
    pub chunks: Vec<DocumentChunk>,
    term_frequencies: Vec<HashMap<String, usize>>,
    document_frequencies: HashMap<String, usize>,
    total_documents: usize,
    data_dir: PathBuf,
}

impl RAGSystem {
    pub fn new(data_dir: &str) -> Self {
        let data_dir = PathBuf::from(data_dir);
        if !data_dir.exists() {
            fs::create_dir_all(&data_dir).expect("No se pudo crear el directorio de datos");
        }

        Self {
            chunks: Vec::new(),
            term_frequencies: Vec::new(),
            document_frequencies: HashMap::new(),
            total_documents: 0,
            data_dir,
        }
    }

    pub fn load_documents(&mut self) -> Result<()> {
        println!("{}", "📂 Escaneando documentos...".bright_yellow());
        
        for entry in WalkDir::new(&self.data_dir)
            .into_iter()
            .filter_map(|e| e.ok())
        {
            let path = entry.path();
            if path.is_file() {
                if let Some(ext) = path.extension() {
                    match ext.to_string_lossy().as_ref() {
                        "pdf" => self.process_pdf(path)?,
                        "txt" | "md" | "text" => self.process_text(path)?,
                        _ => continue,
                    }
                }
            }
        }

        self.calculate_document_frequencies();
        println!("{}", format!("✅ Documentos procesados: {} fragmentos", self.chunks.len()).bright_green());
        Ok(())
    }

    fn process_pdf(&mut self, path: &Path) -> Result<()> {
        println!("{} {}", "📄 Procesando PDF:".bright_cyan(), path.display());
        let text = extract_text(path)?;
        let chunks = self.split_into_chunks(&text);
        
        for chunk in chunks {
            self.chunks.push(DocumentChunk {
                text: chunk,
                source: path.to_string_lossy().to_string(),
                page: None,
            });
        }
        Ok(())
    }

    fn process_text(&mut self, path: &Path) -> Result<()> {
        println!("{} {}", "📄 Procesando texto:".bright_cyan(), path.display());
        let text = fs::read_to_string(path)?;
        let chunks = self.split_into_chunks(&text);
        
        for chunk in chunks {
            self.chunks.push(DocumentChunk {
                text: chunk,
                source: path.to_string_lossy().to_string(),
                page: None,
            });
        }
        Ok(())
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
        // Mejor regex para manejar francés, español e inglés
        let re = Regex::new(r"[a-zA-ZàâäéèêëïîôöùûüÿñççÁÀÂÄÉÈÊËÏÎÔÖÙÛÜŸÑÇ0-9]+").unwrap();
        re.find_iter(&text.to_lowercase())
            .map(|m| m.as_str().to_string())
            .filter(|word| word.len() > 2)
            .collect()
    }

    fn calculate_document_frequencies(&mut self) {
        self.term_frequencies.clear();
        self.document_frequencies.clear();
        
        for chunk in &self.chunks {
            let terms = self.tokenize(&chunk.text);
            let mut tf = HashMap::new();
            for term in terms {
                *tf.entry(term.clone()).or_insert(0) += 1;
                *self.document_frequencies.entry(term).or_insert(0) += 1;
            }
            self.term_frequencies.push(tf);
        }
        self.total_documents = self.chunks.len();
    }

    pub fn search(&self, query: &str, top_k: usize) -> Vec<(DocumentChunk, f64)> {
        if self.chunks.is_empty() {
            return Vec::new();
        }

        let query_terms = self.tokenize(query);
        
        if !query_terms.is_empty() {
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
                    let idf = ((self.total_documents as f64) / 
                              (1.0 + *self.document_frequencies.get(term).unwrap_or(&1) as f64)).ln();
                    let term_score = (*tf as f64) * idf;
                    score += term_score;
                    
                    if term_score > 0.0 && !query_terms.is_empty() {
                        println!("{}", format!("   ✅ Coincidencia exacta '{}' (tf={}, idf={:.2})", 
                            term, tf, idf).bright_black());
                    }
                }
            }
            
            // Búsqueda de texto parcial (backup)
            if score == 0.0 && chunk_lower.contains(&query_lower) {
                score = 0.5; // Puntuación baja para coincidencias parciales
                println!("{}", "   🔄 Coincidencia parcial detectada".bright_black());
            }
            
            // Búsqueda de términos individuales
            if score == 0.0 {
                for term in &query_terms {
                    if chunk_lower.contains(term) {
                        score += 0.3; // Puntuación muy baja para términos sueltos
                        println!("{}", format!("   🔍 Término '{}' encontrado en texto", term).bright_black());
                    }
                }
            }
            
            if score > 0.0 {
                scores.push((chunk.clone(), score));
            }
        }
        
        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let results = scores.into_iter().take(top_k).collect::<Vec<_>>();
        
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
        
        for (i, (chunk, score)) in results.iter().enumerate() {
            context.push_str(&format!(
                "[FUENTE {}: {} (relevancia: {:.1}%)]\n", 
                i + 1, 
                chunk.source,
                score * 100.0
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
            println!("{}", "⚠️ No hay documentos cargados. Ejecuta /load primero.".bright_red());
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
