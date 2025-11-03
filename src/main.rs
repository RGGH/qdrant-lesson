use anyhow::Result;
use fastembed::{EmbeddingModel, InitOptions, TextEmbedding};
use indicatif::{ProgressBar, ProgressStyle};
use qdrant_client::qdrant::{
    CreateCollectionBuilder, Distance, HnswConfigDiffBuilder, OptimizersConfigDiffBuilder,
    PointStruct, SearchParamsBuilder, SearchPointsBuilder, StrictModeConfigBuilder,
    VectorParamsBuilder, UpdateCollectionBuilder, UpsertPointsBuilder,
    CreateFieldIndexCollectionBuilder, TextIndexParamsBuilder, TokenizerType, FieldType,
    Filter, Condition, Match,
};
use qdrant_client::Qdrant;
use serde::Deserialize;
use std::collections::HashMap;
use std::time::Instant;

const COLLECTION_NAME: &str = "dbpedia_100k_rust";
const BATCH_SIZE: usize = 640; // 64 * 10
const BENCHMARK_RUNS: usize = 25;

// matches the dataset
#[derive(Debug, Deserialize, serde::Serialize)]
struct DatasetEntry {
    #[serde(rename = "_id")]
    id: String,
    title: String,
    text: String,
}

#[tokio::main]
async fn main() -> Result<()> {
    println!("=== HNSW Performance Tuning Demo (Rust + FastEmbed + Docker Qdrant) ===\n");

    // Step 1: Connect to local Docker Qdrant
    println!("Step 1: Connecting to local Qdrant...");
    let client = Qdrant::from_url("http://localhost:6334").build()?;
    
    // Verify connection
    match client.health_check().await {
        Ok(_) => println!("✓ Connected to Qdrant successfully!\n"),
        Err(e) => {
            eprintln!("✗ Connection failed: {}", e);
            eprintln!("Make sure Docker Qdrant is running:");
            eprintln!("  docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant");
            return Err(e.into());
        }
    }

    // Step 2: Initialize FastEmbed with BGE-M3
    println!("Step 2: Loading BGE-M3 embedding model...");
    let mut model = TextEmbedding::try_new(
        InitOptions::new(EmbeddingModel::BGESmallENV15)
            .with_show_download_progress(true)
    )?;
    println!("✓ Model loaded successfully!\n");

    // Step 3: Load the DBpedia dataset
    println!("Step 3: Loading DBpedia 100K dataset from Hugging Face...");
    let dataset = load_dataset().await?;
    println!("✓ Dataset loaded: {} articles\n", dataset.len());

    // Step 4: Strategic Collection Creation (m=0 for bulk upload)
    println!("Step 4: Creating collection with optimized settings (m=0)...");
    
    // Delete if exists
    let _ = client.delete_collection(COLLECTION_NAME).await;
    
    // Create with m=0 for fast bulk upload
    client.create_collection(
        CreateCollectionBuilder::new(COLLECTION_NAME)
            .vectors_config(VectorParamsBuilder::new(384, Distance::Cosine)) // BGE-Small = 384 dims
            .hnsw_config(HnswConfigDiffBuilder::default()
                .m(0) // Skip HNSW links during upload
                .ef_construct(100)
                .full_scan_threshold(10))
            .optimizers_config(OptimizersConfigDiffBuilder::default()
                .indexing_threshold(10))
            .strict_mode_config(StrictModeConfigBuilder::default()
                .enabled(false))
    ).await?;
    
    println!("✓ Collection created successfully!\n");

    // Step 5: Bulk Upload with Rich Payloads
    println!("Step 5: Generating embeddings and uploading {} points...", dataset.len());
    let upload_start = Instant::now();
    
    let pb = ProgressBar::new(dataset.len() as u64);
    pb.set_style(ProgressStyle::default_bar()
        .template("[{elapsed_precise}] {bar:40.cyan/blue} {pos}/{len} {msg}")
        .unwrap());

    for (batch_idx, chunk) in dataset.chunks(BATCH_SIZE).enumerate() {
        let texts: Vec<String> = chunk.iter().map(|e| e.text.clone()).collect();
        let embeddings = model.embed(texts, None)?;
        
        let mut points = Vec::new();
        for (i, (entry, embedding)) in chunk.iter().zip(embeddings.iter()).enumerate() {
            let point_id = (batch_idx * BATCH_SIZE + i) as u64;
            let has_numbers = entry.text.chars().any(|c| c.is_numeric());
            
            let mut payload = HashMap::new();
            payload.insert("text".to_string(), entry.text.clone().into());
            payload.insert("title".to_string(), entry.title.clone().into());
            payload.insert("_id".to_string(), entry.id.clone().into());
            payload.insert("length".to_string(), (entry.text.len() as i64).into());
            payload.insert("has_numbers".to_string(), has_numbers.into());
            
            points.push(PointStruct::new(point_id, embedding.clone(), payload));
        }
        
        client.upsert_points(
            UpsertPointsBuilder::new(COLLECTION_NAME, points)
        ).await?;
        pb.inc(chunk.len() as u64);
    }
    
    pb.finish_with_message("Upload complete!");
    let upload_time = upload_start.elapsed();
    println!("✓ Uploaded {} points in {:.2}s\n", dataset.len(), upload_time.as_secs_f64());

    // Step 6: Enable HNSW Indexing
    println!("Step 6: Enabling HNSW indexing (m=0 → m=16)...");
    client.update_collection(
        UpdateCollectionBuilder::new(COLLECTION_NAME)
            .hnsw_config(HnswConfigDiffBuilder::default().m(16))
    ).await?;
    println!("✓ HNSW indexing enabled with m=16\n");

    // Step 7: Create Query Embedding
    println!("Step 7: Generating query embedding...");
    let test_query = "artificial intelligence";
    let query_embedding = model.embed(vec![test_query.to_string()], None)?[0].clone();
    println!("✓ Generated embedding for: '{}' ({} dims)\n", test_query, query_embedding.len());

    // Step 8: Baseline Performance Testing
    println!("Step 8: Running baseline performance test ({} runs)...", BENCHMARK_RUNS);
    
    // Warmup
    let _ = client.search_points(
        SearchPointsBuilder::new(COLLECTION_NAME, query_embedding.clone(), 1)
    ).await?;
    
    let mut search_times = Vec::new();

    for _ in 0..BENCHMARK_RUNS {
        let start = Instant::now();
        let response = client.search_points(
            SearchPointsBuilder::new(COLLECTION_NAME, query_embedding.clone(), 10)
        ).await?;
        search_times.push(start.elapsed().as_secs_f64() * 1000.0);
        
        if search_times.len() == 1 {
            // Show top result on first run
            if let Some(point) = response.result.first() {
                if let Some(title) = point.payload.get("title") {
                    println!("  Top result: '{}' (score: {:.4})", title, point.score);
                }
            }
        }
    }
    
    let baseline_time: f64 = search_times.iter().sum::<f64>() / search_times.len() as f64;
    println!("✓ Average search time: {:.2}ms\n", baseline_time);

    // Step 9: Filtering Without Payload Indexes
    println!("Step 9: Testing filtering WITHOUT payload indexes...");
    
    client.update_collection(
        UpdateCollectionBuilder::new(COLLECTION_NAME)
            .strict_mode_config(StrictModeConfigBuilder::default()
                .unindexed_filtering_retrieve(true))
    ).await?;
    
    let text_filter = Filter {
        must: vec![Condition {
            condition_one_of: Some(
                qdrant_client::qdrant::condition::ConditionOneOf::Field(
                    qdrant_client::qdrant::FieldCondition {
                        key: "text".to_string(),
                        r#match: Some(Match {
                            match_value: Some(
                                qdrant_client::qdrant::r#match::MatchValue::Text(
                                    "data".to_string()
                                )
                            )
                        }),
                        ..Default::default()
                    }
                )
            )
        }],
        ..Default::default()
    };
    
    // Warmup
    let _ = client.search_points(
        SearchPointsBuilder::new(COLLECTION_NAME, query_embedding.clone(), 1)
    ).await?;
    
    let mut unindexed_times = Vec::new();
    for _ in 0..BENCHMARK_RUNS {
        let start = Instant::now();
        let _ = client.search_points(
            SearchPointsBuilder::new(COLLECTION_NAME, query_embedding.clone(), 10)
                .filter(text_filter.clone())
                .params(SearchParamsBuilder::default().hnsw_ef(100))
        ).await?;
        unindexed_times.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    
    let unindexed_time: f64 = unindexed_times.iter().sum::<f64>() / unindexed_times.len() as f64;
    println!("✓ Filtered search (WITHOUT index): {:.2}ms", unindexed_time);
    println!("  Overhead vs baseline: +{:.2}ms\n", unindexed_time - baseline_time);

    // Step 10: Create Payload Indexes
    println!("Step 10: Creating payload index for 'text' field...");
    
    client.create_field_index(
        CreateFieldIndexCollectionBuilder::new(
            COLLECTION_NAME, 
            "text",
            FieldType::Text
        ).field_index_params(
            TextIndexParamsBuilder::new(TokenizerType::Word)
        ).wait(true)
    ).await?;
    
    client.update_collection(
        UpdateCollectionBuilder::new(COLLECTION_NAME)
            .hnsw_config(HnswConfigDiffBuilder::default().ef_construct(101))
    ).await?;
    
    client.update_collection(
        UpdateCollectionBuilder::new(COLLECTION_NAME)
            .strict_mode_config(StrictModeConfigBuilder::default()
                .unindexed_filtering_retrieve(false))
    ).await?;
    
    println!("✓ Payload index created\n");

    // Step 11: Filtering With Payload Indexes
    println!("Step 11: Testing filtering WITH payload indexes...");
    
    // Warmup
    let _ = client.search_points(
        SearchPointsBuilder::new(COLLECTION_NAME, query_embedding.clone(), 1)
    ).await?;
    
    let mut indexed_times = Vec::new();
    for _ in 0..BENCHMARK_RUNS {
        let start = Instant::now();
        let _ = client.search_points(
            SearchPointsBuilder::new(COLLECTION_NAME, query_embedding.clone(), 10)
                .filter(text_filter.clone())
                .params(SearchParamsBuilder::default().hnsw_ef(100))
        ).await?;
        indexed_times.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    
    let indexed_time: f64 = indexed_times.iter().sum::<f64>() / indexed_times.len() as f64;
    println!("✓ Filtered search (WITH index): {:.2}ms", indexed_time);
    println!("  Overhead vs baseline: +{:.2}ms\n", indexed_time - baseline_time);

    // Performance Analysis
    println!("\n{}", "=".repeat(60));
    println!("FINAL PERFORMANCE SUMMARY");
    println!("{}", "=".repeat(60));
    println!("Baseline search (HNSW m=16):     {:.2}ms", baseline_time);
    println!("Filtering WITHOUT index:         {:.2}ms", unindexed_time);
    println!("Filtering WITH index:            {:.2}ms", indexed_time);
    println!();
    println!("Performance improvements:");
    println!("   • Index speedup:                {:.1}x faster", unindexed_time / indexed_time);
    println!("   • Filter overhead (no index):   +{:.2}ms", unindexed_time - baseline_time);
    println!("   • Filter overhead (with index): +{:.2}ms", indexed_time - baseline_time);
    println!();
    println!("Key insights:");
    println!("   • HNSW (m=16) enables fast vector search");
    println!("   • Payload indexes dramatically improve filtering");
    println!("   • Upload strategy (m=0→m=16) optimizes ingestion");
    println!("   • BGE-Small-EN (384 dims) is lightweight and fast");
    println!("{}", "=".repeat(60));

    Ok(())
}

async fn load_dataset() -> Result<Vec<DatasetEntry>> {
    // Since the parquet download is tricky, let's use a simpler approach:
    // Download smaller chunks via API and save to local cache for reuse
    const CACHE_FILE: &str = "dbpedia_100k_cache.json";
    
    // Try to load from cache first
    if std::path::Path::new(CACHE_FILE).exists() {
        println!("  Loading dataset from cache file: {}", CACHE_FILE);
        let file_content = std::fs::read_to_string(CACHE_FILE)?;
        let dataset: Vec<DatasetEntry> = serde_json::from_str(&file_content)?;
        println!("  ✓ Loaded {} articles from cache", dataset.len());
        return Ok(dataset);
    }
    
    // Otherwise, download via API
    const ROWS_PER_REQUEST: usize = 100;
    const TARGET_ROWS: usize = 100_000;
    
    let mut dataset = Vec::new();
    
    println!("  Downloading dataset from Hugging Face API...");
    println!("  (First time only - will be cached for future runs)");
    let pb = ProgressBar::new(TARGET_ROWS as u64);
    pb.set_style(ProgressStyle::default_bar()
        .template("  [{bar:40.green/white}] {pos}/{len} rows")
        .unwrap());
    
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .user_agent("rust-qdrant-demo/1.0")
        .build()?;
    
    for offset in (0..TARGET_ROWS).step_by(ROWS_PER_REQUEST) {
        let url = format!(
            "https://datasets-server.huggingface.co/rows?dataset=Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-100K&config=default&split=train&offset={}&length={}",
            offset, ROWS_PER_REQUEST
        );
        
        // Retry logic with exponential backoff
        let mut retries = 5;
        let mut wait_time = 3;
        
        let response = loop {
            match client.get(&url).send().await {
                Ok(resp) => {
                    if resp.status().is_success() {
                        break resp;
                    } else if resp.status() == 429 && retries > 0 {
                        // Rate limited - wait longer
                        pb.suspend(|| {
                            println!("  Rate limited, waiting {}s before retry...", wait_time);
                        });
                        tokio::time::sleep(tokio::time::Duration::from_secs(wait_time)).await;
                        retries -= 1;
                        wait_time *= 2; // Exponential backoff
                        continue;
                    } else if retries > 0 {
                        retries -= 1;
                        tokio::time::sleep(tokio::time::Duration::from_secs(2)).await;
                        continue;
                    } else {
                        return Err(anyhow::anyhow!("Failed after retries: HTTP {}", resp.status()));
                    }
                }
                Err(e) if retries > 0 => {
                    retries -= 1;
                    tokio::time::sleep(tokio::time::Duration::from_secs(2)).await;
                    continue;
                }
                Err(e) => return Err(e.into()),
            }
        };
        
        let text = response.text().await?;
        
        let json: serde_json::Value = match serde_json::from_str(&text) {
            Ok(j) => j,
            Err(e) => {
                pb.suspend(|| {
                    eprintln!("JSON parse error at offset {}: {}", offset, e);
                    eprintln!("Response preview: {}", &text[..text.len().min(200)]);
                });
                return Err(anyhow::anyhow!("JSON parse error: {}", e));
            }
        };
        
        let rows = json["rows"].as_array()
            .ok_or_else(|| anyhow::anyhow!("Invalid dataset format"))?;
        
        if rows.is_empty() {
            break;
        }
        
        for row in rows {
            let row_data = &row["row"];
            dataset.push(DatasetEntry {
                id: row_data["_id"].as_str().unwrap_or("").to_string(),
                title: row_data["title"].as_str().unwrap_or("").to_string(),
                text: row_data["text"].as_str().unwrap_or("").to_string(),
            });
        }
        
        pb.inc(rows.len() as u64);
        
        // Slower requests to respect rate limits
        tokio::time::sleep(tokio::time::Duration::from_millis(1500)).await;
    }
    
    pb.finish_with_message("done!");
    
    // Save to cache for future runs
    println!("  Saving dataset to cache file: {}", CACHE_FILE);
    let json_content = serde_json::to_string(&dataset)?;
    std::fs::write(CACHE_FILE, json_content)?;
    
    println!("  ✓ Loaded {} articles", dataset.len());
    Ok(dataset)
}
