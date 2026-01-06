# MongoDB RAG Ingestion Patterns Reference

> **Purpose:** Reference document for adapting this ingestion pipeline to other repositories.

---

## Pipeline Architecture

```
Documents → [Docling Converter] → [HybridChunker] → [Embedder] → [MongoDB]
```

---

## 1. Document Handling

### Supported Formats
| Category | Extensions |
|----------|------------|
| Text | `.md`, `.txt` |
| Office | `.pdf`, `.docx`, `.pptx`, `.xlsx` |
| Web | `.html`, `.htm` |
| Audio | `.mp3`, `.wav`, `.m4a`, `.flac` |

### Conversion Code
```python
from docling.document_converter import DocumentConverter

converter = DocumentConverter()
result = converter.convert(file_path)

# Outputs:
markdown_content = result.document.export_to_markdown()
docling_doc = result.document  # Pass to HybridChunker
```

### Audio Transcription
```python
from docling.document_converter import DocumentConverter, AudioFormatOption
from docling.datamodel.pipeline_options import AsrPipelineOptions
from docling.datamodel import asr_model_specs
from docling.pipeline.asr_pipeline import AsrPipeline

pipeline_options = AsrPipelineOptions()
pipeline_options.asr_options = asr_model_specs.WHISPER_TURBO

converter = DocumentConverter(
    format_options={
        InputFormat.AUDIO: AudioFormatOption(
            pipeline_cls=AsrPipeline,
            pipeline_options=pipeline_options
        )
    }
)
```

---

## 2. Chunking Strategy

### HybridChunker Setup
```python
from transformers import AutoTokenizer
from docling.chunking import HybridChunker

tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")

chunker = HybridChunker(
    tokenizer=tokenizer,
    max_tokens=512,      # Token limit per chunk
    merge_peers=True     # Merge small adjacent chunks
)

# Usage - MUST pass DoclingDocument, not raw text
chunks = list(chunker.chunk(dl_doc=docling_doc))

# Get contextualized text (includes heading hierarchy)
for chunk in chunks:
    text = chunker.contextualize(chunk)
```

### Why HybridChunker?
- ✅ Token-precise (uses actual tokenizer)
- ✅ Structure-aware (respects sections, tables, paragraphs)
- ✅ Includes context (heading hierarchy in each chunk)
- ✅ No LLM calls (fast and cheap)

### Fallback: Simple Sliding Window
```python
chunk_size = 1000      # chars
chunk_overlap = 200    # chars
# Break at sentence boundaries when possible
```

---

## 3. Embedding Generation

### Configuration
```python
model = "text-embedding-3-small"  # 1536 dimensions
batch_size = 100                   # Process 100 chunks per API call
max_tokens = 8191                  # Model limit
```

### Batch Processing
```python
from openai import AsyncOpenAI

client = AsyncOpenAI(api_key=..., base_url=...)

response = await client.embeddings.create(
    model="text-embedding-3-small",
    input=batch_of_texts  # List[str], up to 100
)

embeddings = [data.embedding for data in response.data]
```

---

## 4. MongoDB Schema

### Documents Collection
```javascript
// Collection: documents
{
  "_id": ObjectId,
  "title": String,              // Extracted from content or filename
  "source": String,             // Relative path to original file
  "content": String,            // Full markdown content
  "metadata": {
    "file_path": String,
    "file_size": Number,
    "word_count": Number,
    "line_count": Number,
    "ingestion_date": String    // ISO format
  },
  "created_at": Date
}
```

### Chunks Collection
```javascript
// Collection: chunks
{
  "_id": ObjectId,
  "document_id": ObjectId,      // FK → documents._id
  "content": String,            // Contextualized chunk text
  "embedding": [Number],        // Array of 1536 floats
  "chunk_index": Number,        // 0-based position in document
  "token_count": Number,
  "metadata": {
    "title": String,
    "source": String,
    "chunk_method": "hybrid",   // or "simple_fallback"
    "total_chunks": Number,
    "has_context": Boolean,
    "embedding_model": String,
    "embedding_generated_at": String
  },
  "created_at": Date
}
```

---

## 5. Document-Chunk Relationship

```
documents (1) ────────< (N) chunks
    │                      │
    └── _id ◄───────── document_id
```

### Insert Pattern
```python
# 1. Insert document
doc_result = await documents_collection.insert_one({
    "title": title,
    "source": source,
    "content": content,
    "metadata": metadata,
    "created_at": datetime.now()
})
document_id = doc_result.inserted_id

# 2. Insert chunks with reference
chunk_dicts = [{
    "document_id": document_id,  # Link to parent
    "content": chunk.content,
    "embedding": chunk.embedding,  # List[float], NOT string!
    "chunk_index": i,
    "metadata": {...},
    "token_count": chunk.token_count,
    "created_at": datetime.now()
} for i, chunk in enumerate(chunks)]

await chunks_collection.insert_many(chunk_dicts, ordered=False)
```

### Lookup Pattern (Search)
```javascript
{
  "$lookup": {
    "from": "documents",
    "localField": "document_id",
    "foreignField": "_id",
    "as": "document_info"
  }
},
{ "$unwind": "$document_info" }
```

---

## 6. Required MongoDB Atlas Indexes

### Vector Search Index
```json
{
  "name": "vector_index",
  "definition": {
    "fields": [{
      "type": "vector",
      "path": "embedding",
      "numDimensions": 1536,
      "similarity": "cosine"
    }]
  }
}
```

### Text Search Index
```json
{
  "name": "text_index",
  "definition": {
    "mappings": {
      "dynamic": false,
      "fields": {
        "content": { "type": "string" }
      }
    }
  }
}
```

---

## 7. Search Patterns

### Semantic Search (Vector)
```javascript
{
  "$vectorSearch": {
    "index": "vector_index",
    "queryVector": [...],  // 1536 floats
    "path": "embedding",
    "numCandidates": 100,
    "limit": 10
  }
}
```

### Text Search (Keyword)
```javascript
{
  "$search": {
    "index": "text_index",
    "text": {
      "query": "search terms",
      "path": "content",
      "fuzzy": { "maxEdits": 2, "prefixLength": 3 }
    }
  }
}
```

### Hybrid Search (RRF Fusion)
```python
# Run both searches concurrently
semantic_results, text_results = await asyncio.gather(
    semantic_search(query),
    text_search(query)
)

# Reciprocal Rank Fusion
k = 60  # Standard constant
for rank, result in enumerate(results):
    rrf_score = 1.0 / (k + rank)
    scores[result.id] += rrf_score

# Sort by combined score
```

---

## 8. Key Dependencies

```toml
# pyproject.toml
docling = "^2.0"
docling-core = "^2.0"
transformers = "^4.40"
openai = "^1.0"
pymongo = "^4.6"
pydantic-settings = "^2.0"
```

---

## 9. Adaptation Checklist

When adapting to a new repository:

- [ ] Update MongoDB connection settings
- [ ] Adjust `max_tokens` if using different embedding model
- [ ] Modify supported file patterns if needed
- [ ] Update collection names in settings
- [ ] Create vector and text indexes in Atlas UI
- [ ] Verify embedding dimensions match index config
