# Experiments: Local LLM Offloading MCP

Experimental investigations and validation tests for architectural assumptions.

## 1. Context Window Management with Unsloth Studio

**Problem**: The file-aware passthrough approach assumes we can send large context windows to the local model efficiently. However, unsloth may require constant model loading/unloading when changing models or if memory is constrained. This creates latency and potential OOM issues.

> **Note (added per ARCH.md)**: Currently running as single process with 384K context — chunking is NOT needed yet. This experiment becomes relevant only when moving to separate SLM endpoints or resource-constrained setups.

**Questions to Answer:**
- [ ] Does unsloth keep models loaded in VRAM between requests?
- [ ] What's the actual context limit for our target model(s)?
- [ ] Can we stream responses without re-loading the model?
- [ ] How much time does model switching take vs. request overhead?

**Proposed Experiment:**
```bash
# Test 1: Single long request
curl -s http://localhost:8888/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "your-model",
    "prompt": "...very_long_context...",
    "max_tokens": 512
  }'

# Test 2: Multiple sequential requests with different models
# Measure time between first token of each request

# Test 3: Monitor VRAM usage during/after inference
watch -n 0.5 nvidia-smi | grep python &
curl ... # send requests while monitoring

# Test 4: Check if context window persists or resets per request
# Send same large prompt twice, compare tokenization times
```

**Success Criteria:**
- Model stays loaded between requests (no >5s reload time)
- Context window can handle at least one typical file (50KB+) without truncation
- Memory usage stable across multiple requests

---

*Experiments here inform [ARCH.md](./ARCH.md). Findings that become binding architectural decisions should be promoted there.*