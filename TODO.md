# TODO: Local LLM Offloading MCP

See [EXPERIMENT.md](./EXPERIMENT.md) for experimental investigations and validation tests.

## 📋 Implementation Checklist

### Phase 1: Core MCP Server
- [x] Python FastMCP boilerplate setup (per ARCH.md decision)
- [x] Unsloth endpoint connection test — verified 2026-12-13; auth, models list, and end-to-end completion via `llm_complete` all pass (see NOTES.md)
- [x] Config & secrets policy: `.env` holds secrets only (drop non-secret env overrides); runtime config becomes an untracked local file seeded from a tracked template (`config.local.yaml`, see README)
- [x] Basic `local_complete` tool with tag stripping — verified 2026-12-13; renamed from `query_local_llm`, per-request `thinking?` toggle (off by default), defensive tag stripping + fail-closed empty-output check (see NOTES.md)
- [ ] File path reading and concatenation logic
- [ ] Output writing to disk option

### Phase 2: Targeted Tools
- [ ] `local_summarize(text_or_file_paths, style?, max_length?)`
- [ ] `local_extract(file_path, fields[], output_format?)`  
- [ ] `local_transform(text/file, instruction)`
- [ ] Status/status check endpoint for unsloth health

### Phase 3: Context Optimization
- [ ] Implement chunking strategy for large files (>context limit)
- [ ] Add context window management based on experiment results
- [ ] Configurable max_tokens / temperature per tool call
- [ ] Usage tracking (tokens, duration, success rate)

### Phase 4: Integration & Testing
- [ ] Configure in Kilo Code MCP settings
- [ ] Test with real workflow (grep → identify files → delegate)
- [ ] Verify output quality doesn't degrade vs. main model doing it
- [ ] Document routing rules in AGENTS.md or project README

---

## 🎯 Success Metrics

- **Latency**: Single file delegation completes in <60s for typical use case
- **Quality**: Outputs are review-worthy (main model rarely needs to regenerate)
- **Cost savings**: >80% of routine tasks delegated successfully
- **Stability**: Zero crashes or hangs during normal operation session

---

## 🔗 References

- [NOTES.md](./NOTES.md) - Design philosophy and key takeaways
- [ARCH.md](./ARCH.md) - Architecture overview and setup
- Unsloth docs: https://docs.unsloth.ai/basics/unslothstudio
- OpenAI API reference for compatible endpoints