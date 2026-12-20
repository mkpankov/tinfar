# TODO: Local LLM Offloading MCP

See [EXPERIMENT.md](./EXPERIMENT.md) for experimental investigations and validation tests.

Entries are task statements only: state what is to be done and tick the box once it is. Do not append verification notes or dates, implementation details, rename/change history, or "see X" cross-references to an entry — that record belongs in NOTES.md, ARCH.md, or the commit message.

## 📋 Implementation Checklist

### Phase 1: Core MCP Server
- [x] Python FastMCP boilerplate setup (per ARCH.md decision)
- [x] Unsloth endpoint connection test
- [x] Config & secrets policy: `.env` holds secrets only (drop non-secret env overrides); runtime config becomes an untracked local file seeded from a tracked template (`config.local.yaml`, see README)
- [x] Basic `local_complete` tool with tag stripping
- [x] File path reading and concatenation logic
- [x] Output writing to disk option

### Phase 2: Integration & Testing (MVP)
- [x] Size guard: reject pre-delegation file reads that exceed the context window
- [x] Health/status endpoint for unsloth
- [x] Rename distribution and executable to tinfar
- [x] Configure in Kilo Code MCP settings
- [x] Test with real workflow (grep → identify files → delegate)
- [x] Make thinking off by default for tool calls
- [ ] Make the timeout configurable per-request
- [ ] Consolidate completion surfaces onto `local_complete`
- [ ] Wire file-path passthrough to MCP: expose `read_and_concatenate(file_paths)` as a tool accepting `file_paths[]`, so delegated calls take file paths instead of inlined content
- [ ] Verify output quality doesn't degrade vs. main model doing it
- [ ] Document routing rules in AGENTS.md or project README

### Phase 3: Targeted Tools
- [ ] `local_summarize(text_or_file_paths, style?, max_length?)`
- [ ] `local_extract(file_path, fields[], output_format?)`
- [ ] `local_transform(text/file, instruction)`

### Phase 4: Context Optimization
- [ ] Implement chunking strategy for large files (>context limit)
- [ ] Add context window management based on experiment results
- [ ] Configurable max_tokens / temperature per tool call
- [ ] Usage tracking (tokens, duration, success rate)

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
