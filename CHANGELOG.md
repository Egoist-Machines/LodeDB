# Changelog

All notable changes to LodeDB are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Read-only lexical and hybrid queries build BM25 from bounded per-document
  `.tvlex` parsing with an interned vocabulary and compact postings, avoiding
  the full parsed token tree. Readers retain only the MaxScore serving snapshot
  and its id mappings; writable handles keep incremental BM25 updates. A WAL
  refresh invalidates the reader's snapshot before replay.

## [2.3.2] - 2026-11-20

### Changed

- The ONNX embedding backend shrinks the CPU arena after multi-row runs, so a
  document batch hands its working set back when it finishes instead of
  holding it for the life of the session. One 32 x 256-token MiniLM batch
  used to leave about 525 MiB mapped; process anonymous memory now settles
  near 133 MiB. Single-row runs (query embeds) keep the warm arena, so
  concurrent query throughput is unchanged. Sessions without a CPU arena get
  no shrink option.
- CI and release builds move from `macos-14` to `macos-15`, and the C ABI
  smoke test finds the ffi library under Cargo 1.100's per-unit build
  directories.

## [2.3.1] - 2026-10-18

### Changed

- Read-only open and the first search use far less memory: a read-only open
  primes the refresh cache so the usual open-then-refresh sequence no longer
  loads every index twice, BM25 and metadata field indexes are built on first
  use instead of at open, a read-only open keeps the `.tvlex` text unparsed
  until the tokens are needed, loaded documents move into the index instead of
  being cloned, and the canonical JSON checksum is streamed instead of rendered
  per node. On a 10k-document 384-dim store, open plus first vector search
  peaks at 53 MiB instead of 191 MiB and the first refresh after open drops
  from about 190 ms to 0.3 ms.
- Mutations no longer build an absent BM25 or field index; the next query
  builds it from the updated documents.
- BM25 units are derived from each document's chunk records by one helper for
  both the lazy build and incremental updates. A document with no token lists
  no longer enters BM25 as zero-token units on reload, so document counts on
  reopen match the writing session, and a text update on a multi-chunk text
  document indexes under its chunk ids so its lexical hits resolve.
- turbovec: the rotation matrix QR runs single-threaded up to 768 dims and
  with a fixed split degree above that, searches of up to four queries stay on
  the calling thread, and the Lloyd-Max centroids for common dims come from a
  table checked bit for bit against the iteration.
- CI runs the vendored turbovec test suite on Linux, macOS and Windows.

## [2.3.0] - 2026-09-04

### Added

- Batched sealed-store transport: `CloudClient` gains
  `store_unseal_challenge_many` and `unseal_stores_many` for the
  `POST /v1/orgs/{org}/environments/{environment}/stores/unseal-many/challenge`
  and `POST /v1/orgs/{org}/environments/{environment}/stores/unseal-many`
  control-plane routes.

## [2.2.0] - 2026-08-12

### Added

- Cloud image verbs for plane-embedded clip stores (#123): `CloudStore`
  gains `add_image`, `add_images`, and `search_by_image`, riding dedicated
  data-plane routes (`stores/images`, `stores/search-image`) the plane
  gates per store preset. The plane embeds via its provisioned image
  encoder and never retains the pixels; the client caps one image at
  20 MB before the wire. Cross-modal text-to-image queries need no new
  verb: `search(text)` on a clip store embeds plane-side.

### Fixed

- The cloud CLI's `--preset` help no longer advertises `e5-small` (never a
  plane preset) and now names the `org:<name>` registry form.

## [2.1.0] - 2026-08-06

### Changed

- Metadata filter resolution plans over field-index cardinalities instead
  of materialising every result as a document-id set (#120). Unselective
  and complement-shaped clauses (the `{"$or": [{"expires": {"$exists":
  false}}, {"expires": {"$gt": "<now>"}}]}` expiry idiom hits both) stay
  per-document predicates with bounded failing-side refinement, id-bounded
  queries check only the requested ids, and `list_documents` pages with
  the predicate inline. Rescored deferrals pool the first-stage passing
  prefix and deepen until the pool fills, keeping parity with a
  materialised allowlist of the passing documents. On a 100k-doc 384-d
  store the expiry idiom drops from 37.6 ms to 0.64 ms per filtered
  search (13.2 ms to 0.14 ms id-bounded, 14.3 ms to 0.06 ms for a 25-doc
  list) with unchanged filter semantics, validation errors, ordering, and
  `total_considered`.

## [2.0.10] - 2026-08-05

### Added

- Managed-pull C ABI: `lodedb-ffi` exposes `managed_plan`,
  `managed_pull_requirements`, `managed_materialize`, and
  `managed_record_base` as JSON verbs, and the Swift package gains
  `LodeReplica`, so an app can pull a committed generation doing only
  HTTP and file staging while manifest interpretation, hashing,
  verify-on-pull, and materialization stay in the one Rust
  implementation of the commit format (#118). Sync conflicts and
  pending WALs surface as `LODE_PLAN_STALE` with the classification in
  structured JSON; a text-excluding plan refuses text-bearing graph
  topologies exactly like the Python push wrapper.
- `lodedb-cloud-core` gains a default-on `object-store` feature;
  building with `--no-default-features` keeps staging, verification,
  materialization, and sync classification while dropping the S3/HTTP
  transport stack, so device binaries linking the FFI carry no
  reqwest, rustls, ring, or tokio.

### Changed

- The native C ABI version advances to 8 for the new exports; the
  header macro, Swift expectation, and Python extension pin move in
  lockstep.

## [2.0.9] - 2026-08-04

### Fixed

- `CloudStore.get_texts` completes its by-id exactness pass and the 403
  text-only fallback through a private single-id read instead of the
  overridable `get` (#116). A subclass that implements `get` in terms of
  `get_texts` recursed unboundedly on the first missing id, one browse
  round trip per cycle, until `RecursionError`; such subclasses now
  terminate with a bounded number of transport calls. Public behavior is
  unchanged.

## [2.0.8] - 2026-08-04

### Changed

- The cloud client's serving verbs (search, search-many, document add,
  remove, browse, recall, context-block, stored text reads, write status,
  serving stats, memory delete) moved from `/v1/...` to `/v1/data/...`,
  the data-plane prefix the hosted ingress routes to its dedicated query
  tier. Requires a server that mounts `/v1/data`; servers keep the old
  `/v1` paths as an alias, so older clients are unaffected. Control-plane
  calls (auth, tokens, tenancy, push/pull, lifecycle) are unchanged.

## [2.0.7] - 2026-08-03

### Fixed

- `TransferPolicy::redact_body` no longer inserts `tvtext`/`tvlex` null keys
  into bodies that never carried them (#114). Engine-authored vector bodies
  always write both keys, so their redacted identity is unchanged; a
  sidecar-only LodeGraph body now redacts to a byte-identical copy of itself,
  so a default (redacted) `managed_push` right after a `managed_pull` of an
  unchanged graph store publishes nothing instead of republishing once with a
  drifted identity.
- Cloud sync recognises heads published by older null-inserting clients as
  converged. Classification, the push no-republish decision, status
  reporting, and the Python client accept either redacted representation of
  the same fully redacted body, so a fresh checkout of such a store syncs
  instead of failing closed with an unknown classification. The legacy
  identity is a comparison-time candidate only: new identities, published
  bodies, and sidecar formats are unchanged, and a compatibility no-op
  records the actual remote head as the sidecar base.

## [2.0.6] - 2026-08-02

### Fixed

- Managed pull and sync can now MATERIALISE a LodeGraph store, not just
  classify it (#112). Production graph bodies are sidecar-only (the topology
  sub-manifest plus scalar fields, no `json` state-journal base), and 2.0.5's
  restore path still demanded a state journal, so `managed_pull` of a graph
  store failed closed with `CorruptStore`. Restores now recognise a graph
  body: the acceptance check judges the transferred topology through the
  graph engine's own read-only verify (SQLite `quick_check` plus the
  `episodes` table; the vector engine's state-journal open never runs), and
  the engine-facing `topology.sqlite3` copy is materialised from the
  content-addressed artifact as a real byte copy, atomically, before the
  pointer swap. A checksum-consistent blob that is not a healthy topology
  still fails the pull with the destination untouched.

## [2.0.5] - 2026-08-01

### Added

- The cloud transfer client and the native generation inventory know the two
  LodeGraph topology sidecar keys, matching OreCloud's graph custody contract:
  `gtopo` (a content-free episode-anchor topology) classifies as the
  non-payload `graph` wire kind, and `gtopotext` (a topology embedding user
  text) classifies as `text` and obeys the same read gates as a vector
  store's stored text. Their sub-manifests carry the topology's real on-disk
  file name (`topology.sqlite3`), validated as a safe single path component
  instead of the `g<epoch>` derivation journaled stores use, while the local
  transfer layout addresses the artifact by content so successive topologies
  never collide with the immutable-artifact rule; the two keys are mutually
  exclusive within one body, and genuinely unknown store keys still fail
  closed. A text-bearing topology cannot be redacted (its text lives inside
  the single SQLite artifact), so a transfer that has not opted into text
  refuses it with the opt-in named instead of shipping user text under the
  redacted-by-default posture. This makes client-side push, pull, status,
  and verify of a graph store possible.

### Fixed

- The cloud client retries the 409s OreCloud codes as deliberately retryable,
  bounded with short backoff, instead of surfacing them as terminal.
  A write refused with `segment_object_missing` (the uploaded segment left
  object storage before registration acknowledged it) is re-sent whole, which
  re-uploads the segment bytes and re-registers under the same idempotency
  key; store creation refused with `empty_head_artifact_missing` re-runs the
  whole creation, challenge fetch and sealing included for encrypted stores.
  Every other 409 still surfaces on the first answer.

## [2.0.4] - 2026-07-30

### Fixed

- The ONNX embedding runtime pins its session thread pool when the process's
  CPU allotment is constrained. When a scheduler affinity mask or a cgroup v2
  CPU quota gives the process fewer CPUs than the machine's core count (a
  container with a CPU limit), the session is created with explicit
  `SessionOptions`: the intra-op pool matches the allotment, inter-op threading
  is off, and intra-op workers yield instead of spin-waiting. Previously the
  runtime defaults sized the pool from the machine's visible cores there and
  CPU throttling inflated embed latency by two orders of magnitude.
  Unconstrained hosts keep ONNX Runtime's own defaults.
- `lodedb cloud` commands print classified `error:` lines for transport
  failures instead of a traceback: connection failures and interrupted reads
  are retryable (exit code 6), a write whose response was lost reports an
  unknown outcome to verify before retrying (exit code 1), and a malformed
  control-plane host is a usage error (exit code 2).

### Added

- `embedding_threads` on `LodeDB(...)`, `build_local_embedding_backend(...)`,
  and `lodedb mcp --embedding-threads` (envvar `LODEDB_EMBEDDING_THREADS`)
  pins the ONNX Runtime intra-op thread pool explicitly; `None` (the default)
  pins only on a constrained allotment as above.
- Sealed cloud stores now expose relayed unseal verbs. `Client.unseal_challenge(...)`
  returns the single-use HPKE challenge, and `Client.unseal_store_sealed(...)`
  submits a sealed material response so the relaying process never handles
  plaintext material. `lodedb.cloud.seal_material` is the public holder-side
  sealing helper. The CLI also adds `lodedb cloud store rotate` for
  live-grant key rotation.

## [2.0.3] - 2026-07-27

### Added

- New `e5-small` local preset: `intfloat/multilingual-e5-small` (384-dim, mean
  pooling, 4-bit TurboVec) with the model's asymmetric `query: ` / `passage: `
  retrieval prefixes applied internally. First multilingual text preset; it
  shares the 384-dim index shape with `minilm`, and the Hub repo ships a
  prebuilt ONNX export, so the default ONNX runtime needs no Optimum export
  step.

## [2.0.2] - 2026-07-24

### Added

- Added explicit stored-vector reads. Python and Rust expose
  `get_vectors(ids)`, and Swift exposes `getVectors(_:)`. A document id expands to
  its current chunks, while a chunk id selects one row. Results are f32
  reconstructions in the original embedding coordinate space.
- Stored-vector reads remain separate from payload-free document listings and
  search hits. Embeddings can encode source information, so callers must protect
  returned vectors like document data. They are never included in telemetry.

### Changed

- The native core ABI is version 7 to cover explicit stored-vector reads.

## [2.0.1] - 2026-07-24

### Added

- `lodedb-graph` now exposes strict current reads and full bi-temporal reads.
  `AsOf::NowValid` rejects future-dated facts and checks both clocks.
  `AsOf::AtKnown` selects event time and transaction time independently. Python
  accepts `as_of="now_valid"` and `as_of=(valid_at_ms, known_at_ms)`. Swift adds
  `GraphAsOf.nowValid` and `GraphAsOf.atKnown(validAt:knownAt:)`.
- Episode enumeration, facts-by-episode lookup, and episode rollback are public in
  Rust, Python, and Swift. Removing an episode deletes facts it originated and
  detaches non-primary support from facts that remain.
- `add_episode` and `add_fact` accept optional caller-stable ids. An identical
  retry is a no-op, while reuse with a different payload fails closed.
- Semantic entity, fact, resolution, and subgraph queries accept property
  predicates that run inside the index before candidate generation and ranking.
  Subgraph traversal applies the same predicate before each expansion frontier.
- Entity property changes now create independent lineage records with event time,
  transaction time, and optional source episode ids. Python exposes
  `entity_property_history`; Swift exposes `entityPropertyHistory`.
- The Graphiti-compatible RRF, MMR, node-distance, and episode-mentions rerankers
  are now exposed in Python. `search_subgraph` can seed from semantic facts or
  from both entities and facts.

### Changed

- `AsOf::Now` keeps the Graphiti-compatible current-view behavior for backward
  compatibility. It requires open `invalid_at` and `expired_at` values but does
  not check `valid_at <= now`. Use the new strict frame for "true now" reads.
- The native core ABI is version 6 to cover the added graph episode and property
  lineage verbs.
- Existing graph semantic indexes rebuild once on open to add the temporal and
  property metadata required by strict and predicate-scoped reads.

## [2.0.0] - 2026-07-23

### Added

- **`lodedb-graph`: a bi-temporal knowledge graph, the temporal successor to
  `lodedb.graph.KnowledgeGraph`.** A new native crate (`crates/lodedb-graph`) over
  `lodedb-core` that keeps the two-store architecture (an authoritative SQLite topology
  store plus a rebuildable LodeDB semantic index) and adds Graphiti-style bi-temporality:
  every fact carries event time (`valid_at`/`invalid_at`) and transaction time
  (`created_at`/`expired_at`), contradictions **invalidate** rather than delete, and every
  read takes an `as_of` frame (current, as of an instant, or full history). It models
  episodes, entities, and facts with provenance, with deterministic k-hop traversal, hybrid
  semantic entry points, and the Graphiti rerankers (RRF, MMR, node-distance,
  episode-mentions) ported as pure functions. It is the storage-and-query half of Graphiti,
  with no LLM extraction, resolution, or contradiction detection; `add_fact` is the analogue
  of Graphiti's `add_triplet`. Exposed to Python as `lodedb.graph.TemporalKnowledgeGraph`
  (the `lodedb._turbovec.graph` submodule), driven by a caller-supplied embedder or
  precomputed vectors, and to Swift as `LodeGraph`, which embeds on device and drives the
  same engine over the C ABI. See [`docs/temporal-graph.md`](docs/temporal-graph.md).

- **`add_fact_vec` and an `index_text` opt-out on the graph bindings.** `add_fact_vec`
  indexes a fact from a precomputed vector, so a graph opened without an embedder can still
  populate its semantic index (previously that path silently cleared the fact's document).
  `index_text=False` keeps a graph's semantic index vector-only, and the flag now reaches
  the Python constructor, the FFI open request, and `LodeGraph`.

- **First-party managed cloud, the `[cloud]` extra.** `lodedb.cloud` ships in this package:
  `Client` (one credential, one bound org/environment, per-user store handles),
  `connect`/`CloudStore` (one end user's store over HTTPS, duck-typing the local verb
  surface), the transfer verbs (`push`/`pull`/`sync`/`status`/`verify`/`keys`) on a native
  transfer core bundled into the extension as `lodedb._turbovec.cloud`, and the full `lodedb
  cloud` CLI (login, tokens, store/environment/org management, transfer, agent scaffolding).
  The transfer core is the new `crates/lodedb-cloud-core`, one commit-format implementation
  shared with the engine; it also reads the 1.3.2 `tvvf` rescore sidecar so rescore stores
  transfer completely. The extra installs only the client's dependencies (`httpx`,
  `pynacl`), and everything cloud resolves lazily, so a plain `import lodedb` stays
  network-free (guarded by `tests/test_import_boundary.py`). There is no separate cloud
  package.

- **`LodeDB.cloud("user-42")` opens a managed-cloud store through the same class as a local
  path**, joining the `open_readonly`/`open_vector_store` alternate-constructor family. A
  bare store id resolves its org/environment from the credential (`token=`, `ORECLOUD_TOKEN`,
  or `lodedb cloud login`); the `"org/environment/store"` triple and full `orecloud://` URLs
  work too. The call returns the cloud store handle with the same `add`/`search`/`get`/`remove`
  verbs over HTTPS. For config-driven code the plain constructor also dispatches the explicit
  URL form, `LodeDB("orecloud://org/environment/store")`, through the same funnel. Local-only
  construction options (`model=`, `read_only=`, and the rest) are rejected on cloud targets
  with a targeted error, and a cloud target without the `[cloud]` extra's dependencies raises
  the install hint.

- **The cloud client and CLI default to the hosted control plane**
  (`https://api.egoistmachines.com`), so `lodedb cloud login` needs no flags and
  `Client(token=...)` or `ORECLOUD_TOKEN` alone is enough for CI. `--host`/`ORECLOUD_HOST`
  remain the override for staging and self-hosted control planes; a host override without a
  matching token still fails closed.

- **The cloud handle reaches migration parity with the local handle.** `list_documents`
  enumerates a store in local-record shape (`{id, metadata, chunk_count}`) with the same
  filter grammar and `after`/`limit` keyset cursor, walking the match set in pages under
  keyword-only `max_documents`/`timeout` bounds. `get_texts` rides a batched by-id fetch (one
  request per hundred ids), `browse` honors read-your-writes (it sends the session's write
  floor and briefly retries a 425 so an enumeration sees its own writes) and gains by-id and
  most-recent-first paging, `add`/`add_vectors` coerce int/float/bool metadata through the
  local handle's own rules before the wire, and `delete_store(erase=True)` requests the
  control plane's data-subject erasure. Read retries honor the response's `Retry-After`
  within the visibility budget.

- **Sealed (client-encrypted) cloud stores, the `[cloud-sealed]` extra.**
  `Client.create_store(encrypted=True, key_material=...)` HPKE-seals a caller-held 32-byte
  wrapping key to the plane's creation recipient; `unseal_store`, `reseal_store`, and
  `rotate_store_key` drive the grant lifecycle over a challenge-nonce contract. The CLI gains
  `store unseal`, `store reseal`, and `create --encrypted` (env-sourced or generated key
  material) with a 423 hint. The `cryptography` dependency arrives only with `[cloud-sealed]`
  and is imported only while sealing, so the import boundary still forbids it on a plain
  `import lodedb`.

- **A `discard_at_exit=True` handle flag.** The pre-exit teardown hook persists every open
  writable handle by default; `LodeDB(discard_at_exit=True)` routes a handle to `discard()`
  at exit instead, so a serving tier applying provisional records over a pushed snapshot never
  publishes them on a process exit. An explicit `close()` still persists.

### Changed

- **Read-only opens are lazy and validated.** A read-only open with a committed `.tvim` no
  longer reconstructs the corpus to f32: chunk vectors stay non-resident, the SIMD-blocked
  repack moves from open to the first search (apply-and-persist opens never pay it), and a
  persisted ANN assignment is adopted on the first ANN query instead of recomputing centroids
  eagerly. Loads now validate row count, chunk-id membership, and `native_dim` against the
  committed state, failing closed as a corrupt store where reconstruction used to mask the
  mismatch. Measured on a 20k by 384 4-bit store: read-only open 299 to 227 ms, handle
  residency 338 to 235 MiB.

- **The cloud transfer plane streams instead of buffering whole artifacts.** Push, pull,
  verify, and restore move artifacts through streaming primitives with an incremental SHA-256
  digest gate and atomic no-clobber publication, so peak memory no longer tracks the largest
  artifact. Pushing a 512 MiB single-artifact generation peaks under 200 MB RSS for the whole
  process, and verification no longer materializes artifacts at all.

- **Minimum supported Rust version is now 1.88.** The locked dependency graph already required
  it (`libloading` 0.9 through the `lodedb-gpu`/`cudarc` chain, and the `icu` family through
  `object_store`), so the declared MSRV now matches what the lockfiles need. Installing the
  published wheels is unaffected; only building the crates from source needs the newer
  toolchain.

## [1.3.2] - 2026-07-16

### Added

- **Cluster-contiguous ANN layout and two-stage rescore.** ANN base builds place each cluster's
  rows together for more effective SIMD block skipping. `rescore="original"` captures an
  original-precision sidecar and re-ranks compact-scan candidates with exact fp32 dots; float16
  sidecars use about 2 bytes per dimension per vector. `ann_nprobe` and `rescore_oversample` can
  now be overridden for one reopened engine session without rebuilding or changing persisted state.
  Sidecar manifests bind the committed base's row-checksum identity without hashing vector payloads
  on open, and deployment compaction skips ANN construction when the durable probes cannot prune.
- **Reproducible wiki_dpr disk-rescore benchmark harness.** Prepared corpora, exact fp32 ground
  truth, reusable stores, and result JSON carry immutable dataset, builder, layout, and run
  identities. Generation-addressed preparation and atomic result publication make resume fail
  closed after crashes or configuration changes; reports compare only identical query populations.
- **Lexical (BM25) search on vector-only stores.** `search(mode="lexical")` and
  `search_many(mode="lexical")` now run on a bring-your-own-vectors index
  (`open_vector_store` / `LodeDB(vector_dim=...)`) that retains text (`store_text=True`,
  the default, or `index_text=True`): they rank the text carried on the stored vectors with
  LodeDB's Okapi BM25, no embedder needed. `mode="vector"`/`"hybrid"` still raise
  `VectorOnlyIndexError` on such a store (they must embed the query — use `search_by_vector`),
  and an unset `mode` resolves to `"lexical"` there instead of `"hybrid"`. This lets
  vector-in integrations (mem0, Haystack, any external embedder) offer keyword search through
  the public API instead of reaching into engine internals. No on-disk format change.
- **Dependency-free kotaemon vector-store adapter.** Configure
  `lodedb.local.integrations.kotaemon.LodeDBVectorStore` through kotaemon's
  `KH_VECTORSTORE` setting to use one local LodeDB collection per index, with
  chunk scopes and metadata/table predicates pushed into the metadata planner.
- `LodeDB.remove_many(ids)` batches document removal into one native mutation
  and durable commit.
- **WAL segment primitives for out-of-band ingest (`lodedb.local.segments`).** Store-free
  planning (`plan_documents`), record building (`build_embedded_documents_record`,
  `delete_documents_record`), immutable WAL-format segment encode/decode
  (`encode_segment`/`decode_segment`, strict), and `fold_segment` — fold a downloaded
  segment into a warm writable `commit_mode="generation"` handle, stamping LSNs at fold
  time and publishing one O(changed) generation delta per batch via `LodeDB.persist()`.
  Enables cloud multi-writer pipelines (writers encode and upload segments lease-free; a
  single fold orchestrator batches them into one commit). Core: `plan_documents`,
  `build_embedded_documents_payload`, `is_native_replayable_op`, and
  `CoreEngine::apply_wal_records` in `lodedb-core`; segments reuse the WAL frame format
  byte-for-byte and carry raw text only under `store_text=True`. Advanced API — not
  re-exported from the package root.
- **`LodeDB.discard()` — close without persisting.** Releases the handle and its writer
  lock while dropping un-persisted in-memory state, leaving the store at its last
  committed generation. The abort path after a failed `fold_segment` batch, where the
  in-memory state may be partially applied and a graceful `close()` would persist it.
  WAL-mode writes are unaffected (each was already durably logged at write time and
  replays on the next open); for read-only handles it is equivalent to `close()`.
  Core: `CoreEngine::discard()`.

### Fixed

- **A document added and removed between two persists no longer bricks the store.** The
  vector delta recorded the never-committed row's removal, and the strict delta replay
  ("removed-id count mismatch") then rejected the store on every fresh open — the warm
  handle kept serving while every new reader failed. The add+remove now cancel out of the
  delta; a *committed* row replaced or removed in the same window still records its
  removal. Reachable from any multi-record fold (`Checkpointer` over appended WAL records,
  `fold_segment` batches); found by a randomized concurrency test in the cloud companion.
- **Duplicate document ids within one ingest batch are refused.** A repeated id in one
  `plan_documents` batch built a single `apply_embedded_documents` record whose earlier
  occurrence's vector row survived the fold with no owner — after reopen, any query
  touching the orphan row failed with "TurboVec returned an unknown stable id". The
  planner, the payload builder, and the replay boundary now all reject the shape; callers
  that mean "replace" should keep the last occurrence or split the batch.

## [1.3.1] - 2026-07-08

### Added

- **cognee vector-database adapter (`lodedb[cognee]`).** `CogneeLodeDBAdapter` implements
  cognee's `VectorDBInterface`, so cognee can use LodeDB as its `vector_db_provider`. Register it
  with `register_cognee_adapter()` and select it via
  `cognee.config.set_vector_db_config({"vector_db_provider": "lodedb", "vector_db_url": "<dir>"})`.
  cognee owns embedding (its `EmbeddingEngine`), so the adapter uses LodeDB's vector-in path: one
  LodeDB index per cognee collection under `vector_db_url`, the serialized DataPoint payload kept
  in LodeDB's raw-text sidecar for `retrieve`/`include_payload`, and `belongs_to_set` membership
  stored as scalar presence keys so `node_name` (NodeSet) filtering pushes into the metadata
  planner. Covers the full interface plus `remove_belongs_to_set_tags` and `upsert_raw_vectors`.
  Also packaged for the cognee-community plugin repo as `cognee-community-vector-adapter-lodedb`.
  See `examples/cognee_provider.py` and `docs/integrations.md`.
- **Opt-in `torch.compile` embedding runtime for GPU serving, with optional half precision.**
  `embedding_runtime="torch-compile"` runs a fused encoder + pooling + L2-normalize module through
  `torch.compile` (CUDA-graph replay on CUDA), producing embeddings that match the ONNX and
  sentence-transformers runtimes (fp32 parity 1.0 on MiniLM). `embedding_dtype="float16"` (or
  `"bfloat16"`) halves the weight bytes streamed per forward on CUDA; half-precision embeddings
  are not bit-identical to fp32 but stay within measured cosine 0.999 and every runtime returns
  L2-normalized fp32 vectors, so a store built at one dtype is searchable from another. Measured
  vs the ONNX-CUDA default: single-query `embed_query` ~1.4x (fp32) / ~1.7x (fp16) on an A10 and
  L40S, and bulk `add_many` embedding throughput up to ~1.8x with fp16. Inputs pad to length
  buckets (32/64/128/
  max) rather than always to `max_seq_length`, so short queries are cheap even at the default cap.
  CUDA is where it pays (off CUDA it falls back to inductor-only compilation with a smaller gain);
  it rides the existing `lodedb[torch]` tier with no new dependency and imports lazily.
  Background and measurements: `benchmarks/embedding_megakernel_spike/` (the issue #67 gate).

## [1.3.0] - 2026-07-04

### Changed

- **The opt-in ANN index (`ann="cluster"`) build is parallelized.** The k-means partition that
  `ann="cluster"` builds was single-threaded, so the one-time build grew as `O(n^1.5)` and was
  impractical at the multi-million-vector scale ANN is meant for. The seeding and Lloyd assignment
  passes now run across all cores; the clustering is byte-identical to the previous serial build
  (order-preserving parallelism), so results, determinism, defaults, and recall are unchanged. On a
  32-vCPU host a 200k-vector build drops from ~275s to ~10s and a 2M-vector build from ~2.4h to
  ~4.8min at the default `sqrt(n)` cluster count; pass an explicit `ann_clusters` cap to trade a
  little pruning for a faster build at larger scale.
- **Hybrid search is now the default.** `LodeDB.search` / `search_many` (and the graph
  `semantic_nodes` / `semantic_edges` / `search_subgraph`) default to `mode="hybrid"` when a
  lexical source is available (`store_text=True` or `index_text=True`, both on by default) and
  fall back to `mode="vector"` when neither is present, so the fused BM25 + vector ranking that
  recovers exact tokens (error codes, serials, dates) is the default without ever raising on a
  vector-only store. A default query on a text-retaining store now returns Reciprocal Rank Fusion
  scores rather than raw cosine similarities; pass `mode="vector"` for the previous pure-vector
  behavior. Explicitly requesting `mode="hybrid"`/`"lexical"` with no lexical source still raises
  the same actionable error. The `lodedb` MCP server already defaulted to hybrid, so its behavior
  is unchanged.

## [1.2.0] - 2026-07-02

### Changed

- **Built-in text embedding is now opt-in.** The embedding runtimes (`onnxruntime` +
  `transformers`, and `sentence-transformers`/PyTorch) are no longer base dependencies. The base
  `pip install lodedb` is a dependency-light vector store: bring your own vectors
  (`open_vector_store` / `add_vectors` / `search_by_vector`) or pass `embedder=`. Install the
  built-in embedding stack with the new `lodedb[embeddings]` (ONNX, torch-free) and
  `lodedb[torch]` (PyTorch fallback, CLIP, `device="mps"`) extras. Requesting a preset text model
  without an embedding runtime now raises a clear install hint instead of a deep
  `ModuleNotFoundError` at encode time. Existing installs that relied on `pip install lodedb`
  embedding text out of the box should switch to `pip install lodedb[embeddings]`.
- **Heavy dependency majors are capped to the tested range.** The numeric and embedding
  dependencies now carry upper bounds (`numpy>=2.0.0,<3`, `onnxruntime>=1.20.0,<2`,
  `transformers>=4.40.0,<5`, `sentence-transformers>=3.0.0,<5`), so a future major release cannot
  silently resolve into an install and change behavior or memory use. `sentence-transformers` is
  held at `<5` because the 5.x line paired with `transformers` 5.x showed a large, silent embedding
  memory regression in the field (roughly 67 GB versus 21 GB for the same workload on the 4.x
  majors); see `docs/deployment-and-performance.md`.

### Added

- `lodedb[embeddings]` and `lodedb[torch]` extras for the built-in embedding runtimes, plus a
  `lodedb[all]` convenience extra (embeddings, torch, image, MCP, and the framework adapters).
  The `lodedb[image]` extra now pulls the PyTorch tier itself.
- **GPU embedding fallback is no longer silent.** When the resolved device is CUDA but ONNX Runtime
  exposes no `CUDAExecutionProvider` (the default `onnxruntime` wheel is CPU-only), LodeDB logs a
  warning at index open that embedding will run on the CPU and to install `onnxruntime-gpu`, and
  `lodedb doctor` flags the same mismatch on one line. `embedding_resolution` now reports the
  effective device as `cpu` (and `fallback_used=True`) in this case, so the CLI `index`/`query`
  output and `doctor` agree with what actually ran.
- **`docs/deployment-and-performance.md`** deployment and performance reference: running on the GPU
  (ONNX Runtime and PyTorch, with verification commands), the constructor performance knobs, the
  model-alias table, dependency compatibility ranges, and operational gotchas (chunked-document
  duplicate ids, reopen format identity, single-writer locking).
- README "Two ways to use LodeDB" capability matrix (text-in vs vector-in), plus `batch_size` /
  `max_seq_length` and reopen-identity documentation on the `LodeDB` constructor and a
  chunked-document duplicate-id note on `search`.

## [1.1.0] - 2026-06-30

### Added

- **Swift / iOS bindings.** A native Swift package (`LodeDBCore`) for macOS and iOS over the
  same Rust core, distributed as the
  [`swift-lodedb`](https://github.com/Egoist-Machines/swift-lodedb) SwiftPM package (a
  `LodeDBCoreFFI.xcframework` binary target). It covers durable open/persist, vector / text /
  hybrid search, the full metadata-filter grammar, batched search, late-interaction (MaxSim),
  on-device embedders (Apple `NLEmbedding` out of the box, or an ONNX parity path with a
  persisted model-identity guard), and a `LodeMemory` save/recall/forget agent-memory facade.
  The `.tvim` format is byte-compatible across platforms, so an index built on a server loads
  on a phone. See [swift/LodeDBCore/README.md](swift/LodeDBCore/README.md) and
  [docs/swift-agent-contract.md](docs/swift-agent-contract.md).

### Fixed

- **Atomic batch delete.** `delete_documents` now validates every id before mutating, so a
  blank id later in a batch no longer leaves earlier deletions applied behind a failed request.
- **WAL replay preserves multi-vector patches.** A crash and reopen before a checkpoint now
  restores the late-interaction patch matrix, not just the anchor vector.

## [1.0.0] - 2026-06-29

### Changed

- **The native Rust core (TurboVec) is now the sole engine.** The Python `LodeEngine` and
  `LodeIndex` are removed; every read and write — text and vector ingest, search
  (vector / hybrid / lexical), filters, batch, late-interaction, persistence, and the
  WAL/generation commit — runs through the in-process Rust `CoreEngine`, with no Python
  fallback. The public Python API is unchanged but for one additive change: `list_documents`
  gains `after`/`limit` keyset paging. MPS vector scanning was dropped (MPS embedding via
  PyTorch is unaffected).

### Added

- **Cross-platform single-writer lock.** The writer lock now holds on Windows (an exclusive
  share-mode open of the `.lodedb.lock` sentinel) as well as via the Unix BSD advisory lock,
  so concurrent processes serialize on every platform.
- **Compressed retained text (`compression=`).** The opt-in document-text store is stored
  zstd-compressed by default; pass `compression=False` at create time to keep it uncompressed.
  The choice persists with the store and wins on reopen.

## [0.4.0] - 2026-06-25

### Added

- **Multimodal (CLIP) and bring-your-own-vector search.** A `clip` preset embeds images and text
  into one shared space (`db.add_image()` / `db.add_images()` and cross-modal `search` /
  `search_by_image`) via a sentence-transformers CLIP model behind the optional `lodedb[image]`
  extra (Pillow only, lazy-imported). A public `embedder=` argument drives a text-capable index
  with any embedding backend at its own dimension (it must declare a non-secret
  `required_model_name`), and `LodeCollection` groups named vector spaces (sibling indexes) under
  one root, reopened from a manifest that records each space's kind, identity, bit width, and
  privacy flags (`store_text`/`index_text`) and re-applies them on reopen, so a `store_text=False`
  space never silently flips back to retaining raw text. The collection registry is crash-safe to
  the engine's standard: the manifest honors `durability="fsync"`, and a failed publish rolls the
  space back (closing it, releasing its lock) instead of leaving it open and unregistered. A
  preset, custom-embedder, or vector-only
  index pins its model identity in the on-disk header and re-enforces it on reopen. The raw image
  is never stored (keep its path in metadata), and `store_text=False` now keeps raw text off disk
  in WAL commit mode too: WAL records log chunk embeddings (and lexical tokens when
  `index_text=True`), never the raw document body or a vector caption. A vector or image upsert
  refreshes the document's lexical postings, so replacing a text document clears its stale terms
  and an image caption is searchable when `index_text=True`. Reopen validates the full persisted
  route identity (model, provider, task, dimension, storage profile, and bit width); image decoding
  is bounded by `LODEDB_MAX_IMAGE_PIXELS` (a decompression-bomb guard, ~64 MP default); and
  `stats()` reports per-handle image-embedding metrics split by phase (ingest vs query: count,
  encode time, failures).
- **PrivateGPT vector-store provider.** `lodedb.local.integrations.privategpt` lets
  [PrivateGPT](https://github.com/zylon-ai/private-gpt) use LodeDB as its local vector store.
  PrivateGPT's store layer is LlamaIndex's `BasePydanticVectorStore` selected by
  `vectorstore.database` in `settings.yaml`, which LodeDB already implements via the
  `lodedb[llama-index]` adapter, so this is a small provider shim rather than a new adapter: a
  `VectorStoreFactory` subclass that reads PrivateGPT settings and builds the text-path
  `LodeDBVectorStore` (one local LodeDB index per collection, with `path` / `model` / `device` /
  `store_text` / `index_text` configurable from an optional `lodedb:` settings block), plus
  `register_lodedb_provider()` which registers it under `"lodedb"` with PrivateGPT's
  `register_vector_store` factory registry. Selecting it inside PrivateGPT is one line to trigger
  registration (the registry is process-local, with no entry-point auto-discovery) plus
  `vectorstore.database: lodedb` (or `PGPT_VECTORSTORE=lodedb`); see
  `examples/privategpt_provider.py` and `docs/integrations.md`. No PrivateGPT fork is required.

### Changed

- **ONNX Runtime is now the default embedding runtime, with a PyTorch fallback.** A new
  `embedding_runtime` option on `LodeDB` (and `--runtime` on the CLI; `LODEDB_EMBEDDING_RUNTIME`
  for the MCP server) selects `"auto"` (default), `"onnx"`, or `"torch"`. Under `"auto"` LodeDB
  embeds through ONNX Runtime when `onnxruntime` is installed and the model's ONNX graph can be
  obtained, and otherwise falls back to PyTorch `sentence-transformers`. The `minilm` and `bge`
  presets ship a prebuilt ONNX graph on the Hub, so it is fetched and cached on first use (under
  `~/.cache/lodedb/onnx`, override with `LODEDB_ONNX_CACHE`) with no export step; exporting an ONNX
  graph for a model that does not ship one is the opt-in `lodedb[onnx-export]` extra (Optimum, run
  in a subprocess). ONNX produces vectors matching the sentence-transformers path for the same model
  (cosine > 0.99 on MiniLM), so existing indexes stay compatible. It is markedly faster for
  single-query and incremental-add latency (about 3x on a measured Apple Silicon CPU); large-batch
  cold-indexing throughput is hardware-dependent and can still favor torch on CPU, so pass
  `embedding_runtime="torch"` for batch-indexing-heavy workloads. `onnxruntime` and `transformers`
  join the base install; `sentence-transformers` (which pulls torch) remains for the fallback.
  `lodedb doctor` now reports the preferred runtime (with its torch fallback) and the active ONNX
  execution providers. On Apple Silicon the ONNX runtime uses the CPU execution provider by default;
  the Core ML provider is opt-in (`LODEDB_ONNX_COREML=1`) because on the preset graphs it fragments
  into many Core ML/CPU partitions and measured slower than CPU for single-query embedding.

## [0.3.0] - 2026-06-24

### Changed

- **The default commit mode is now `commit_mode="wal"`.** A durable single `add`/`remove`
  appends one length-prefixed, CRC32-framed record to a `<key>.wal` log (a single `write`, plus
  one `fsync` under `durability="fsync"`) and a full generation is checkpointed only periodically,
  instead of publishing a new generation on every mutation, removing the multi-file generation
  publish from the hot write path. The WAL records logical
  mutations and is replayed on open by re-driving the same engine verbs, so recovery is
  crash-atomic: a half-written trailing record is discarded, an interior-corrupt record fails
  closed, and every writable open folds any recovered WAL into a clean committed generation (so a
  handle always opens onto a consistent generation, regardless of mode). WAL is single-writer; a
  concurrent `open_readonly` reader loads a consistent committed generation, but the last
  checkpointed one, not the writer's in-flight WAL. Pass `commit_mode="generation"` (or
  `LODEDB_COMMIT_MODE=generation`) to keep the previous behavior: a crash-atomic, MVCC-readable
  generation published on every write, for deployments where many out-of-process readers must see
  each write the instant it commits.
- **Direct TurboVec index sync is now O(changed) per mutation.** Each `add`/`upsert`/`delete`
  previously re-derived the full corpus diff against the in-memory index on every call (scanning
  the whole id map and all of `state.chunks`, plus copying both id maps and rebuilding the reverse
  id map), making a single durable add O(corpus). The mutation verbs now hand the sync their exact
  chunk-level delta, truth-checked against the post-mutation `state.chunks` (with a full-corpus-diff
  fallback for any path that does not supply one), so per-add work is O(changed) and flat with
  corpus size. Combined with the WAL default this puts durable single-add at ~0.6 ms on an L40S at
  ~17.5k docs (down from ~6 ms), in the sqlite-vec/qdrant range; both commit modes benefit.

## [0.2.1] - 2026-06-23

### Added

- **One-command MCP install for coding assistants.** `lodedb mcp install --client <client>`
  registers the LodeDB MCP server with a coding assistant in one step, instead of hand-editing
  each host's config. It supports `claude-code`, `claude-desktop`, `cursor`, `lm-studio`, `codex`,
  and `all`, resolving the right launch command for the current environment so `command`/`args`
  are correct even when `lodedb` is not on `PATH` (it falls back to the `uv run --project ...`
  form, then an absolute path to the entry point), and resolving `--path` to an absolute path so
  the entry works wherever the client launches the server. The edit is idempotent (an existing
  `lodedb` entry is updated, never duplicated) and leaves other servers untouched; Claude Code is
  registered via `claude mcp add` and the others edit the JSON/TOML config directly. It passes
  through the `lodedb mcp` options (`--path`, `--model`, `--device`, `--exclude-text`,
  `--no-store-text`), prints the entry and the file it wrote, and supports `--dry-run`, a
  `--config <path>` override, and Cursor's project-level `--project <dir>`. `lodedb mcp uninstall
  --client <client>` removes the entry again.

- **MCP search returns document text and defaults to hybrid.** The `lodedb mcp` server's
  `lodedb_search` tool now returns each hit's stored text alongside the score, id, and
  metadata, so an agent can rank and answer in a single call instead of chaining a follow-up
  get-by-id. It also runs hybrid (BM25 lexical + vector) ranking by default when a lexical
  source is available, recovering exact tokens like error codes and serials, and falls back to
  a vector scan otherwise. Pass `--exclude-text` to redact text from the server (search returns
  metrics only and the get-by-id tool is withdrawn) while keeping it on disk for hybrid search,
  or `--no-store-text` to retain no text at all. The stats tool stays metrics-only and raw
  query text never leaves the process.

- **`lodedb doctor` detects CPU-only PyTorch on Windows.** PyPI serves the CPU-only torch
  wheel on Windows by default (and no package metadata can redirect torch to the CUDA index),
  so embeddings silently run on the CPU. `doctor` now flags this and prints the CUDA-index
  reinstall command, and `lodedb doctor --fix` runs the reinstall so embeddings use an NVIDIA
  GPU.

- **LlamaIndex `VectorStore` adapter** (`lodedb[llama-index]`). `LodeDBVectorStore` in
  `lodedb.local.integrations.llama_index` wraps the LodeDB SDK as a LlamaIndex
  `BasePydanticVectorStore`, joining the existing LangChain adapter. It is *text-path* —
  LodeDB embeds text internally (`is_embedding_query=False`), so LlamaIndex's own
  `embed_model` is not used. Query modes map onto the SDK's retrieval modes:
  `VectorStoreQueryMode.DEFAULT` to vector search, `HYBRID`/`SEMANTIC_HYBRID` to the BM25 + RRF
  hybrid, and `SPARSE`/`TEXT_SEARCH` to lexical (BM25) search. Metadata filters translate the
  LlamaIndex `FilterOperator` comparisons (`==` `!=` `>` `>=` `<` `<=` `in` `nin`, plus
  `is_empty`) and `FilterCondition` composition (`and` / `or` / `not`, nestable) into LodeDB's
  predicate grammar. `get_nodes` and filter-based `delete_nodes` are served by metadata
  enumeration, and `delete(ref_doc_id)` / `doc_ids` scoping resolve through durable metadata so
  they survive a reopen. `add` / `query` / `delete`, `node_ids` scoping, and async shims round
  out the surface; operations LodeDB cannot honor (full-precision vector reads, `MMR`/learned
  query modes, substring/list filter operators) raise clearly.
- **LlamaIndex `PropertyGraphStore` adapter** (`lodedb[llama-index]`). `LodeDBPropertyGraphStore`
  in `lodedb.local.integrations.llama_index_graph` wraps `lodedb.graph.KnowledgeGraph` as a
  LlamaIndex `PropertyGraphStore`, so `PropertyGraphIndex` can use LodeDB's hybrid graph layer
  (SQLite topology + LodeDB semantic index). `EntityNode`/`ChunkNode` map to typed graph nodes
  (node properties round-trip as JSON), and `Relation` to directed, typed edges; `get` /
  `get_triplets` / `get_rel_map` traverse the topology, while `vector_query` runs semantic node
  search. `supports_vector_queries` is true; `structured_query` (Cypher) is not supported.
  `KnowledgeGraph` gains `list_nodes` / `list_edges` complete-set enumeration (to back the
  adapter's topology reads) and a **vector-only mode** (`KnowledgeGraph(vector_dim=D)`) that
  indexes nodes and edges by caller-supplied embeddings at an arbitrary dimension with no
  internal embedder. The adapter detects that mode and stores LlamaIndex node embeddings /
  queries by `query.query_embedding`, so the high-level `PropertyGraphIndex` works with **any**
  `embed_model` (set `D` to the embedder's dimension). In the default text-path mode it embeds
  node text and `query.query_str` with the graph's own model, mapping
  `DEFAULT`/`HYBRID`/`SEMANTIC_HYBRID`/`SPARSE`/`TEXT_SEARCH` the same way the vector-store
  adapter does.
- **mem0 `VectorStore` adapter** (`lodedb[mem0]`). `LodeDBVectorStore` in
  `lodedb.local.integrations.mem0` implements mem0's `VectorStoreBase` against LodeDB's
  vector-in API, plus a `register_mem0_provider()` helper so `Memory.from_config({"vector_store":
  {"provider": "lodedb", ...}})` resolves it from mem0's runtime factory. mem0 owns the
  embeddings; LodeDB stores and searches the vectors locally and persists changed rows
  incrementally. The full mem0 payload JSON is retained in LodeDB's raw-text sidecar, so raw
  memory text and list-valued fields (such as `linked_memory_ids`) never leak into the redacted,
  scalar-only metadata used for `user_id`/`agent_id`/`run_id` filtering. mem0's filter grammar
  (`eq`/`ne`/`gt`/`gte`/`lt`/`lte`/`in`/`nin`, plus `AND`/`OR`/`NOT`) translates into LodeDB's
  predicate grammar; `keyword_search` runs BM25 over the retained payload text and `search_batch`
  uses the vector-in batch query path. cosine similarity only.

### Documentation

- **MCP server setup.** Added a "Use as an MCP server" README section covering the exposed
  tools and host wiring for Claude Code/Desktop, Cursor, and LM Studio.
- **Windows GPU embeddings.** README documents the CPU-only-torch default on Windows and the
  `lodedb doctor --fix` (or manual CUDA-index) reinstall.

## [0.2.0] - 2026-06-23

### Added

- **Knowledge-graph and memory backend.** New `lodedb.graph.KnowledgeGraph` layer: graph topology
  (nodes, typed edges, properties) in an embedded SQLite sidecar with the semantic index in LodeDB,
  `neighbors` / `k_hop` traversal, and `search_subgraph` (semantic seeds plus k-hop expansion). The
  SDK gained a vector-in path (`add_vectors` / `add_vectors_many` / `search_by_vector` /
  `search_many_by_vector`) for precomputed embeddings, a vector-only index
  (`LodeDB(vector_dim=...)` / `open_vector_store`, no embedding model), metadata enumeration
  (`list_documents` / `count`), a selectivity-ordered predicate filter planner, and inline metadata
  on search results. See `docs/graph.md`.

- **Hybrid lexical + vector search (BM25 + RRF).** `search`/`search_many` take a `mode`
  parameter: `"vector"` (default, unchanged), `"hybrid"`, and `"lexical"`. Hybrid runs an
  Okapi BM25 ranker alongside the vector scan and fuses the two ranked lists with Reciprocal
  Rank Fusion, so exact tokens the embedding misses (error codes like `E1234`, serials like
  `ABC-123`, dates like `2024-01-15`) are recovered when they appear in the document body. The
  tokenizer keeps code-like tokens whole. A `filter` constrains both rankers, so filtered
  hybrid returns the true top-k of the matching subset. The BM25 ranking and the fusion are a
  pure-Python CPU post-step and the vector kernel is untouched; the vector half of a hybrid
  query still rides the batched GPU/MPS scan that serves `search_many`. The serving BM25 index
  lives in memory, is maintained incrementally across mutations (a small change folds in only
  the changed chunks), and is never sent to telemetry. By default it is rebuilt
  from the retained raw text, so `mode="hybrid"`/`"lexical"` work whenever `store_text=True`
  (the default). The new `LodeDB(..., index_text=True)` flag instead persists the index: the
  per-chunk terms are captured at `add` time into a dedicated `.tvlex` base plus a `.lxd` delta
  journal (checksum-guarded, committed O(changed) per write, pinned by the same root commit
  manifest as the index), so hybrid and lexical search survive a reopen without rebuilding from
  raw text and without requiring `store_text=True`. The `.tvlex` sidecar holds payload-derived
  terms only and, like the raw-text sidecar, never reaches the redacted `.json`/`.jsd`/`.tvim`/
  `.tvd` artifacts or telemetry; `index_text` defaults to off, leaving the standard layout
  unchanged. A lexical query with neither flag set raises a clear error. The same `mode` is
  exposed on the knowledge-graph search API (`semantic_nodes` / `semantic_edges` /
  `search_subgraph`), so exact tokens in node labels and edge facts are recoverable there too.

## [0.1.2] - 2026-06-22

### Added

- **Metadata filter predicates.** `search`/`search_many` `filter=` now accepts comparison
  operators (`$eq` / `$ne` / `$gt` / `$gte` / `$lt` / `$lte` / `$in` / `$nin` / `$exists`) and
  boolean composition (`$and` / `$or` / `$not`) alongside exact match. A bare scalar stays
  exact-match, so existing filters are unchanged. Ordered comparisons (`$gt`/`$gte`/`$lt`/`$lte`)
  are numeric when both the stored value and the operand parse as numbers, otherwise
  lexicographic; equality and membership (`$eq`/`$ne`/`$in`/`$nin`) always compare as strings, so
  `{"n": {"$eq": 9.9}}` does not match a stored `9.90`. No storage-format change — the predicates
  evaluate at query time over the existing string metadata.
- **Single-writer concurrency safety.** A LodeDB handle now holds an exclusive OS advisory
  lock (`<dir>/.lodedb.lock`) for its lifetime, so concurrent processes can no longer corrupt
  the on-disk store. A second open of the same path waits for the first to close — then loads
  the accumulated state and composes — and fails fast with `ConcurrentWriterError` once
  `LODEDB_PERSIST_LOCK_TIMEOUT` (default 30s) elapses, the model SQLite uses with a busy
  timeout. The kernel releases the lock on process exit, so a crash never wedges the path.
  Local filesystems only (advisory locks are unreliable on NFS/SMB). Live cross-process
  refresh (a reader auto-seeing another live process's writes) remains out of scope.
- **Read-only handles (single writer, many readers).** `LodeDB.open_readonly(path)` (or
  `read_only=True`) opens a non-mutating snapshot that takes **no** writer lock, so it can
  read a path while a writer holds it — `lodedb query` and `lodedb get` now use it, so they
  work alongside a running `lodedb serve`/`mcp`. Mutating calls raise `ReadOnlyError`; the
  path must already exist. A read-only open loads the single consistent generation named by
  the atomic commit manifest (below), so it never observes a torn cross-file mix.
- **In-process operation lock.** The engine now serializes its public operations under a
  reentrant lock, so the threaded `lodedb serve` can safely share one handle across request
  threads (concurrent `add`/`search`/`remove` no longer race on shared state).
- **Configurable durability.** `durability="fsync"` (also `--durability fsync` on
  `serve`/`index`, or `LODEDB_DURABILITY=fsync`) fsyncs each persisted file and its directory
  on commit for power-loss durability. The default `"fast"` keeps the prior atomic-rename
  behavior (atomic, not power-loss durable) and commit throughput.
- **Crash-atomic multi-file commits (atomic root manifest).** A commit touches several files
  (JSON state base + `.jsd` journal, `.tvim` vector base + `.tvd` journal, and the opt-in
  `.tvtext` raw-text base + `.txd` journal); they are now written as generation-addressed
  artifacts under a per-index `<key>.gen/` directory and sealed by atomically swapping a single
  `<key>.commit.json` root pointer — that swap is the only commit point. Because every
  artifact (including raw text, on by default) is generation-addressed and pinned by the root,
  none is overwritten in place, so a crash (or `kill -9`) mid-commit leaves the previously
  committed generation fully intact and the next open rolls back to it (dropping the
  uncommitted artifacts) instead of failing closed and stuck. Lock-free readers load exactly
  the generation the root manifest names — consistent snapshot isolation (text included), no
  torn cross-file reads. Stores written by v0.1.x load via a legacy fallback and migrate to
  the new layout on their next write; superseded generations are garbage-collected (the most
  recent few are retained for in-flight readers).
- **First-class opt-in Apple-GPU (MPS) exact scan.** The Metal/MPS resident scan is now a
  selectable route at CUDA-level capability, off by default: in-place `patch()` on small
  mutations (O(changed) swap-remove + batched upsert), an `MpsDirectTurboVecPolicy`
  (`LODEDB_MPS_DIRECT_TURBOVEC`, default `off`), engine dispatch for batched `search_many`,
  an optional `LODEDB_MPS_MEMORY_BUDGET_BYTES` guard, and honest `lodedb doctor` reporting.
  MPS uses shared resident-scan helper code for deterministic top-k ordering and tile sizing;
  CUDA extraction onto those helpers remains a hardware-verified follow-up. **NEON remains the
  default on Apple Silicon** — the MPS scan was slower than NEON at every batch size on the
  measured M1, so it is opt-in and off by default; any future default flip is gated on per-chip
  `benchmarks/mps_vs_neon` crossover data, especially for newer Apple GPUs such as M5.

### Changed

- **Filtered multi-query search pushes a shared allowlist into the batch scan.** `search_many`
  (and `query_batch`) with a `filter=` no longer widens each query's effective `top_k` to the
  corpus and post-filters; it groups queries by identical filter and pushes one shared allowlist
  into a single batched native scan, so `top_k` stays `k`. A generation-keyed metadata posting
  index resolves a filter to chunk ids in O(matching docs) instead of scanning the corpus, rebuilt
  lazily on the first filtered query after a mutation (no write/commit overhead). The GPU/MPS
  resident scans honour the allowlist via a per-tile score mask, so filtered batches stay on the
  resident path above the 4096-row cap instead of falling back to the CPU kernel. Measured locally
  (20k docs, batch 32, 1%-selective filter), filtered `search_many` dropped from ~335 ms to ~4 ms,
  matching unfiltered latency.
- **Incremental commits are O(changed), not O(corpus).** A single-doc commit no longer does
  three pieces of whole-corpus work on the write path: it no longer eagerly rebuilds
  TurboVec's SIMD "blocked" layout (the next query rebuilds it lazily, once, amortizing a
  burst of commits), no longer runs a per-commit quantization-drift self-score search (that
  drift metric is now sampled opportunistically on the next query that warms the layout), and
  drops only the transient embeddings of the rows just added rather than re-walking every
  chunk. Measured single-doc `add()` latency at 20K docs dropped from ~58 ms to ~15 ms
  (~3.9×), and the gap widens with corpus size since the removed work was O(corpus). The
  deferred layout rebuild lands once on the first query after a write burst.
- **Raw-text persistence is O(changed) too.** With `store_text=True` (the default), an
  incremental commit now appends a small `.txd` text delta (the upserted texts + deleted ids
  of that batch) onto a `g<epoch>.tvtext` base, instead of rewriting the whole
  `document_id -> text` map every commit; a load replays the deltas onto the base, and the
  store remains checksum-guarded and fails closed. This removes the last whole-corpus write
  from the commit path: isolated, the per-commit text write drops from ~57 ms at 20K docs
  (~244 ms at 80K) to a flat ~0.7 ms regardless of corpus size. Raw text stays in the atomic
  commit set (base + journal pinned by the root manifest), so it still commits and rolls back
  with the generation; v0.1.x single-file `.tvtext` sidecars migrate into the journal on the
  next write.

## [0.1.1] - 2026-06-20

### Changed

- **GPU (`[gpu]`) resident copy now patches in place on small mutations** instead of
  rebuilding the whole dequantized array. Adds and removes apply in O(changed) rows
  (swap-remove + batched upsert) with a fail-closed rebuild fallback, so syncing a small
  delta into a large GPU-resident index is dramatically cheaper — e.g. ~560× faster at
  1,000 changed rows over a 1M-row corpus on an A10 — with identical top-k results.

### Fixed

- **GPU memory admission** now accounts for the 1.5× resident over-allocation, so it no
  longer under-counts the device memory an index will occupy.

## [0.1.0] - 2026-06-19

First public release.

### Added

- **Local-first, privacy-by-default vector database.** Embeds into your process; your
  data never leaves the machine. No accounts, no network calls on the core path.
- **Compact storage** via the bundled, patched **TurboVec** core (2/4-bit codes), shipped
  as the `lodedb._turbovec` extension. Wheels are `abi3`, so one wheel covers all supported
  Python versions on a platform and there is nothing to compile on install.
- **Local embeddings** through `sentence-transformers` on CPU, CUDA, or Apple MPS, with
  built-in model presets (`LOCAL_MODEL_PRESETS`).
- **Delta persistence**: on-disk index (`.tvim` / `.tvd`) plus a journal (`.jsd`) for fast
  incremental updates, and an optional `.tvtext` raw-text sidecar gated by `store_text`
  (default `True`; set `store_text=False` to keep no document text on disk).
- **Python API** — `LodeDB` with `add`, `search`, `search_many`, `get`, and `persist`;
  results returned as `LodeSearchHit`.
- **`lodedb` CLI** — `doctor`, `index`, `query`, `get`, `benchmark`, `serve`, `mcp`.
- **Local HTTP dev server** (`lodedb serve`) — loopback-only, no auth, metrics-only
  telemetry; exposes `/healthz`, `/stats`, `/search`, and `/get`.
- **Optional extras**:
  - `[gpu]` — opt-in CUDA-resident exact scan (cupy; Linux/CUDA only).
  - `[mcp]` — stdio MCP server so coding agents can use LodeDB as local memory.
  - `[langchain]` — LangChain `VectorStore` adapter.

### Notes

- Runtime PyPI dependencies are kept lean: `numpy`, `typer`, `sentence-transformers`,
  `pyyaml`. Heavier research dependencies are not imported on the core path; this is
  enforced by `tests/test_import_boundary.py`.
- LodeDB is licensed under Apache-2.0. The vendored TurboVec core
  (`third_party/turbovec/`) is MIT — see [`NOTICE`](NOTICE).

[Unreleased]: https://github.com/Egoist-Machines/LodeDB/compare/v0.1.2...HEAD
[0.1.2]: https://github.com/Egoist-Machines/LodeDB/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/Egoist-Machines/LodeDB/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/Egoist-Machines/LodeDB/releases/tag/v0.1.0
