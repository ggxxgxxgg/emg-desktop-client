# Concurrent upload API

`CloudUploadManager(client, ledger, max_concurrent_uploads=5)` owns the upload
executor and closes its shared HTTP client and ledger after shutdown has drained
all upload tasks. Pass a dedicated manager ledger; UI reads may use a separate
`SessionLedger` instance on the same data root, as the application does today.

## Submission and observation

- `submit_bundle(record) -> Future[UploadResult]` preserves the single-upload API.
  An active duplicate returns the exact existing Future. Explicitly uploading an
  already-uploaded record remains allowed by this API.
- `submit_bundles(records) -> BatchUploadSubmission` returns immutable `accepted`
  and `skipped` tuples. Accepted entries contain `session_id` and `future`; skips
  contain `session_id` and `reason` (`active` or `uploaded`). An `active` skip also
  contains the original Future. Failed preparation completes only that item's
  Future with an exception. Retrying a failed/paused item creates a new attempt.
- `task_snapshots()` returns the latest attempt per session as immutable
  `UploadTaskSnapshot` objects: `task_id`, `session_id`, `status`, `bytes_sent`,
  `total_bytes`, `error`, `active`, `bundle_sha256`. States are `queued`,
  `uploading`, `ingesting`, `paused`, `completed`, `failed`. The task ID changes
  on explicit retry. The hash identifies the ZIP those bytes belong to and can
  change if preparation publishes a new version.
  UI code can use `try_task_snapshots()` and retry on the next notification
  tick when a reservation currently holds the scheduler lock.
- `active_session_ids` is the authoritative set for UI editing/deletion locks.
  A frozen task reports `paused` but remains active. A cancelled task reports
  `paused` and becomes inactive only after its worker exits. Frozen tasks resume
  automatically; cancelled/failed tasks need explicit resubmission.
- Subscribe using `ledger.subscribe_changes(callback)`. Notifications run on
  the producing threads, outside the scheduling and database locks; enqueue UI
  work through the existing Qt mailbox. A `None` session ID means to refresh all
  relevant active rows, summaries and controls. Unsubscribe on UI destruction.

For batch summaries, retain accepted session/task IDs and Futures in the UI.
The manager's snapshot list describes the latest attempt for each session, not
one particular selection or batch. Ingestion failure keeps the existing API:
its Future returns an `UploadResult` with a failed `ingest_status`. Check this
field as well as exceptions when counting successes.
An explicit retry for an already merged upload requests owner-scoped
`POST /uploads/{uploadId}/reingest`. It polls new ingest work or adopts the
reconciled experiment directly. When the platform reports that the merged file
or upload no longer exists, the worker sends the local ZIP again. Other
recovery refusals keep the original upload ID and surface the platform reason.

## Scheduling and lifecycle

`set_max_concurrent_uploads(value)` strictly accepts an integer in `1..10`.
The fixed executor capacity is ten; a FIFO queue enforces the adjustable limit.
Shrinking waits for running tasks (including ingestion polling) to finish;
in-flight requests are never interrupted to enforce a smaller limit. Persistence
of a changed value is the UI/config controller's responsibility.

`set_collection_active(True)` freezes all subsequent task HTTP sends, including
401 refresh and retry, and rejects new submissions with `UploadFrozen`.
Already admitted requests may finish. Metadata preparation and short local
progress commits do not hold a network request or database transaction open
while waiting for collection to stop.

`cancel(session_id, task_id=...)` can pin a cancellation to the displayed
attempt. `Future.cancel()` works for jobs
that have not begun execution; once running, use the manager's cooperative
cancellation. Backoff and frozen waits check cancellation and identity. An
already-sent HTTP request may take up to the HTTP timeout to return.

`shutdown()` immediately rejects submissions, cancels waiting/running work and
wakes frozen tasks. It does not wait for network responses on the GUI thread.
Both HTTP and ledger resources stay open until all tasks finish their final
progress writes. Tests/non-worker callers can use `wait_closed(timeout)`;
never wait from an upload callback.

## Integrity and identity

Queue admission reserves an upload job in a short SQLite transaction and copies
acknowledged progress. All active reservations protect that session's metadata
and deletion, including when ZIP publication changes its hash. The worker still
synchronizes the latest metadata, validates path/fingerprint, and resumes only
progress belonging to the current SHA-256. Preparation failure and queue
cancellation release the reservation. WAL/short transactions are retained; ZIP
I/O, network operations and backoff do not run under the ledger database lock.

A task captures the authentication session generation at submission and checks
it throughout its requests and waits. A caller waiting for local saves can pass
`session_version=` to either submit method to pin the generation it observed
before the wait. Login/logout changes invalidate old tasks;
access-token rotation within the same session does not. Refresh remains single
flight. HTTP 429 uses per-request Retry-After (seconds or HTTP date), falling
back to bounded exponential backoff, at most five attempts. This is not a global
rate limiter or a shared refresh cooldown.

The lazily initialized HTTPX client explicitly allows twenty connections and
twenty keepalive connections for up to ten upload tasks plus metadata/auth work.
Environment proxy/TLS behavior and initialization errors remain unchanged.
No additional dependency or database schema migration is required.
