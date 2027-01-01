/**
 * Inkvec Studio Lite's backend, as the interface sees it: the same commands and events the
 * desktop app's Tauri backend answers (`src-tauri/src/lib.rs`), answered in the browser.
 *
 * The Studio's work is done by its shared core compiled to WebAssembly, in a worker
 * (`engine.worker.ts`). This module is the part of `lib.rs` that is about running things
 * rather than doing them, rewritten for a tab:
 *
 * - **Order.** The desktop runs every command on a thread of its own and one trace at a time
 *   through its scheduler. Here there is one worker, so the queue lives on this side: quick
 *   commands (palette, export, minify, fabricate) go first, then the trace the viewer waits
 *   for, then wizard previews; a trace or preview that a newer one has replaced before it
 *   started is dropped, and a Fabricate request overtaken by a newer one stands down, as on
 *   the desktop.
 * - **Generations.** `start_trace` returns its generation at once and the result arrives as
 *   `trace:done`; a retired generation's result is never delivered. The current generation
 *   is also shared with the worker, so a drawing nobody waits for any more is not measured.
 * - **What a tab has instead of a computer.** Preferences in `localStorage`, sanitised by the
 *   core; files as downloads; the samples and notices fetched from the site; the denoiser
 *   downloaded into the browser's cache and run by ONNX Runtime Web in a worker of its own.
 * - **What a tab does not have**: batch folders, the command-line install, the context menu
 *   and the update check answer as unavailable, and the interface hides them.
 */

import type { UnlistenFn } from "@tauri-apps/api/event";

import type { DenoiserFetch } from "../ipc";
import { bootEngineBytes, bootEngineStarting, bootProgress, bootReady } from "./chrome";
import { download } from "./files";
import { readStoredPrefs, writeStoredPrefs } from "./prefstore";

/** -1 is reserved for putting the image back into a fresh worker, ahead of everything. */
type Priority = -1 | 0 | 1 | 2;

interface Job {
  id: number;
  op: string;
  priority: Priority;
  /** Jobs of one kind that replace each other: a newer one drops an older one not yet started. */
  kind?: "trace" | "preview" | "fab";
  payload: Record<string, unknown>;
  /** When the worker was handed it (performance.now()), once it has been. */
  started?: number;
  resolve: (v: unknown) => void;
  reject: (e: Error) => void;
}

/** Where `denoise.js` keeps the verified weights (its `CACHE`). */
const DENOISER_CACHE = "inkvec-denoiser-v1";
/** Where `denoise.js` keeps ONNX Runtime Web's WebAssembly (its `ORT_CACHE`), for a removal. */
const RUNTIME_CACHE_PREFIX = "inkvec-ort-";
/** A background download that failed is tried once more, this long after. */
const PREFETCH_RETRY_MS = 30_000;
/**
 * What starting a fresh engine worker costs, until one has been timed: loading the module
 * from the HTTP cache, starting its thread pool (the image waits for it) and putting the
 * image back. A superseded
 * trace that has already run this long is stopped by replacing the worker, since it is
 * likely to run at least as long again; a younger one gets the rest of that time to finish.
 */
const RESTART_MS_GUESS = 700;
const UNAVAILABLE = "Not available in the browser. Inkvec Studio, the desktop app, has it.";

/** The samples the first-run screen offers, as the desktop's `list_samples` names them. */
const SAMPLES: [string, string][] = [
  ["flat-logo.png", "Flat logo"],
  ["icon-64.png", "Icon, 64 px"],
  ["worn-logo.jpg", "Worn-out JPEG"],
  ["crest-filigree.png", "Crest, filigree"],
  ["signature-bw.png", "Signature, B&W"],
];

type Listener = (payload: unknown) => void;

class WebBackend {
  private worker: Worker | null = null;
  private ready: Promise<{ threads: number; isolated: boolean; denoiserUrl: string; denoiserSha256: string; denoiserRepo: string }> | null = null;
  private queue: Job[] = [];
  private running: Job | null = null;
  private nextId = 1;
  private listeners = new Map<string, Set<Listener>>();

  private generation = 0;
  private previewGeneration = 0;
  private shared: Int32Array | null = null;

  /** The open image's bytes, to reopen it in a fresh worker after a crash. */
  private source: { bytes: Uint8Array; name: string | null } | null = null;

  private prefs: Record<string, unknown> | null = null;
  private prefsTimer = 0;

  private denoiser: Worker | null = null;
  private denoiserPort: MessagePort | null = null;
  /** A download the user asked for (Settings, the dialog), which answers with `denoiser:done`. */
  private downloading = false;
  /** Where the denoiser's download and start stand; see `DenoiserFetch`. */
  private fetchState: DenoiserFetch = { phase: "idle", got: 0, total: null };
  /** A trace ran without the denoiser because it was not ready, and wants it when it is. */
  private wanted = false;
  /** The download was cancelled: its abort is not a failure to report or retry. */
  private cancelled = false;
  /** The one automatic retry of a background download has been spent. */
  private retried = false;

  /**
   * The worker's thread count and isolation, once it has loaded; for About and the tests.
   * `threads` is 1 until the pool is up (`pool`: starting, then running or failed; none on a
   * page without isolation), and `poolMs` is how long the pool took to start.
   */
  info: {
    threads: number;
    isolated: boolean;
    version: string;
    pool: "none" | "starting" | "running" | "failed";
    poolMs: number | null;
  } | null = null;
  /** How long the last fresh worker took to be ready with the image back, in ms. */
  restartMs: number | null = null;

  /**
   * The image open now, as its file's bytes and name, or null. "Open in its own tab"
   * (`components/wincontrols.ts`) carries it into the new tab's address. The bytes are this
   * backend's own copy; a caller only reads them.
   */
  openImage(): { bytes: Uint8Array; name: string | null } | null {
    return this.source;
  }
  /** Traces stopped by replacing the worker, and when each was asked to stop; for the tests. */
  stopped: { generation: number; asked: number; killed: number }[] = [];
  /** A stale trace's scheduled stop, while it is given the chance to finish first. */
  private stopTimer = 0;
  /** How many times a trace has run the denoiser network in this page; for the tests. */
  denoiserRuns = 0;
  /** The WebAssembly memory after the last job and how long the worker spent on it. */
  last: { op: string; ms: number; mem: number | null } | null = null;

  // ------------------------------------------------------------------ the worker ---

  private base(): string {
    return new URL("./", document.baseURI).href;
  }

  private start(): Promise<{ threads: number; isolated: boolean; denoiserUrl: string; denoiserSha256: string; denoiserRepo: string }> {
    const isolated = typeof crossOriginIsolated !== "undefined" && crossOriginIsolated;
    if (isolated && !this.shared) this.shared = new Int32Array(new SharedArrayBuffer(4));
    const worker = new Worker(new URL("./engine.worker.ts", import.meta.url), { type: "module", name: "inkvec-engine" });
    this.worker = worker;

    let engineEnd: MessagePort | null = null;
    if (isolated) {
      const channel = new MessageChannel();
      engineEnd = channel.port1;
      if (this.denoiser) {
        // A replacement engine (after a crash or a preemption): the denoiser worker keeps
        // its loaded session and listens on the new engine's port instead.
        this.denoiser.postMessage({ type: "port", port: channel.port2 }, [channel.port2]);
      } else {
        this.denoiserPort = channel.port2;
      }
    }

    this.ready = new Promise((resolve, reject) => {
      worker.onmessage = (e: MessageEvent) => {
        const m = e.data;
        if (m.type === "loading") {
          bootEngineBytes(m.got, m.total);
          if (m.done) bootEngineStarting();
        } else if (m.type === "instantiated") {
          // The engine's bytes are in: the denoiser's download starts now, in the background,
          // rather than competing with them for the connection (see `prefetchDenoiser`).
          if (isolated) {
            this.startDenoiser(m.denoiserUrl, m.denoiserSha256);
            this.prefetchDenoiser();
          }
        } else if (m.type === "ready") {
          // Ready before its thread pool is: the pool starts in the background and says
          // `pool` when it is up; the worker holds anything that needs it until then.
          this.info = { threads: m.threads, isolated: m.isolated, version: m.version, pool: m.pool, poolMs: null };
          if (isolated) this.startDenoiser(m.denoiserUrl, m.denoiserSha256);
          resolve(m);
        } else if (m.type === "pool") {
          if (this.info) this.info = { ...this.info, threads: m.threads, pool: m.poolError ? "failed" : "running", poolMs: m.ms };
          if (m.poolError) console.warn("inkvec: thread pool did not start:", m.poolError);
        } else if (m.type === "loadfail") {
          reject(new Error(`The engine could not load: ${m.error}`));
        } else if (m.type === "progress") {
          if (m.generation === this.generation) this.emit("trace:progress", { generation: m.generation, ...JSON.parse(m.json) });
        } else if (m.type === "reply") {
          this.finish(m);
        }
      };
      worker.onerror = (e) => {
        // A load error before `ready`; after it, a crash is reported through `reply`.
        reject(new Error(`The engine stopped: ${e.message || "unknown error"}`));
        this.crashed("The engine stopped unexpectedly.");
      };
    });
    const transfer: Transferable[] = engineEnd ? [engineEnd] : [];
    worker.postMessage(
      {
        type: "init",
        base: this.base(),
        token: __INKVEC_WASM_TOKEN__,
        generations: this.shared ? this.shared.buffer : null,
        denoiserPort: engineEnd,
        wasmBytes: __INKVEC_WASM_BYTES__,
      },
      transfer,
    );
    return this.ready;
  }

  private whenReady() {
    return this.ready ?? this.start();
  }

  /**
   * Replace the worker: it trapped (a panic, memory), or it is busy with a wizard preview
   * nobody wants any more. A fresh one is started and the image put back first; whatever
   * was queued runs after it.
   */
  private crashed(message: string): void {
    const running = this.running;
    this.running = null;
    window.clearTimeout(this.stopTimer);
    this.worker?.terminate();
    this.worker = null;
    this.ready = null;
    if (running) running.reject(new Error(message));
    // An image that takes the engine down while it is being opened is not put back into
    // the next one, or the two would take turns for ever.
    if (running?.op === "open_bytes") this.source = null;
    const reopen = this.source;
    const began = performance.now();
    void this.whenReady().then(async () => {
      if (reopen) {
        await this.enqueue("open_bytes", -1, { bytes: reopen.bytes.slice(), name: reopen.name }).catch(() => {});
      }
      this.restartMs = performance.now() - began;
      this.pump();
    });
  }

  /**
   * The trace the worker is running has been replaced (a newer trace, Cancel, another
   * image). WebAssembly cannot be interrupted from outside, so a trace is stopped by
   * replacing the worker, which costs a fresh start. `now` (Cancel, another image) stops
   * it at once. Otherwise it is stopped once it has run as long as a restart takes: a draft
   * that is about to finish is let finish, and a long trace nobody wants no longer holds
   * the only worker for the rest of its run. A running trace of the very settings asked
   * for again is let finish, since its drawing is the one wanted (the core then serves the
   * newer request from its cache).
   */
  private supersede(now: boolean, next?: Record<string, unknown>): void {
    window.clearTimeout(this.stopTimer);
    const running = this.running;
    if (running?.op !== "trace" || running.payload.generation === this.generation) return;
    if (!now && next && sameDrawing(running.payload.request as TraceAsk, next as TraceAsk)) return;
    const asked = performance.now();
    const stop = () => {
      if (this.running !== running || running.payload.generation === this.generation) return;
      this.stopped.push({ generation: running.payload.generation as number, asked, killed: performance.now() });
      this.crashed("superseded by a newer request");
    };
    const ran = asked - (running.started ?? asked);
    const wait = now ? 0 : Math.max(0, (this.restartMs ?? RESTART_MS_GUESS) - ran);
    if (wait === 0) stop();
    else this.stopTimer = window.setTimeout(stop, wait);
  }

  private finish(m: { id: number; ok: boolean; value?: unknown; error?: string; crashed?: boolean; ms?: number; mem?: number | null }): void {
    const job = this.running;
    if (!job || job.id !== m.id) return;
    this.last = { op: job.op, ms: m.ms ?? 0, mem: m.mem ?? null };
    this.running = null;
    window.clearTimeout(this.stopTimer);
    if (m.ok) job.resolve(m.value);
    else if (m.crashed) {
      this.crashed(m.error ?? "The engine stopped.");
      job.reject(new Error(m.error ?? "The engine stopped."));
      return;
    } else job.reject(new Error(m.error ?? "failed"));
    this.pump();
  }

  private enqueue(op: string, priority: Priority, payload: Record<string, unknown>, kind?: Job["kind"]): Promise<unknown> {
    return new Promise((resolve, reject) => {
      if (kind) {
        // Latest wins: an older job of this kind that has not started is dropped.
        for (const old of this.queue.filter((j) => j.kind === kind)) {
          old.reject(new Error("superseded by a newer request"));
        }
        this.queue = this.queue.filter((j) => j.kind !== kind);
      }
      this.queue.push({ id: this.nextId++, op, priority, kind, payload, resolve, reject });
      this.queue.sort((a, b) => a.priority - b.priority || a.id - b.id);
      void this.whenReady().then(
        () => this.pump(),
        (e) => {
          for (const j of this.queue) j.reject(e);
          this.queue = [];
        },
      );
    });
  }

  private pump(): void {
    if (this.running || !this.worker || !this.info) return;
    const job = this.queue.shift();
    if (!job) return;
    // A trace or preview retired while it waited is not worth starting.
    if (job.op === "trace" && job.payload.generation !== this.generation) {
      job.resolve(null);
      return this.pump();
    }
    if (job.op === "preview" && job.payload.generation !== this.previewGeneration) {
      job.resolve(null);
      return this.pump();
    }
    this.running = job;
    job.started = performance.now();
    const transfer: Transferable[] = [];
    if (job.op === "open_bytes") transfer.push((job.payload.bytes as Uint8Array).buffer);
    this.worker.postMessage({ type: "job", id: job.id, op: job.op, ...job.payload }, transfer);
  }

  // ------------------------------------------------------------------- events ---

  private emit(event: string, payload: unknown): void {
    for (const fn of this.listeners.get(event) ?? []) fn(payload);
  }

  async listen<T>(event: string, fn: (e: { payload: T }) => void): Promise<UnlistenFn> {
    const wrapped: Listener = (payload) => fn({ payload: payload as T });
    let set = this.listeners.get(event);
    if (!set) this.listeners.set(event, (set = new Set()));
    set.add(wrapped);
    return () => void set?.delete(wrapped);
  }

  // ----------------------------------------------------------------- commands ---

  async invoke<T>(cmd: string, args: Record<string, unknown> = {}): Promise<T> {
    return (await this.dispatch(cmd, args)) as T;
  }

  private async dispatch(cmd: string, a: Record<string, unknown>): Promise<unknown> {
    switch (cmd) {
      case "capabilities": {
        const den = await this.denoiserStatus();
        return this.enqueue("capabilities", 0, { supported: den.supported, installed: den.installed, bytes: den.bytes });
      }
      case "startup_progress":
        bootProgress(String(a.text ?? ""), Number(a.progress ?? 0));
        return null;
      case "app_ready":
        bootReady();
        return null;

      case "open_path":
        throw new Error("A browser opens files you choose or drop, not paths.");
      case "open_bytes": {
        const raw = a.bytes as Uint8Array | number[];
        const bytes = raw instanceof Uint8Array ? raw : new Uint8Array(raw);
        return this.open(bytes, (a.name as string | null) ?? null);
      }
      case "open_sample": {
        const name = String(a.name);
        if (!SAMPLES.some(([f]) => f === name)) throw new Error(`${name} is not one of the bundled samples`);
        const res = await fetch(new URL(`samples/${name}`, this.base()));
        if (!res.ok) throw new Error(`cannot fetch the sample ${name}: HTTP ${res.status}`);
        return this.open(new Uint8Array(await res.arrayBuffer()), name);
      }
      case "list_samples":
        return SAMPLES.map(([file, label]) => ({ file, label, preview: new URL(`samples/${file}`, this.base()).href }));
      case "launch_path":
        return null;

      case "start_trace": {
        const asked = a.request as { settings: Record<string, unknown>; tier: string };
        const generation = this.bump();
        // A draft's settings are not a choice to keep: either the full trace of the same
        // settings follows it, or it is the Fast draft of an image just opened, whose engine
        // nobody chose. The controls themselves are kept by `lib/remember.ts` either way.
        if (asked.tier !== "draft") this.rememberTrace(asked.settings);
        const request = this.withoutUnreadyDenoiser(asked);
        // The trace running now, if any, is not the one wanted any more.
        this.supersede(false, request);
        const p = await this.loadPrefs();
        this.enqueue(
          "trace",
          1,
          { request, draftPx: p.draftPx ?? 512, draftSeconds: p.draftSeconds ?? 0.4, generation },
          "trace",
        ).then(
          (outcome) => {
            if (outcome && generation === this.generation) this.emit("trace:done", { generation, outcome });
          },
          (e: Error) => {
            if (generation === this.generation && !/superseded/.test(e.message)) {
              this.emit("trace:done", { generation, outcome: { state: "failed", message: e.message } });
            }
          },
        );
        return generation;
      }
      case "cancel_trace":
        this.bump();
        this.queue = this.queue.filter((j) => (j.kind === "trace" ? (j.resolve(null), false) : true));
        // Cancel means stop: the worker is replaced now rather than left to finish.
        this.supersede(true);
        return null;
      case "start_preview": {
        const request = this.withoutUnreadyDenoiser(a.request as { settings: Record<string, unknown> });
        const generation = ++this.previewGeneration;
        const p = await this.loadPrefs();
        this.enqueue(
          "preview",
          2,
          { request, draftPx: p.draftPx ?? 512, draftSeconds: p.draftSeconds ?? 0.4, generation },
          "preview",
        ).then(
          (outcome) => {
            if (outcome && generation === this.previewGeneration) this.emit("preview:done", { generation, outcome });
          },
          (e: Error) => {
            if (generation === this.previewGeneration && !/superseded/.test(e.message)) {
              this.emit("preview:done", { generation, outcome: { state: "failed", message: e.message } });
            }
          },
        );
        return generation;
      }
      case "cancel_previews": {
        this.previewGeneration++;
        this.queue = this.queue.filter((j) => (j.kind === "preview" ? (j.resolve(null), false) : true));
        // The desktop lets a retired preview run to its end on its thread. Here it would
        // hold the only worker, and a line-art preview is seconds of it: past half a
        // second, starting a fresh worker (about as long again) is the quicker way back.
        const running = this.running;
        if (running?.op === "preview" && running.started !== undefined && performance.now() - running.started > 500) {
          this.crashed("superseded by a newer request");
        }
        return null;
      }

      case "source_facts":
      case "trace_bands":
      case "snap_inks":
      case "match_palette":
      case "plan_export":
      case "minify_svg":
      case "fab_analyze":
        return this.enqueue(cmd, 0, { args: a });
      case "fab_prepare":
        return this.enqueue(cmd, 0, { args: a }, "fab");

      case "write_export": {
        const request = a.request as { svg: string };
        const files = (await this.enqueue("export", 0, { request, zip: true })) as { name: string; data: Uint8Array }[];
        const stem = (this.source?.name ?? "image").replace(/\.[^.]+$/, "") || "image";
        if (files.length === 1 && files[0].name) {
          download(files[0].name, files[0].data);
          return [files[0].name];
        }
        const name = `${stem}-inkvec.zip`;
        if (files[0]) download(name, files[0].data, "application/zip");
        return [name];
      }
      case "read_text_file":
        throw new Error("A browser reads files you choose or drop, not paths.");
      case "save_bytes": {
        const path = String(a.path);
        download(path.split(/[\\/]/).pop() || "download", new Uint8Array(a.bytes as number[]));
        return null;
      }

      case "batch_scan":
      case "batch_start":
      case "batch_stats_csv":
        throw new Error(UNAVAILABLE);
      case "batch_pause":
      case "batch_cancel":
        return null;

      case "denoiser_status":
        return this.denoiserStatus();
      case "denoiser_download":
        return this.downloadDenoiser();
      case "denoiser_cancel":
        // A real cancel: the fetch stops, what arrived is kept for a resume, and no retry
        // follows. A trace that was waiting for the denoiser stays traced without it.
        if (this.fetchState.phase === "downloading") {
          this.cancelled = true;
          this.wanted = false;
          this.denoiser?.postMessage({ type: "abort" });
        }
        if (this.downloading) {
          this.downloading = false;
          this.emit("denoiser:done", { ok: false, message: "cancelled", status: await this.denoiserStatus() });
        }
        return null;
      case "denoiser_remove":
        try {
          await caches.delete(DENOISER_CACHE);
          for (const name of await caches.keys()) if (name.startsWith(RUNTIME_CACHE_PREFIX)) await caches.delete(name);
        } catch {
          // No Cache Storage (a private window): there was nothing kept to remove.
        }
        this.denoiser?.postMessage({ type: "forget" });
        // A session already started keeps working in this page; only the stored copy is gone.
        if (this.fetchState.phase !== "ready") this.setFetch({ phase: "idle", got: 0, total: null });
        return this.denoiserStatus();

      case "load_prefs":
        return this.loadPrefs();
      case "save_prefs": {
        // Written at once, as sent, before the core sanitises it: a save made as the tab
        // closes (pagehide) runs only this far. The next load sanitises what it finds.
        this.prefs = { ...(this.prefs ?? {}), ...(a.prefs as Record<string, unknown>) };
        this.storePrefs();
        const clean = (await this.enqueue("sanitise_prefs", 0, { args: { prefs: a.prefs } })) as Record<string, unknown>;
        this.prefs = clean;
        this.storePrefs();
        return clean;
      }
      case "reset_prefs": {
        // The defaults, with the saved presets kept, as the desktop app resets.
        const current = await this.loadPrefs();
        this.prefs = (await this.enqueue("reset_prefs", 0, { args: { prefs: current } })) as Record<string, unknown>;
        this.storePrefs();
        return this.prefs;
      }

      case "third_party_notices": {
        const parts = await Promise.all(
          ["STUDIO_THIRD_PARTY.md", "THIRD_PARTY.md"].map((n) =>
            fetch(new URL(n, this.base())).then((r) => (r.ok ? r.text() : null), () => null),
          ),
        );
        const got = parts.filter((p): p is string => Boolean(p));
        if (!got.length) throw new Error("the notices could not be fetched");
        return got.join("\n\n\n");
      }
      case "check_update":
        return {
          latest: null,
          newer: false,
          url: "https://github.com/logolabs/inkvec/releases",
          offline: "a web page is always the version it is served as",
        };

      case "cli_status":
      case "context_menu_status":
      case "install_cli":
      case "remove_cli":
      case "install_context_menu":
      case "remove_context_menu":
        return { available: false, installed: false, path: null, note: UNAVAILABLE };
    }
    throw new Error(`${cmd} is not something the browser build does`);
  }

  private bump(): number {
    this.generation++;
    if (this.shared) Atomics.store(this.shared, 0, this.generation);
    return this.generation;
  }

  private async open(bytes: Uint8Array, name: string | null): Promise<unknown> {
    // Kept for a crash, so a fresh worker can be handed the same image.
    this.source = { bytes: bytes.slice(), name };
    this.bump();
    this.queue = this.queue.filter((j) => (j.kind ? (j.resolve(null), false) : true));
    // A trace of the image that was open is of no use to anybody now. The fresh worker is
    // given this image first; the open below then reads its size again, which is cheap.
    this.supersede(true);
    return this.enqueue("open_bytes", 0, { bytes, name });
  }

  // -------------------------------------------------------------- preferences ---

  /**
   * The preferences, loaded once: what this browser kept, through the core's sanitiser, or
   * the core's defaults when nothing usable was kept.
   */
  private async loadPrefs(): Promise<Record<string, unknown>> {
    if (this.prefs) return this.prefs;
    const stored = readStoredPrefs();
    this.prefs = (await (stored
      ? this.enqueue("sanitise_prefs", 0, { args: { prefs: stored } })
      : this.enqueue("default_prefs", 0, { args: {} }))) as Record<string, unknown>;
    return this.prefs;
  }

  /** The desktop remembers the settings a trace asked for; so does the tab. */
  private rememberTrace(settings: Record<string, unknown>): void {
    if (!this.prefs) return;
    const keep = { ...settings };
    delete keep.colourGroups;
    this.prefs = { ...this.prefs, trace: keep };
    window.clearTimeout(this.prefsTimer);
    this.prefsTimer = window.setTimeout(() => this.storePrefs(), 1000);
  }

  /** Keep the preferences in this browser. Storage full or blocked: the session carries on unsaved. */
  private storePrefs(): void {
    writeStoredPrefs(this.prefs);
  }

  // ------------------------------------------------------------------ denoiser ---

  private startDenoiser(url: string, sha256: string): void {
    if (this.denoiser || !this.denoiserPort) return;
    const w = new Worker(new URL("./denoiser.worker.ts", import.meta.url), { type: "module", name: "inkvec-denoiser" });
    this.denoiser = w;
    w.onmessage = (e: MessageEvent) => void this.denoiserMessage(e.data);
    w.postMessage(
      { type: "init", base: this.base(), token: __INKVEC_WASM_TOKEN__, url, sha256, port: this.denoiserPort },
      [this.denoiserPort],
    );
  }

  private setFetch(patch: Partial<DenoiserFetch>): void {
    this.fetchState = { ...this.fetchState, retrace: undefined, ...patch };
    this.emit("denoiser:fetch", this.fetchState);
  }

  /** Where the denoiser's download and start stand, for the interface and the tests. */
  get denoiserFetch(): DenoiserFetch {
    return this.fetchState;
  }

  private async denoiserMessage(m: {
    type: string;
    got?: number;
    total?: number | null;
    message?: string;
    during?: string;
  }): Promise<void> {
    const phase = this.fetchState.phase;
    switch (m.type) {
      case "progress":
        if (phase === "preparing" || phase === "ready") return;
        this.setFetch({ phase: "downloading", got: m.got ?? 0, total: m.total ?? null, message: undefined, saveData: undefined });
        if (this.downloading) this.emit("denoiser:progress", { got: m.got, total: m.total });
        return;
      case "stored": {
        if (phase === "preparing" || phase === "ready") return;
        const size = this.fetchState.total ?? this.fetchState.got;
        this.setFetch({ phase: "stored", got: size, total: size, message: undefined });
        if (this.downloading) {
          this.downloading = false;
          this.emit("denoiser:done", { ok: true, status: await this.denoiserStatus() });
        }
        return;
      }
      case "preparing":
        this.setFetch({ phase: "preparing", message: undefined });
        return;
      case "ran":
        this.denoiserRuns++;
        return;
      case "loaded": {
        const retrace = this.wanted;
        this.wanted = false;
        this.setFetch({ phase: "ready", message: undefined, retrace });
        return;
      }
      case "failed": {
        const text = m.message ?? "the download did not finish";
        if (this.cancelled || /abort/i.test(text)) {
          this.cancelled = false;
          this.setFetch({ phase: "idle", message: undefined });
          return;
        }
        this.setFetch({ phase: "failed", message: text });
        if (this.downloading) {
          this.downloading = false;
          this.emit("denoiser:done", { ok: false, message: text, status: await this.denoiserStatus() });
        }
        // A download that broke off (a dropped connection, a tab put to sleep) is tried once
        // more, later, from where it stopped; a second failure waits for the Retry button.
        if (m.during === "download" && !this.retried) {
          this.retried = true;
          window.setTimeout(() => {
            if (this.fetchState.phase === "failed") this.denoiser?.postMessage({ type: this.wanted ? "prepare" : "prefetch" });
          }, PREFETCH_RETRY_MS);
        }
        return;
      }
    }
  }

  /**
   * Start the denoiser's download in the background, once the engine's own bytes are in.
   *
   * Not before: on a real connection the two would share it, and the engine is what the
   * loading screen is waiting for. Not later either: the ~100 MB is most of a minute on a
   * home connection, and whoever turns the denoiser on should find it there. It is a
   * low-priority fetch in a worker, one per file, kept in Cache Storage (see `denoise.js`),
   * so a later visit reads it from there and fetches nothing.
   *
   * Skipped when the browser asks to save data (`navigator.connection.saveData`: Chrome's
   * and Edge's data saver, or a metered-connection setting): turning the denoiser on then
   * downloads it, with progress, and never before.
   */
  private prefetchDenoiser(): void {
    const connection = (navigator as Navigator & { connection?: { saveData?: boolean } }).connection;
    if (connection?.saveData) {
      this.setFetch({ phase: "idle", saveData: true });
      return;
    }
    this.denoiser?.postMessage({ type: "prefetch" });
  }

  /**
   * A trace that asks for the denoiser before it is ready is traced without it, at once,
   * rather than holding the one engine worker for a download: the denoiser is fetched and
   * started, the interface shows how far that has got, and the trace runs again with it
   * when it is ready (`retrace`). Once it is ready, requests go through as they are.
   */
  private withoutUnreadyDenoiser<T extends { settings: Record<string, unknown> }>(request: T): T {
    const mode = request.settings?.cleanUpDamage;
    if (!mode || mode === "off" || !this.denoiser || this.fetchState.phase === "ready") return request;
    this.wanted = true;
    this.cancelled = false;
    this.denoiser.postMessage({ type: "prepare" });
    return { ...request, settings: { ...request.settings, cleanUpDamage: "off" } };
  }

  private async denoiserStatus() {
    const ready = await this.whenReady();
    let installed = false;
    let bytes: number | null = null;
    try {
      const hit = await (await caches.open(DENOISER_CACHE)).match(ready.denoiserUrl);
      if (hit) {
        installed = true;
        bytes = Number(hit.headers.get("content-length")) || (await hit.blob()).size;
      }
    } catch {
      // No Cache Storage: never installed, downloaded again each visit.
    }
    return {
      // The trace waits for the network on a shared buffer, which needs isolation.
      supported: ready.isolated,
      installed,
      path: null,
      bytes,
      repo: ready.denoiserRepo,
      sha256: ready.denoiserSha256,
    };
  }

  private async downloadDenoiser(): Promise<null> {
    await this.whenReady();
    if (!this.denoiser) throw new Error("The denoiser needs a cross-origin isolated page.");
    this.downloading = true;
    this.cancelled = false;
    // Joins the background download if it is running, and resumes it if it broke off. A
    // trace that is waiting for the denoiser also has it started once it is in.
    this.denoiser.postMessage({ type: this.wanted ? "prepare" : "download" });
    return null;
  }
}

/** What a trace request carries, as far as deciding whether two draw the same thing. */
type TraceAsk = { settings?: Record<string, unknown>; tier?: string };

/**
 * Whether two trace requests draw the same thing: the same settings but for the two that
 * only rewrite the finished file (Minify, Margin). The tier is left out on purpose: a draft
 * of these settings is either this very drawing (a small image) or a short, time-limited
 * trace that is nearly done, and either way letting it finish is the cheaper path.
 */
function sameDrawing(a: TraceAsk | undefined, b: TraceAsk | undefined): boolean {
  const key = (r: TraceAsk | undefined) => {
    const s: Record<string, unknown> = { ...(r?.settings ?? {}) };
    delete s.minify;
    delete s.margin;
    return JSON.stringify(Object.keys(s).sort().map((k) => [k, s[k]]));
  };
  return key(a) === key(b);
}

let backend: WebBackend | null = null;

/** The one backend of this tab. */
export function webBackend(): WebBackend {
  if (!backend) {
    backend = new WebBackend();
    // For the smoke test and anyone curious in the console: the backend, its thread count
    // and the last job's time and memory. Nothing in the app reads it.
    (globalThis as { __inkvecStudioLite?: WebBackend }).__inkvecStudioLite = backend;
  }
  return backend;
}
