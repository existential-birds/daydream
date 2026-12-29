/** Daydream's Pi extension: captured-source reads, structured output, host tools, and wire diagnostics. */
import { constants, closeSync, fstatSync, lstatSync, openSync, readFileSync, realpathSync } from "node:fs";
import { dirname, isAbsolute, relative, resolve, sep } from "node:path";
import { isDeepStrictEqual } from "node:util";
import { getCurrentTools } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const emit = (value: object) =>
  new Promise<void>(resolve => {
    try {
      process.stdout.write(JSON.stringify(value) + "\n", err => { void err; resolve(); });
    } catch { resolve(); }
  });
const text = (value: unknown) => ({ type: "text" as const, text: String(value).slice(0, 128 * 1024) });
const HEADERS = new Set([
  "x-request-id", "request-id", "x-amzn-requestid", "x-amz-request-id", "cf-ray",
  "retry-after", "retry-after-ms", "x-openrouter-provider", "x-provider", "x-upstream-provider",
  "x-served-by", "x-model", "x-ratelimit-remaining-requests", "x-ratelimit-remaining-tokens",
  "openai-processing-ms", "x-envoy-upstream-service-time",
]);
const MAX_HEADER_VALUE_CHARS = 1024;
const MAX_PROMPT_TOKEN_IDS = 131072;
const MAX_TOKEN_IDS = 32768;
const MAX_LOGPROBS = 4096;
const MAX_TOP_LOGPROBS = 10;
const MAX_STREAM_META_BYTES = 4 * 1024 * 1024;
const VIRTUAL_WORKSPACE = "/workspace";
const UNICODE_SPACES = /[\u00A0\u2000-\u200A\u202F\u205F\u3000]/g;

const isWithinRoot = (candidate: string, root: string): boolean =>
  root.endsWith(sep) ? candidate.startsWith(root) : candidate === root || candidate.startsWith(root + sep);

function nearestExistingRealpath(candidate: string): string {
  let current = candidate;
  for (;;) {
    try {
      return realpathSync(current);
    } catch {
      let isSymlink = false;
      try { isSymlink = lstatSync(current).isSymbolicLink(); } catch { isSymlink = false; }
      if (isSymlink) throw new Error("Path escapes workspace.");
      const parent = dirname(current);
      if (parent === current) return current;
      current = parent;
    }
  }
}

function checkConfinedRealpath(candidate: string, sourceRoot: string): void {
  const variants = new Set<string>([candidate]);
  const amPm = candidate.replace(/ (AM|PM)\./gi, "\u202F$1.");
  const nfd = candidate.normalize("NFD");
  const curly = candidate.replace(/'/g, "\u2019");
  variants.add(amPm);
  variants.add(nfd);
  variants.add(curly);
  variants.add(nfd.replace(/'/g, "\u2019"));
  for (const variant of variants) {
    if (!isWithinRoot(nearestExistingRealpath(variant), sourceRoot)) {
      throw new Error("Path escapes workspace.");
    }
  }
}

function confineToolPath(rawPath: unknown, sourceRoot: string, rawRoot: string): string {
  if (rawPath === undefined || rawPath === null) return sourceRoot;
  if (typeof rawPath !== "string") throw new Error("Path must be a string.");
  const normalized = rawPath.replace(UNICODE_SPACES, " ");
  const trimmed = normalized.startsWith("@") ? normalized.slice(1) : normalized;
  if (!trimmed) return sourceRoot;
  if (trimmed.includes("\0") || trimmed === "~" || trimmed.startsWith("~/") || trimmed.startsWith("~\\")) {
    throw new Error("Path escapes workspace.");
  }
  const posixTrimmed = trimmed.replace(/\\/g, "/");
  let candidate: string;
  if (posixTrimmed === VIRTUAL_WORKSPACE || posixTrimmed.startsWith(VIRTUAL_WORKSPACE + "/")) {
    const rel = posixTrimmed.slice(VIRTUAL_WORKSPACE.length).replace(/^\/+/, "");
    candidate = resolve(sourceRoot, rel || ".");
  } else if (isAbsolute(trimmed)) {
    const abs = resolve(trimmed);
    if (isWithinRoot(abs, sourceRoot)) {
      candidate = abs;
    } else if (isWithinRoot(abs, rawRoot)) {
      candidate = resolve(sourceRoot, relative(rawRoot, abs) || ".");
    } else {
      throw new Error("Path escapes workspace.");
    }
  } else {
    candidate = resolve(sourceRoot, trimmed);
  }
  if (!isWithinRoot(candidate, sourceRoot)) throw new Error("Path escapes workspace.");
  checkConfinedRealpath(candidate, sourceRoot);
  // Return an absolute confined path so Pi's resolveToCwd cannot re-apply @-stripping or ~-expansion.
  return candidate;
}

function scrubRootString(value: string, sourceRoot: string, rawRoot: string): string {
  let out = value;
  const roots = Array.from(new Set([sourceRoot, rawRoot].filter(Boolean))).sort((a, b) => b.length - a.length);
  for (const root of roots) {
    if (out.includes(root)) out = out.split(root).join(VIRTUAL_WORKSPACE);
  }
  return out;
}

function scrubOversizedNotice(value: string, sourceRoot: string, rawRoot: string): string {
  const scrubbed = scrubRootString(value, sourceRoot, rawRoot);
  return scrubbed.replace(
    /\. Use bash: sed -n '\d+p' ([\s\S]+?) \| head -c \d+\]$/,
    " for $1; cannot be displayed in read-only mode]",
  );
}

export function scrubToolResult(result: any, sourceRoot: string, rawRoot: string): any {
  if (!isRecord(result)) return result;
  const oversizedFirstLine =
    isRecord(result.details)
    && isRecord(result.details.truncation)
    && result.details.truncation.firstLineExceedsLimit === true;
  // Preserve normal successful stock tool output verbatim so reviewed file bytes are never altered.
  if (result.isError !== true && !oversizedFirstLine) return result;
  const scrub = oversizedFirstLine ? scrubOversizedNotice : scrubRootString;
  const next: Record<string, unknown> = { ...result };
  if (Array.isArray(result.content)) {
    next.content = result.content.map(block =>
      isRecord(block) && block.type === "text" && typeof block.text === "string"
        ? { ...block, text: scrub(block.text, sourceRoot, rawRoot) }
        : block);
  }
  if (typeof result.structuredContent === "string") {
    next.structuredContent = scrub(result.structuredContent, sourceRoot, rawRoot);
  }
  return next;
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);
const isFiniteNumber = (value: unknown): value is number =>
  typeof value === "number" && Number.isFinite(value);
const isNonNegativeInt = (value: unknown): value is number =>
  typeof value === "number" && Number.isSafeInteger(value) && value >= 0;

type ProviderApi = "openai-completions" | "openai-responses" | "anthropic-messages";

function providerTools(payload: unknown, api: ProviderApi) {
  if (!isRecord(payload) || !Array.isArray(payload.tools)) return undefined;
  // Inline additions and deferred tools make the top-level list incomplete.
  const messages = api === "openai-responses" ? payload.input : payload.messages;
  if (Array.isArray(messages) && messages.some(m => isRecord(m) && "tools" in m)) return undefined;
  const anthropic = api === "anthropic-messages";
  const tools = [];
  for (const tool of payload.tools) {
    if (!isRecord(tool) || tool.type !== (anthropic ? undefined : "function") || tool.defer_loading === true) {
      return undefined;
    }
    const declaration = api === "openai-completions" ? tool.function : tool;
    if (!isRecord(declaration)) return undefined;
    const { name, description } = declaration;
    const parameters = anthropic ? declaration.input_schema : declaration.parameters;
    if (typeof name !== "string" || typeof description !== "string" || !isRecord(parameters)) return undefined;
    tools.push({ name, description, parameters });
  }
  return tools;
}

function extractSampling(payload: unknown): Record<string, number | boolean> {
  if (!isRecord(payload)) return {};
  const gc = isRecord(payload.generationConfig) ? payload.generationConfig : undefined;
  const sampling: Record<string, number | boolean> = {};
  const temperature = payload.temperature ?? gc?.temperature;
  if (isFiniteNumber(temperature)) sampling.temperature = temperature;
  const topP = payload.top_p ?? payload.topP ?? gc?.topP ?? gc?.top_p;
  if (isFiniteNumber(topP)) sampling.top_p = topP;
  const maxTokens =
    payload.max_tokens ?? payload.max_completion_tokens ?? payload.max_output_tokens
    ?? payload.maxOutputTokens ?? gc?.maxOutputTokens;
  if (isNonNegativeInt(maxTokens)) sampling.max_tokens = maxTokens;
  const seed = payload.seed ?? gc?.seed;
  if (typeof seed === "number" && Number.isSafeInteger(seed)) sampling.seed = seed;
  if (typeof payload.logprobs === "boolean" || isNonNegativeInt(payload.logprobs)) {
    sampling.logprobs = payload.logprobs;
  }
  const topLogprobs = payload.top_logprobs ?? payload.topLogprobs;
  if (isNonNegativeInt(topLogprobs)) sampling.top_logprobs = topLogprobs;
  return sampling;
}

function extractAllowedHeaders(rawHeaders: unknown): Record<string, string> {
  const headers: Record<string, string> = {};
  const accept = (name: unknown, value: unknown) => {
    if (typeof name !== "string" || typeof value !== "string") return;
    const lower = name.toLowerCase();
    if (HEADERS.has(lower)) headers[lower] = value.slice(0, MAX_HEADER_VALUE_CHARS);
  };
  if (rawHeaders && typeof (rawHeaders as { forEach?: unknown }).forEach === "function") {
    (rawHeaders as { forEach: (cb: (v: string, k: string) => void) => void }).forEach((v, k) => accept(k, v));
  } else if (isRecord(rawHeaders)) {
    for (const [name, value] of Object.entries(rawHeaders)) accept(name, value);
  }
  return headers;
}

function compactLogprobEntry(raw: unknown): Record<string, unknown> | undefined {
  if (!isRecord(raw) || typeof raw.token !== "string" || !isFiniteNumber(raw.logprob)) return undefined;
  // Raw byte arrays are omitted so secret redaction can inspect every token string safely.
  const entry: Record<string, unknown> = { token: raw.token.slice(0, 256), logprob: raw.logprob };
  if (Array.isArray(raw.top_logprobs)) {
    const top: Array<{ token: string; logprob: number }> = [];
    for (const item of raw.top_logprobs) {
      if (top.length >= MAX_TOP_LOGPROBS) break;
      if (isRecord(item) && typeof item.token === "string" && isFiniteNumber(item.logprob)) {
        top.push({ token: item.token.slice(0, 256), logprob: item.logprob });
      }
    }
    if (top.length > 0) entry.top_logprobs = top;
  }
  return entry;
}

const fitsLimit = (meta: Record<string, unknown>): boolean =>
  Buffer.byteLength(JSON.stringify(meta) + "\n", "utf8") <= MAX_STREAM_META_BYTES;

function boundStreamMeta(meta: Record<string, unknown>): Record<string, unknown> {
  if (fitsLimit(meta)) return meta;
  meta.truncated = true;
  if (Array.isArray(meta.logprobs)) {
    meta.logprobs = meta.logprobs.map(e => (isRecord(e) ? { token: e.token, logprob: e.logprob } : e));
    if (fitsLimit(meta)) return meta;
    delete meta.logprobs;
    if (fitsLimit(meta)) return meta;
  }
  if ("token_ids" in meta) {
    delete meta.token_ids;
    if (fitsLimit(meta)) return meta;
  }
  if ("prompt_token_ids" in meta) delete meta.prompt_token_ids;
  return meta;
}

function readPacket(): any {
  const path = process.env.DAYDREAM_PI_PACKET;
  delete process.env.DAYDREAM_PI_PACKET;
  const fd = openSync(path ?? "", constants.O_RDONLY | constants.O_NOFOLLOW);
  try {
    const stat = fstatSync(fd);
    if (!stat.isFile() || stat.size > 8 * 1024 * 1024) throw new Error("Packet unavailable");
    return JSON.parse(readFileSync(fd).toString("utf8"));
  } finally { closeSync(fd); }
}

export default async function (pi: ExtensionAPI) {
  let packet: any = {}, failed = false, sourceReady = false, terminalCallId: string | undefined;
  let providerPrompt: { prompt: string; api: ProviderApi } | undefined;
  let lastContext: object | undefined;
  const changedContext = (system_prompt: string, tools: unknown) => {
    const context = { system_prompt, tools };
    if (isDeepStrictEqual(context, lastContext)) return undefined;
    lastContext = context;
    return context;
  };
  let upstreamProvider: string | undefined, promptTokenIds: number[] | undefined;
  let tokenIds: number[] = [], logprobs: Array<Record<string, unknown>> = [];
  let truncated = false, tokenIdsDropped = false;
  const resetStreamMeta = () => {
    upstreamProvider = undefined;
    promptTokenIds = undefined;
    tokenIds = [];
    logprobs = [];
    truncated = false;
    tokenIdsDropped = false;
  };
  try { packet = readPacket(); } catch { failed = true; }
  const host = packet.host, schemas: Record<string, any> = packet.schemas ?? {};
  const parallelTools = new Set<string>(
    Array.isArray(packet.parallel_tools)
      ? packet.parallel_tools.filter((v: unknown): v is string => typeof v === "string")
      : [],
  );
  const post = async (path: string, value: object) => {
    const response = await fetch(host.url + path, { method: "POST", body: JSON.stringify(value),
      headers: { Authorization: host.authorization, "Content-Type": "application/json" } });
    const result: any = await response.json();
    if (!response.ok || !result || typeof result !== "object" || failed) throw new Error("Host unavailable");
    return result;
  };
  const stop = (id: string, status: any, ctx?: { abort(): void }) => {
    failed = true;
    void emit({ type: "daydream_host_tool_fatal", id, outcome: status.outcome ?? "indeterminate",
      code: status.code ?? "native_correlation", error: status.error });
    ctx?.abort();
    return { content: [text(status.error ?? "Host outcome could not be confirmed; invocation aborted.")],
      details: { host_tool_status: status.outcome ?? "indeterminate" }, isError: true, terminate: true };
  };
  for (const [name, schema] of Object.entries(schemas)) {
    const executionMode = name !== "structured_output" && name !== "review_admit" && parallelTools.has(name)
      ? "parallel"
      : "sequential";
    pi.registerTool({ name, label: name, description: packet.descriptions[name], parameters: schema,
      promptSnippet: packet.descriptions[name], executionMode,
      async execute(id, params, _signal, _onUpdate, ctx) {
        if (!host) return { content: [text("Structured result submitted.")], details: params, terminate: true };
        try {
          const status = await post("/call", { id, name, arguments: params, terminal: id === terminalCallId });
          if (!Array.isArray(status.content)) return stop(id, status, ctx);
          const content = status.content.map(text);
          if (status.is_error) return { content, details: {}, isError: true };
          return name === "structured_output"
            ? { content: [text("Review result accepted.")], details: JSON.parse(status.content[0]), terminate: true }
            : { content, details: { host_tool: name } };
        } catch { return stop(id, {}, ctx); }
      } });
  }
  if (typeof packet.source_root === "string") {
    const sdk = await import("@earendil-works/pi-coding-agent");
    const rawRoot = resolve(packet.source_root);
    let sourceRoot = rawRoot;
    try { sourceRoot = realpathSync(rawRoot); } catch { failed = true; }
    const rawContextFiles = packet.hosted_read_only || failed ? []
      : sdk.loadProjectContextFiles({ cwd: sourceRoot, agentDir: sdk.getAgentDir() });
    const contextFiles = rawContextFiles.map((file: any) =>
      isRecord(file) && typeof file.path === "string"
        ? { ...file, path: scrubRootString(file.path, sourceRoot, rawRoot) }
        : file);
    pi.on("session_start", () => {
      if (failed) return;
      const options = { read: { autoResizeImages: pi.getSettings().images?.autoResize ?? true } };
      // Confine virtual /workspace and relative paths to sourceRoot so system prompts stay cache-stable.
      for (const tool of sdk.createReadOnlyTools(sourceRoot, options)) {
        pi.registerTool({
          ...tool,
          async execute(id, args, signal, onUpdate) {
            let nextArgs = args;
            if (isRecord(args) && "path" in args) {
              try {
                const confined = confineToolPath(args.path, sourceRoot, rawRoot);
                nextArgs = { ...args, path: confined };
              } catch (err) {
                const msg = err instanceof Error ? err.message : "Path escapes workspace.";
                return { content: [text(msg)], details: {}, isError: true };
              }
            }
            try {
              return scrubToolResult(await tool.execute(id, nextArgs, signal, onUpdate), sourceRoot, rawRoot);
            } catch (err) {
              const msg = scrubRootString(err instanceof Error ? err.message : String(err), sourceRoot, rawRoot);
              throw new Error(msg);
            }
          },
        });
      }
      sourceReady = true;
    });
    pi.on("before_agent_start", event => {
      event.systemPromptOptions.cwd = VIRTUAL_WORKSPACE;
      event.systemPromptOptions.contextFiles = contextFiles;
    });
  }
  // Pi catches handler errors, so every readiness failure is handled explicitly and fails closed.
  pi.on("input", async (_event, ctx) => {
    let code: string | undefined;
    try {
      const active = pi.getActiveTools();
      for (const [name, schema] of Object.entries(schemas)) {
        const tool = pi.getAllTools().find(candidate => candidate.name === name);
        if (!tool || !active.includes(name) || !isDeepStrictEqual(JSON.parse(JSON.stringify(tool.parameters)), schema)) {
          throw new Error("Host tool unavailable");
        }
      }
      const pinned = packet.allowed_tools && (!isDeepStrictEqual([...active].sort(), packet.allowed_tools)
        || process.versions.node !== "26.15.1");
      if (failed || pinned || ("source_root" in packet && !sourceReady)) throw new Error("Unsupported configuration");
      const model = packet.hosted_model;
      if (model && (ctx.model?.provider !== model.provider || ctx.model?.id !== model.id)) {
        code = "hosted_model_selection";
        throw new Error("Unsupported hosted provider/model selection");
      }
      if (host) {
        const compaction: any = pi.getSettings().compaction ?? null;
        const status = await post("/ready", { schemas: packet.schemas, native_limits: {
          model: { context_window: ctx.model?.contextWindow, max_tokens: ctx.model?.maxTokens },
          compaction: compaction && { enabled: compaction.enabled, reserve_tokens: compaction.reserveTokens,
            keep_recent_tokens: compaction.keepRecentTokens } } });
        if (status.ready !== true) { code = status.code; throw new Error("Host binding unavailable"); }
        await emit({ type: "daydream_host_tools_ready" });
      }
      return { action: "continue" as const };
    } catch { failed = true; }
    await emit({ type: "daydream_host_tools_failed", code });
    return { action: "handled" as const };
  });
  // The complete generation decides whether structured_output was its sole call; history is never edited.
  pi.on("message_end", async event => {
    if (!isRecord(event?.message) || event.message.role !== "assistant") return;
    const content = Array.isArray(event.message.content) ? event.message.content : [];
    const calls = content.filter(block => isRecord(block) && block.type === "toolCall");
    const settled = typeof event.message.stopReason === "string"
      && ["stop", "toolUse"].includes(event.message.stopReason);
    terminalCallId = settled && calls.length === 1 && calls[0].name === "structured_output"
      && typeof calls[0].id === "string" ? calls[0].id : undefined;
    if (!tokenIdsDropped && tokenIds.length > 0 && logprobs.length > 0 && tokenIds.length !== logprobs.length) {
      tokenIdsDropped = true;
      truncated = true;
    }
    const meta: Record<string, unknown> = { type: "daydream_provider_stream_meta" };
    if (upstreamProvider) meta.upstream_provider = upstreamProvider;
    if (promptTokenIds && promptTokenIds.length > 0) meta.prompt_token_ids = promptTokenIds;
    if (!tokenIdsDropped && tokenIds.length > 0) meta.token_ids = tokenIds;
    if (logprobs.length > 0) meta.logprobs = logprobs;
    if (truncated) meta.truncated = true;
    resetStreamMeta();
    if (Object.keys(meta).length > 1) await emit(boundStreamMeta(meta));
  });
  // Every native start is charged before it runs; host tools are admitted by their own call.
  pi.on("tool_call", async event => {
    if (!host || event.toolName in schemas) return;
    try {
      const status = await post("/admit", { id: event.toolCallId, name: event.toolName });
      if (status.allowed === true) return;
      if (status.outcome !== "correctable") stop(event.toolCallId, status);
      return { block: true, reason: String(status.error).slice(0, 1024), terminate: status.outcome !== "correctable" };
    } catch {
      stop(event.toolCallId, {});
      return { block: true, reason: "Host tool admission could not be confirmed; invocation aborted.", terminate: true };
    }
  });
  pi.on("tool_execution_end", (_event, ctx) => failed && host && ctx.abort());
  pi.on("context_with_system", async ({ messages }, ctx) => {
    // These APIs can rewrite function schemas after transcript assembly.
    const prompt = ctx.getSystemPrompt(), api = ctx.model?.api;
    providerPrompt = api === "openai-completions" || api === "openai-responses" || api === "anthropic-messages"
      ? { prompt, api } : undefined;
    if (providerPrompt) return;
    const tools = getCurrentTools(messages).map(({ name, description, parameters }) =>
      ({ name, description, parameters }));
    const context = changedContext(prompt, tools);
    if (context) await emit({ type: "daydream_system_prompt", ...context });
  });
  pi.on("before_provider_headers", ({ headers }, ctx) => {
    // Pi credits OpenRouter usage to itself unless these are overridden.
    const host = URL.parse(ctx.model?.baseUrl ?? "")?.hostname;
    if (ctx.model?.provider !== "openrouter" && !`.${host}`.endsWith(".openrouter.ai")) return;
    const app: Record<string, string> = packet.openrouter_headers ?? {};
    const names = new Set(Object.keys(app).map(name => name.toLowerCase()));
    for (const name of Object.keys(headers)) if (names.has(name.toLowerCase())) delete headers[name];
    Object.assign(headers, app);
  });
  pi.on("before_provider_request", async ({ payload }) => {
    resetStreamMeta();
    // Always emit on each provider attempt so the host clears stale per-attempt wire metadata.
    const context = providerPrompt && changedContext(providerPrompt.prompt, providerTools(payload, providerPrompt.api));
    await emit({ type: "daydream_provider_request", sampling: extractSampling(payload), ...context });
  });
  pi.on("after_provider_response", event => {
    // Never send cookies, credentials, or arbitrary gateway headers to the recorder.
    void emit({
      type: "daydream_provider_response",
      status: event?.status,
      headers: extractAllowedHeaders(event?.headers),
    });
  });
  pi.on("provider_stream_event", event => {
    const data = event?.data;
    if (!isRecord(data)) return;
    if (!upstreamProvider && typeof data.provider === "string" && data.provider.length > 0) {
      upstreamProvider = data.provider;
    }
    if (promptTokenIds === undefined && Array.isArray(data.prompt_token_ids) && data.prompt_token_ids.length > 0) {
      if (data.prompt_token_ids.length <= MAX_PROMPT_TOKEN_IDS && data.prompt_token_ids.every(isNonNegativeInt)) {
        promptTokenIds = [...data.prompt_token_ids];
      } else {
        truncated = true;
      }
    }
    const choice0 = Array.isArray(data.choices) && isRecord(data.choices[0]) ? data.choices[0] : undefined;
    if (!choice0) return;
    const rawLogprobs = isRecord(choice0.logprobs) ? choice0.logprobs : undefined;
    const choiceTokenIds = Array.isArray(choice0.token_ids) ? choice0.token_ids : undefined;
    const logprobTokenIds = Array.isArray(rawLogprobs?.token_ids) ? rawLogprobs.token_ids : undefined;
    const dropTokenIds = () => {
      tokenIds = [];
      tokenIdsDropped = true;
      truncated = true;
    };
    let rawTokenIds: unknown[] | undefined;
    if (choiceTokenIds && logprobTokenIds && !isDeepStrictEqual(choiceTokenIds, logprobTokenIds)) {
      dropTokenIds();
    } else {
      rawTokenIds = choiceTokenIds ?? logprobTokenIds;
    }
    const rawContent = Array.isArray(rawLogprobs?.content) ? rawLogprobs.content : undefined;
    let chunkLogprobs: Array<Record<string, unknown>> | undefined;
    if (rawContent) {
      chunkLogprobs = [];
      for (const entry of rawContent) {
        const compact = compactLogprobEntry(entry);
        if (compact) chunkLogprobs.push(compact);
      }
    }
    if (rawTokenIds && !tokenIdsDropped) {
      if (
        (rawContent && (rawTokenIds.length !== rawContent.length || rawTokenIds.length !== (chunkLogprobs?.length ?? 0)))
        || tokenIds.length + rawTokenIds.length > MAX_TOKEN_IDS
        || !rawTokenIds.every(isNonNegativeInt)
      ) {
        dropTokenIds();
      } else {
        tokenIds.push(...rawTokenIds);
      }
    }
    if (chunkLogprobs) {
      for (const compact of chunkLogprobs) {
        if (logprobs.length >= MAX_LOGPROBS) {
          truncated = true;
          break;
        }
        logprobs.push(compact);
      }
    }
  });
}
