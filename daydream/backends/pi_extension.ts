/** Daydream's Pi extension: captured-source reads, structured output, host tools and response diagnostics. */
import { constants, closeSync, fstatSync, openSync, readFileSync } from "node:fs";
import { isDeepStrictEqual } from "node:util";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const emit = (value: object) =>
  new Promise<void>(resolve => { process.stdout.write(JSON.stringify(value) + "\n", () => resolve()); });
const text = (value: unknown) => ({ type: "text" as const, text: String(value).slice(0, 128 * 1024) });
const HEADERS = ["x-request-id", "request-id", "x-amzn-requestid", "x-amz-request-id", "cf-ray", "retry-after", "retry-after-ms"];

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
  let packet: any = {}, failed = false, sourceReady = false, terminalCallId: string | undefined, lastPrompt: string | undefined;
  try { packet = readPacket(); } catch { failed = true; }
  const host = packet.host, schemas: Record<string, any> = packet.schemas ?? {};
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
    pi.registerTool({ name, label: name, description: packet.descriptions[name], parameters: schema,
      promptSnippet: packet.descriptions[name], executionMode: "sequential",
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
    const contextFiles = packet.hosted_read_only ? []
      : sdk.loadProjectContextFiles({ cwd: packet.source_root, agentDir: sdk.getAgentDir() });
    pi.on("session_start", () => {
      const options = { read: { autoResizeImages: pi.getSettings().images?.autoResize ?? true } };
      // AgentTool's four-argument execute keeps the factory's source cwd instead of the session cwd.
      for (const tool of sdk.createReadOnlyTools(packet.source_root, options)) {
        pi.registerTool({ ...tool, execute: (id, args, signal, onUpdate) => tool.execute(id, args, signal, onUpdate) });
      }
      sourceReady = true;
    });
    pi.on("before_agent_start", event => {
      event.systemPromptOptions.cwd = packet.source_root;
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
        || process.versions.node !== "24.18.1");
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
  pi.on("message_end", event => {
    if (event.message.role !== "assistant") return;
    const calls = event.message.content.filter(block => block.type === "toolCall");
    const settled = ["stop", "toolUse"].includes(event.message.stopReason);
    terminalCallId = settled && calls.length === 1 && calls[0].name === "structured_output" ? calls[0].id : undefined;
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
  pi.on("agent_start", async (_event, ctx) => {
    const prompt = ctx?.getSystemPrompt?.();
    if (typeof prompt === "string" && prompt && prompt !== lastPrompt) {
      lastPrompt = prompt;
      await emit({ type: "daydream_system_prompt", system_prompt: prompt });
    }
  });
  pi.on("after_provider_response", event => {
    // Never send cookies, credentials or arbitrary gateway headers to the recorder.
    const headers = Object.fromEntries(HEADERS.filter(name => typeof event.headers[name] === "string")
      .map(name => [name, event.headers[name]]));
    void emit({ type: "daydream_provider_response", status: event.status, headers });
  });
}
