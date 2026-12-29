import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { registerHooks } from "node:module";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import test from "node:test";
import { pathToFileURL } from "node:url";

const here = import.meta.dirname;
const repoRoot = resolve(here, "../..");
const pkgJsonPath = join(here, "package.json");
const pkgBaseUrl = pathToFileURL(pkgJsonPath).href;

// Resolve @earendil-works/* imports from daydream/backends/pi_extension.ts via this test directory's pinned install.
registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier.startsWith("@earendil-works/")) {
      return nextResolve(specifier, { ...context, parentURL: pkgBaseUrl });
    }
    return nextResolve(specifier, context);
  },
});

const extensionUrl = pathToFileURL(join(repoRoot, "daydream/backends/pi_extension.ts")).href;
const { default: loadExtension, scrubToolResult } = await import(extensionUrl);

type RegisteredTool = {
  name: string;
  parameters: Record<string, unknown>;
  execute: (
    id: string,
    params: Record<string, unknown>,
    signal?: AbortSignal,
    onUpdate?: unknown,
    ctx?: { abort(): void },
  ) => Promise<{
    content: Array<{ type: string; text?: string }>;
    details?: Record<string, unknown>;
    structuredContent?: unknown;
    isError?: boolean;
    terminate?: boolean;
  }>;
};

type LoadedHarness = {
  tools: Map<string, RegisteredTool>;
  fire: (event: string, payload?: unknown, ctx?: Record<string, unknown>) => Promise<unknown>;
};

async function mountExtension(packet: Record<string, unknown>, tempDir: string): Promise<LoadedHarness> {
  const packetPath = join(tempDir, `packet-${Math.random().toString(16).slice(2)}.json`);
  writeFileSync(packetPath, JSON.stringify(packet), "utf8");
  const handlers = new Map<string, Array<(event: unknown, ctx: Record<string, unknown>) => unknown>>();
  const tools = new Map<string, RegisteredTool>();
  const api = {
    on(event: string, handler: (payload: unknown, ctx: Record<string, unknown>) => unknown) {
      const list = handlers.get(event) ?? [];
      list.push(handler);
      handlers.set(event, list);
    },
    registerTool(tool: RegisteredTool) {
      tools.set(tool.name, tool);
    },
    getSettings: () => ({ images: { autoResize: true } }),
    getActiveTools: () => [...tools.keys()],
    getAllTools: () => [...tools.values()],
  };
  process.env.DAYDREAM_PI_PACKET = packetPath;
  await loadExtension(api);
  return {
    tools,
    async fire(event: string, payload: unknown = {}, ctx: Record<string, unknown> = {}) {
      let last: unknown;
      for (const handler of handlers.get(event) ?? []) {
        last = await handler(payload, ctx);
      }
      return last;
    },
  };
}

test("pi_extension confines stock read-only tools, scrubs roots and oversized notices, and registers host tools", async () => {
  const hostState = readFileSync(join(repoRoot, "daydream/host_tool_state.py"), "utf8");
  const piVersionMatch = hostState.match(/^PI_VERSION\s*=\s*"([^"]+)"/m);
  assert.ok(piVersionMatch, "PI_VERSION must exist in daydream/host_tool_state.py");
  const pkg = JSON.parse(readFileSync(pkgJsonPath, "utf8")) as {
    engines: { node: string };
    devDependencies: Record<string, string>;
  };
  const installedPkg = JSON.parse(
    readFileSync(join(here, "node_modules/@earendil-works/pi-coding-agent/package.json"), "utf8"),
  ) as { version: string };
  assert.equal(process.versions.node, pkg.engines.node);
  assert.equal(installedPkg.version, pkg.devDependencies["@earendil-works/pi-coding-agent"]);
  assert.equal(installedPkg.version, piVersionMatch[1]);

  const base = mkdtempSync(join(tmpdir(), "daydream-pi-ext-"));
  const root = join(base, "source");
  const outside = join(base, "outside.txt");
  const packetDir = join(base, "packets");
  try {
    const { mkdirSync } = await import("node:fs");
    mkdirSync(root, { recursive: true });
    mkdirSync(packetDir, { recursive: true });
    writeFileSync(outside, "TOP_SECRET_OUTSIDE\n", "utf8");
    writeFileSync(join(root, "with_nl.txt"), "alpha\nbeta\n", "utf8");
    writeFileSync(join(root, "no_nl.txt"), "alpha\nbeta", "utf8");
    writeFileSync(join(root, "empty.txt"), "", "utf8");
    writeFileSync(join(root, "short.txt"), "l1\nl2\nl3\nl4\nl5\n", "utf8");
    writeFileSync(
      join(root, "long.txt"),
      Array.from({ length: 2501 }, (_, i) => `line ${i + 1}`).join("\n") + "\n",
      "utf8",
    );
    writeFileSync(join(root, "huge.txt"), "a".repeat(60000) + "\n", "utf8");
    symlinkSync(outside, join(root, "escape.txt"));

    const harness = await mountExtension(
      {
        source_root: root,
        hosted_read_only: true,
        descriptions: { structured_output: "Submit structured output." },
        schemas: {
          structured_output: {
            type: "object",
            properties: { ok: { type: "boolean" } },
            required: ["ok"],
            additionalProperties: false,
          },
        },
      },
      packetDir,
    );
    await harness.fire("session_start");

    const read = harness.tools.get("read");
    const grep = harness.tools.get("grep");
    const ls = harness.tools.get("ls");
    const structured = harness.tools.get("structured_output");
    assert.ok(read && grep && ls && structured);

    // Relative and /workspace reads preserve exact file content (including trailing newline and empty file).
    const rel = await read.execute("r1", { path: "with_nl.txt" });
    const ws = await read.execute("r2", { path: "/workspace/with_nl.txt" });
    const noNl = await read.execute("r3", { path: "no_nl.txt" });
    const empty = await read.execute("r4", { path: "empty.txt" });
    assert.equal(rel.content[0].text, "alpha\nbeta\n");
    assert.equal(ws.content[0].text, "alpha\nbeta\n");
    assert.equal(noNl.content[0].text, "alpha\nbeta");
    assert.equal(empty.content[0].text, "");

    // Both paging notice forms stay intact.
    const pagedShort = await read.execute("p1", { path: "short.txt", offset: 1, limit: 3 });
    assert.match(pagedShort.content[0].text ?? "", /\[3 more lines in file\. Use offset=4 to continue\.\]/);
    const pagedLong = await read.execute("p2", { path: "long.txt" });
    assert.match(pagedLong.content[0].text ?? "", /\[Showing lines 1-2000 of 2502\. Use offset=2001 to continue\.\]/);

    // Escapes via .. and symlink fail closed without exposing outside content or real root.
    for (const bad of ["../outside.txt", "/workspace/../outside.txt", "escape.txt"]) {
      const escaped = await read.execute(`esc-${bad}`, { path: bad });
      assert.equal(escaped.isError, true, bad);
      assert.doesNotMatch(escaped.content[0].text ?? "", /TOP_SECRET_OUTSIDE/);
      assert.equal((escaped.content[0].text ?? "").includes(root), false, bad);
    }

    // Missing file error scrubs real root to /workspace.
    await assert.rejects(
      () => read.execute("m1", { path: "missing.txt" }),
      (err: unknown) => {
        assert.ok(err instanceof Error);
        assert.ok(err.message.includes("/workspace/missing.txt"), err.message);
        assert.equal(err.message.includes(root), false, err.message);
        return true;
      },
    );

    // Oversized first line (#2232): scrub real root and bash advice in both content and structuredContent.
    const huge = await read.execute("h1", { path: "huge.txt" });
    const hugeTrunc = (huge.details as { truncation?: { firstLineExceedsLimit?: boolean } } | undefined)?.truncation;
    assert.equal(hugeTrunc?.firstLineExceedsLimit, true);
    const hugeText = huge.content[0].text ?? "";
    const hugeStructured = typeof huge.structuredContent === "string" ? huge.structuredContent : "";
    for (const text of [hugeText, hugeStructured]) {
      assert.ok(text.includes("/workspace/huge.txt"), text);
      assert.ok(text.includes("cannot be displayed in read-only mode]"), text);
      assert.equal(text.includes(root), false, text);
      assert.doesNotMatch(text, /\bbash\b|\bsed\b/i);
    }

    // before_agent_start pins cwd to /workspace; input fails closed before session_start finishes.
    const promptEvent = { systemPromptOptions: { cwd: root, contextFiles: [] } };
    await harness.fire("before_agent_start", promptEvent);
    assert.equal(promptEvent.systemPromptOptions.cwd, "/workspace");
    const preReady = await mountExtension({ source_root: root, hosted_read_only: true }, packetDir);
    assert.deepEqual(await preReady.fire("input"), { action: "handled" });

    // grep and ls stay confined and report workspace contents.
    const lsOk = await ls.execute("ls1", { path: "/workspace" });
    assert.ok((lsOk.content[0].text ?? "").includes("with_nl.txt"));
    const lsEsc = await ls.execute("ls2", { path: ".." });
    assert.equal(lsEsc.isError, true);
    const grepOk = await grep.execute("g1", { pattern: "l2", path: "/workspace" });
    assert.ok((grepOk.content[0].text ?? "").includes("short.txt:2: l2"));
    const grepEsc = await grep.execute("g2", { pattern: "TOP_SECRET", path: ".." });
    assert.equal(grepEsc.isError, true);

    // scrubToolResult scrubs distinct sourceRoot and rawRoot in error results, leaving normal reads verbatim.
    const rawRoot = `${root}-raw`;
    const errRes = scrubToolResult(
      {
        content: [{ type: "text", text: `boom at ${root}/f.txt and ${rawRoot}/g.txt` }],
        structuredContent: `err ${root}/f.txt ${rawRoot}/g.txt`,
        isError: true,
      },
      root,
      rawRoot,
    );
    assert.equal(errRes.content[0].text, "boom at /workspace/f.txt and /workspace/g.txt");
    assert.equal(errRes.structuredContent, "err /workspace/f.txt /workspace/g.txt");
    const okRes = { content: [{ type: "text", text: `literal ${root}` }], structuredContent: `literal ${root}` };
    assert.equal(scrubToolResult(okRes, root, rawRoot), okRes);

    // On OpenRouter the packet's app headers replace any already set, in any casing; other hosts are untouched.
    const app = { "HTTP-Referer": "https://app.example", "X-OpenRouter-Title": "App" };
    const attributed = await mountExtension({ openrouter_headers: app }, packetDir);
    for (const [model, expected] of [
      [{ provider: "openrouter", baseUrl: "https://gateway.example/v1" }, app],
      [{ provider: "custom", baseUrl: "https://OpenRouter.ai/api/v1" }, app],
      [{ provider: "zai", baseUrl: "https://notopenrouter.ai/v1" }, { "http-referer": "https://own.example" }],
    ] as const) {
      const event = { headers: { "x-kept": "1", "http-referer": "https://own.example" } };
      await attributed.fire("before_provider_headers", event, { model });
      assert.deepEqual(event.headers, { "x-kept": "1", ...expected });
    }

    // Host tool bridge returns terminate:true with structured details when host endpoint is absent.
    const submitted = await structured.execute("s1", { ok: true });
    assert.equal(submitted.terminate, true);
    assert.deepEqual(submitted.details, { ok: true });
  } finally {
    rmSync(base, { recursive: true, force: true });
  }
});
