/** Observe response metadata and assembled system prompt without changing requests, tools or model history. */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

export default function (pi: ExtensionAPI) {
  let lastSystemPrompt: string | undefined;
  pi.on("agent_start", async (_event, ctx) => {
    const systemPrompt = typeof ctx?.getSystemPrompt === "function" ? ctx.getSystemPrompt() : undefined;
    if (typeof systemPrompt === "string" && systemPrompt.length > 0 && systemPrompt !== lastSystemPrompt) {
      lastSystemPrompt = systemPrompt;
      const line = JSON.stringify({ type: "daydream_system_prompt", system_prompt: systemPrompt }) + "\n";
      await new Promise<void>(resolve => {
        process.stdout.write(line, () => resolve());
      });
    }
  });
  pi.on("after_provider_response", event => {
    const headers: Record<string, string> = {};
    // Never send cookies, credentials or arbitrary gateway headers to the recorder.
    for (const name of ["x-request-id", "request-id", "x-amzn-requestid", "x-amz-request-id",
                        "cf-ray", "retry-after", "retry-after-ms"]) {
      if (typeof event.headers[name] === "string") headers[name] = event.headers[name];
    }
    process.stdout.write(JSON.stringify({ type: "daydream_provider_response", status: event.status, headers }) + "\n");
  });
}
