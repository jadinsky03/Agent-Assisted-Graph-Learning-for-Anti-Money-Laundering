/**
 * LLM Client Factory
 *
 * Provider-agnostic LLM client with selection via environment variable.
 *
 * Usage:
 *   LLM_PROVIDER=openai | mock
 *
 * Environment variables:
 *   - OPENAI_API_KEY: Required for OpenAI provider
 *   - LLM_PROVIDER: Which provider to use (default: mock)
 */

export * from "./types";
export { OpenAIClient } from "./openai";
export { MockLLMClient } from "./mock";

import type { LLMClient, LLMClientConfig, PromptLogEntry } from "./types";
import { OpenAIClient } from "./openai";
import { MockLLMClient } from "./mock";

export type LLMProvider = "openai" | "mock";

/**
 * Creates an LLM client based on environment configuration.
 *
 * @param provider - Override provider (default: from LLM_PROVIDER env var)
 * @param config - Optional configuration
 */
export function createLLMClient(
  provider?: LLMProvider,
  config: LLMClientConfig = {}
): LLMClient {
  const selectedProvider =
    provider ?? (process.env.LLM_PROVIDER as LLMProvider) ?? "mock";

  switch (selectedProvider) {
    case "openai":
      return new OpenAIClient(config);
    case "mock":
      return new MockLLMClient();
    default:
      console.warn(
        `Unknown LLM_PROVIDER "${selectedProvider}", falling back to mock`
      );
      return new MockLLMClient();
  }
}

/**
 * In-memory prompt log for auditing.
 */
const promptLog: PromptLogEntry[] = [];

/**
 * Logs a prompt/response for auditing.
 */
export function logPrompt(entry: PromptLogEntry): void {
  promptLog.push(entry);
}

/**
 * Gets all logged prompts.
 */
export function getPromptLog(): PromptLogEntry[] {
  return [...promptLog];
}

/**
 * Clears the prompt log (for testing).
 */
export function clearPromptLog(): void {
  promptLog.length = 0;
}

/**
 * Gets the default LLM client (singleton pattern).
 */
let defaultClient: LLMClient | null = null;

export function getDefaultLLMClient(): LLMClient {
  if (!defaultClient) {
    defaultClient = createLLMClient();
  }
  return defaultClient;
}

/**
 * Resets the default client (for testing).
 */
export function resetDefaultLLMClient(): void {
  defaultClient = null;
}
