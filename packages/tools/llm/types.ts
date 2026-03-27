/**
 * LLM Client Types
 *
 * Provider-agnostic interface for LLM interactions.
 */

export interface LLMMessage {
  role: "system" | "user" | "assistant";
  content: string;
}

export interface LLMCompletionRequest {
  /** Messages for the chat completion */
  messages: LLMMessage[];
  /** Model identifier (provider-specific) */
  model?: string;
  /** Maximum tokens to generate */
  max_tokens?: number;
  /** Temperature (0-1, lower = more deterministic) */
  temperature?: number;
  /** Request structured JSON output */
  json_mode?: boolean;
  /** Optional JSON schema for structured output */
  json_schema?: object;
}

export interface LLMCompletionResponse {
  /** The generated content */
  content: string;
  /** Model that was used */
  model: string;
  /** Token usage */
  usage: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
  };
  /** Provider-specific response ID */
  response_id?: string;
  /** Finish reason */
  finish_reason?: "stop" | "length" | "content_filter" | "error";
}

export interface LLMClientConfig {
  /** API key (or from env) */
  apiKey?: string;
  /** Base URL override */
  baseUrl?: string;
  /** Default model to use */
  defaultModel?: string;
  /** Request timeout in ms */
  timeout?: number;
}

/**
 * LLM Client interface - implemented by each provider.
 */
export interface LLMClient {
  /** Provider name */
  readonly provider: string;

  /** Complete a chat prompt */
  complete(request: LLMCompletionRequest): Promise<LLMCompletionResponse>;

  /** Health check */
  healthCheck(): Promise<boolean>;
}

/**
 * Prompt log entry for auditing.
 */
export interface PromptLogEntry {
  timestamp: string;
  provider: string;
  model: string;
  request: LLMCompletionRequest;
  response: LLMCompletionResponse | null;
  error?: string;
  duration_ms: number;
}
