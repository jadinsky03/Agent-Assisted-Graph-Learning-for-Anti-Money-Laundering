/**
 * OpenAI LLM Client
 */

import type {
  LLMClient,
  LLMClientConfig,
  LLMCompletionRequest,
  LLMCompletionResponse,
} from "./types";

const DEFAULT_MODEL = "gpt-4o";
const DEFAULT_TIMEOUT = 60_000;

export class OpenAIClient implements LLMClient {
  readonly provider = "openai";

  private apiKey: string;
  private baseUrl: string;
  private defaultModel: string;
  private timeout: number;

  constructor(config: LLMClientConfig = {}) {
    this.apiKey = config.apiKey ?? process.env.OPENAI_API_KEY ?? "";
    this.baseUrl = config.baseUrl ?? "https://api.openai.com/v1";
    this.defaultModel = config.defaultModel ?? DEFAULT_MODEL;
    this.timeout = config.timeout ?? DEFAULT_TIMEOUT;

    if (!this.apiKey) {
      throw new Error(
        "OpenAI API key required. Set OPENAI_API_KEY env var or pass apiKey in config."
      );
    }
  }

  async complete(request: LLMCompletionRequest): Promise<LLMCompletionResponse> {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), this.timeout);

    try {
      const model = request.model ?? this.defaultModel;

      // Build request body
      const body: Record<string, unknown> = {
        model,
        messages: request.messages,
        max_tokens: request.max_tokens ?? 4096,
        temperature: request.temperature ?? 0.7,
      };

      // Handle JSON mode
      if (request.json_mode) {
        body.response_format = { type: "json_object" };
      }

      const response = await fetch(`${this.baseUrl}/chat/completions`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${this.apiKey}`,
        },
        body: JSON.stringify(body),
        signal: controller.signal,
      });

      if (!response.ok) {
        const errorText = await response.text();
        throw new Error(`OpenAI API error ${response.status}: ${errorText}`);
      }

      const data = await response.json();

      return {
        content: data.choices[0]?.message?.content ?? "",
        model: data.model,
        usage: {
          prompt_tokens: data.usage?.prompt_tokens ?? 0,
          completion_tokens: data.usage?.completion_tokens ?? 0,
          total_tokens: data.usage?.total_tokens ?? 0,
        },
        response_id: data.id,
        finish_reason: data.choices[0]?.finish_reason,
      };
    } finally {
      clearTimeout(timeoutId);
    }
  }

  async healthCheck(): Promise<boolean> {
    try {
      const response = await fetch(`${this.baseUrl}/models`, {
        headers: {
          Authorization: `Bearer ${this.apiKey}`,
        },
      });
      return response.ok;
    } catch {
      return false;
    }
  }
}
