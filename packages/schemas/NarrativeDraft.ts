import { z } from "zod";

export const NarrativeDraftSchema = z.object({
  intro: z.string(),
  body: z.array(z.string()),
  red_flags: z.array(z.string()).default([]),
  conclusion: z.string(),
  citations: z.array(z.string()).optional(),
});

export type NarrativeDraft = z.infer<typeof NarrativeDraftSchema>;