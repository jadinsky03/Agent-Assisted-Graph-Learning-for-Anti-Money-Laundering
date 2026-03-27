import { z } from "zod";

export const SignalSeveritySchema = z.enum([
  "LOW",
  "MEDIUM",
  "HIGH",
  "CRITICAL",
]);

export const ExplanationFeatureSchema = z.object({
  name: z.string().min(1),
  contribution: z.number(),
});

export const SignalSchema = z.object({
  id: z.string().min(1),
  typology_id: z.string().min(1),
  severity: SignalSeveritySchema,
  message: z.string().min(1),
  feature_refs: z.array(z.string().min(1)).default([]),
  metadata: z
    .object({
      calibrated_score: z.number().min(0).max(1).optional(),
      suspicion_score: z.number().min(0).max(1).optional(),
      top_features: z.array(ExplanationFeatureSchema).default([]),
      extra: z.record(z.unknown()).optional(),
    })
    .optional(),
});

export type Signal = z.infer<typeof SignalSchema>;
export type SignalSeverity = z.infer<typeof SignalSeveritySchema>;
export type ExplanationFeature = z.infer<typeof ExplanationFeatureSchema>;
