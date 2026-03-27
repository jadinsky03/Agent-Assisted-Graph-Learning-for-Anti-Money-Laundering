import { z } from "zod";

export const TypologyPredictionSchema = z.object({
  typology_id: z.string().min(1),
  label: z.string().min(1),
  probability: z.number().min(0).max(1),
  suspicion_score: z.number().min(0).max(1),
  model_version: z.string().min(1),
  calibrated_score: z.number().min(0).max(1).optional(),
  entity_id: z.string().min(1).optional(),
});

export type TypologyPrediction = z.infer<typeof TypologyPredictionSchema>;