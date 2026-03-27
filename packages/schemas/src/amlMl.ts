import { z } from "zod";
import { InvestigationInputSchema } from "../InvestigationInput";
import { TypologyPredictionSchema } from "../TypologyPrediction";
import { SignalSchema } from "../Signal";

const FeatureValueSchema = z.union([
  z.number(),
  z.string(),
  z.boolean(),
  z.null(),
]);

const FeatureMapSchema = z.record(FeatureValueSchema);

export const AMLMLTransactionSchema = z.object({
  transaction_id: z.string().min(1),
  timestamp: z.string().datetime(),
  amount: z.number(),
  currency: z.string().min(1),
  direction: z.enum(["IN", "OUT"]),
  channel: z.string().min(1),
  counterpart_id: z.string().min(1).optional(),
  features: FeatureMapSchema.optional(),
});

export type AMLMLTransaction = z.infer<typeof AMLMLTransactionSchema>;

export const EntityTypeSchema = z.enum(["ACCOUNT", "CUSTOMER", "CASE"]);
export type EntityType = z.infer<typeof EntityTypeSchema>;

export const AMLMLEntityInputSchema = z.object({
  entity_id: z.string().min(1),
  entity_type: EntityTypeSchema,
  profile_features: FeatureMapSchema,
  behavioural_features: FeatureMapSchema,
  transactions: z.array(AMLMLTransactionSchema),
});

export type AMLMLEntityInput = z.infer<typeof AMLMLEntityInputSchema>;

export const AMLMLTypologyScoresRequestSchema = z.object({
  request_id: z.string().min(1),
  model_version: z.string().min(1).optional(),
  entities: z.array(AMLMLEntityInputSchema).min(1),
});

export type AMLMLTypologyScoresRequest = z.infer<
  typeof AMLMLTypologyScoresRequestSchema
>;

export const AMLMLTypologyScoreSchema = z.object({
  typology_id: z.string().min(1),
  probability: z.number().min(0).max(1),
  calibrated_score: z.number().min(0).max(1).optional(),
});

export type AMLMLTypologyScore = z.infer<typeof AMLMLTypologyScoreSchema>;

export const AMLMLExplanationTopFeatureSchema = z.object({
  name: z.string().min(1),
  contribution: z.number(),
});

export type AMLMLExplanationTopFeature = z.infer<
  typeof AMLMLExplanationTopFeatureSchema
>;

export const AMLMLExplanationSchema = z.object({
  typology_id: z.string().min(1).optional(),
  top_features: z.array(AMLMLExplanationTopFeatureSchema),
  notes: z.string().optional(),
});

export type AMLMLExplanation = z.infer<typeof AMLMLExplanationSchema>;

export const AMLMLEntityScoresSchema = z.object({
  entity_id: z.string().min(1),
  suspicion_score: z.number().min(0).max(1),
  typologies: z.array(AMLMLTypologyScoreSchema),
  explanations: z.array(AMLMLExplanationSchema).optional(),
});

export type AMLMLEntityScores = z.infer<typeof AMLMLEntityScoresSchema>;

export const AMLMLTypologyScoresResponseSchema = z.object({
  request_id: z.string().min(1),
  model_version: z.string().min(1),
  entities: z.array(AMLMLEntityScoresSchema),
});

export type AMLMLTypologyScoresResponse = z.infer<
  typeof AMLMLTypologyScoresResponseSchema
>;

export const TypologySignalsOptionsSchema = z.object({
  max_typologies: z.number().int().positive().optional(),
  min_probability: z.number().min(0).max(1).optional(),
  include_explanations: z.boolean().optional(),
});

export const TypologySignalsRequestSchema = z.object({
  investigation_id: z.string().min(1),
  input: InvestigationInputSchema,
  options: TypologySignalsOptionsSchema.optional(),
});

export type TypologySignalsRequest = z.infer<
  typeof TypologySignalsRequestSchema
>;

export const TypologySignalsResponseSchema = z.object({
  investigation_id: z.string().min(1),
  typologies: z.array(TypologyPredictionSchema),
  signals: z.array(SignalSchema),
  raw_ml: AMLMLTypologyScoresResponseSchema.optional(),
});

export type TypologySignalsResponse = z.infer<
  typeof TypologySignalsResponseSchema
>;
