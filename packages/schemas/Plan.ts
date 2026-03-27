import { z } from "zod";

export const PlanStepSchema = z.object({
  tool: z.string().min(1),
  input: z.unknown(),
});

export const TraceSchema = z.object({
  steps: z.array(PlanStepSchema),
  observations: z.array(z.unknown()),
});

export type PlanStep = z.infer<typeof PlanStepSchema>;
export type Trace = z.infer<typeof TraceSchema>;