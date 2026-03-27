import { z } from "zod";

export const JudgeCheckSchema = z.object({
  rule: z.string().min(1),
  pass: z.boolean(),
  note: z.string().optional(),
});

export const JudgeScoreSchema = z.object({
  grade: z.number().min(0).max(100),
  checks: z.array(JudgeCheckSchema),
  suggested_fixes: z.array(z.string()).optional(),
});

export type JudgeCheck = z.infer<typeof JudgeCheckSchema>;
export type JudgeScore = z.infer<typeof JudgeScoreSchema>;