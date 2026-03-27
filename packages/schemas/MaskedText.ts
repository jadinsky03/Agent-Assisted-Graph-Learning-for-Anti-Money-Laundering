import { z } from "zod";

export const MaskSpanSchema = z.object({
  id: z.string().min(1),
  type: z.enum(["PERSON", "ORG", "ADDR", "IBAN", "PHONE", "EMAIL"]),
  start: z.number().int().nonnegative().optional(),
  end: z.number().int().nonnegative().optional(),
});

export const MaskedTextSchema = z.object({
  text: z.string().min(1),
  mask_map: z.array(MaskSpanSchema),
});

export type MaskSpan = z.infer<typeof MaskSpanSchema>;
export type MaskedText = z.infer<typeof MaskedTextSchema>;
