import { z } from "zod";

export const InvestigationInputSchema = z.object({
  id: z.string().min(1),
  text: z.string().min(1),
  context: z
    .object({
      kyc_country: z.string().optional(),
      case_ref: z.string().optional(),
    })
    .optional(),
});

export type InvestigationInput = z.infer<typeof InvestigationInputSchema>;
