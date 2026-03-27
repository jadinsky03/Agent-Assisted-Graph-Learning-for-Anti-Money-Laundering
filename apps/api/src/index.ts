// apps/api/src/index.ts
import "dotenv/config";
import Fastify from "fastify";
import { registerCaseRoutes } from "./caseRoutes";

const app = Fastify({ logger: true });

app.get("/health", async () => ({ status: "ok", service: "api" }));

// Register case management routes
registerCaseRoutes(app);

// route table for debug
app.ready((err) => {
  if (err) app.log.error(err);
  // @ts-ignore
  app.log.info("\n" + app.printRoutes());

  // Log configuration
  app.log.info(`LLM_PROVIDER: ${process.env.LLM_PROVIDER ?? "mock"}`);
  app.log.info(`VERIFIER_STRICT_MODE: ${process.env.VERIFIER_STRICT_MODE ?? "false"}`);
});

app.listen({ port: 3001, host: "0.0.0.0" });
