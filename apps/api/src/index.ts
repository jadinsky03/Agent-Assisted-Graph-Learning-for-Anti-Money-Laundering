// apps/api/src/index.ts
import Fastify from 'fastify';

const app = Fastify({ logger: true });

const PG_URL = process.env.PG_URL || 'http://127.0.0.1:4001';
const CD_URL = process.env.CD_URL || 'http://127.0.0.1:4002';
const TA_URL = process.env.TA_URL || 'http://127.0.0.1:4003';

app.get('/health', async () => ({ status: 'ok', service: 'api' }));

app.post<{
  Params: { id: string };
  Body: { text: string };
}>('/investigations/:id/draft', async (req, reply) => {
  const { id } = req.params;
  const { text } = req.body || {};
  if (!text) return reply.code(400).send({ error: 'text is required' });

  // 1) Privacy Guard
  const pgRes = await fetch(`${PG_URL}/mask`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ text })
  });
  if (!pgRes.ok) throw new Error(`privacy-guard failed: ${pgRes.status}`);
  const masked = await pgRes.json();

  // 2) Crime Detection
  const cdRes = await fetch(`${CD_URL}/predict-typologies`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ text: masked.text })
  });
  if (!cdRes.ok) throw new Error(`crime-detection failed: ${cdRes.status}`);
  const pred = await cdRes.json();
  const labelNames = (pred.labels || []).map((l: any) => l.name);

  // 3) Typology Agents
  const taRes = await fetch(`${TA_URL}/analyze`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ text: masked.text, labels: labelNames })
  });
  if (!taRes.ok) throw new Error(`typology-agents failed: ${taRes.status}`);
  const analysis = await taRes.json();

  // 4) temporary narrative + judge inline
  const draft = {
    intro: `Investigation ${id} – auto-drafted from masked input.`,
    body: [
      `Masked text: ${masked.text}`,
      `Predicted typologies: ${labelNames.join(', ') || 'none'}`,
      `Signals: ${(analysis.signals || []).map((s: any) => s.name).join(', ') || 'none'}`
    ],
    red_flags: (analysis.signals || []).filter((s: any) => s.value === true).map((s: any) => s.name),
    conclusion: `Draft requires human review before submission.`
  };
  const score = 60 + Math.min(20, (pred.labels || []).length * 10);

  const trace = { privacy_guard: masked, predictions: pred, analysis };
  return reply.send({ draft, score, trace });
});

// print the route table on boot
app.ready(err => {
  if (err) app.log.error(err);
  // @ts-ignore
  app.log.info('\n' + app.printRoutes());
});

app.listen({ port: 3001, host: '0.0.0.0' });
